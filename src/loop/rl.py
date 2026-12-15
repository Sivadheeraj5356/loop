"""Firewalled RLVR TITO seat surface (`vLLM` / Tinker -> `turns.jsonl`) and `harvest()`.

NEVER imports `loop.llm` or `litellm`. Enforces append-only token-prefix continuity.
"""

from __future__ import annotations

import asyncio
import inspect
import itertools
import json
import math
import random
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import httpx

from loop.core import OBSERVE_SEC, ActionPort, ActionSpec, Event, InfraError, SeatRunner
from loop.store import RESULT_FILE, read_jsonl

SYSTEM = ("You occupy one seat in a multi-agent contract run by a referee. "
          "Read the JSON events visible to your seat and output one valid action.")
TURNS_FILE = "turns.jsonl"
MAX_RETRIES, MAX_RETRY_AFTER_SEC, HTTP_TIMEOUT_SEC, MIN_TIMEOUT_SEC = 4, 60.0, 600.0, 0.1
TinkerFn = Callable[[list[int], dict[str, Any]], Awaitable[dict[str, Any]] | dict[str, Any]]
PrevTurn = tuple[list[int], list[int]] | None


def _nums(values: Any, label: str, *, floats: bool = False) -> list[Any]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{label} must be a sequence, got {type(values).__name__}")
    out = list(values)
    ok = (all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
              for x in out) if floats
          else all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in out))
    if not ok:
        raise ValueError(f"{label} contains invalid element")
    return [float(x) for x in out] if floats else out


def _normalize(raw: Any, weight_version: str | None = None) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"generation result must be a dict, got {type(raw).__name__}")
    comp_ids = _nums(raw.get("completion_ids"), "completion_ids")
    lps = _nums(raw.get("logprobs"), "logprobs", floats=True)
    if len(comp_ids) != len(lps):
        raise ValueError(f"completion_ids len ({len(comp_ids)}) != logprobs len ({len(lps)})")
    text = raw.get("text", "")
    wv = raw.get("weight_version") if weight_version is None else weight_version
    wv = None if wv == "" else wv
    if not isinstance(text, str) or (wv is not None and not isinstance(wv, str)):
        raise ValueError("text must be str and weight_version must be str | None")
    return {"completion_ids": comp_ids, "logprobs": lps, "text": text, "weight_version": wv}


def _parse_vllm(resp: httpx.Response, ids: list[int]) -> dict[str, Any]:
    data = resp.json()
    choices = data.get("choices") if isinstance(data, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    lp = choice.get("logprobs") if isinstance(choice, dict) else None
    if not isinstance(choice, dict) or not isinstance(lp, dict) or "token_logprobs" not in lp:
        raise ValueError("vLLM response missing choices[0].logprobs.token_logprobs")
    echoed = choice.get("prompt_token_ids", data.get("prompt_token_ids"))
    if echoed is not None and echoed != ids:
        raise ValueError("vLLM prompt_token_ids differ from the prompt sent (re-tokenized?)")
    wv = resp.headers.get("x-weight-version") or data.get("weight_version") or data.get("model")
    raw_lps = lp["token_logprobs"]
    lps = ([0 if x is None or isinstance(x, bool) else x for x in raw_lps]
           if isinstance(raw_lps, list) else raw_lps)
    return _normalize({"completion_ids": choice.get("token_ids"), "logprobs": lps,
                       "text": choice.get("text", "")}, wv or None)


def _backoff_sec(exc: Exception, attempt: int) -> float | None:
    resp = exc.response if isinstance(exc, httpx.HTTPStatusError) else None
    code = resp.status_code if resp is not None else 0
    if not isinstance(exc, httpx.TransportError) and code not in (408, 429) and code < 500:
        return None
    fallback = float(2**attempt)
    try:
        parsed = float(resp.headers["retry-after"]) if resp is not None else fallback
    except (KeyError, ValueError):
        parsed = fallback
    return min(parsed if math.isfinite(parsed) and parsed >= 0 else fallback, MAX_RETRY_AFTER_SEC)


async def _post_vllm(client: httpx.AsyncClient, url: str, headers: dict[str, str],
                     body: dict[str, Any], timeout_s: float | None,
                     on_sleep: Callable[[float], None] | None = None) -> httpx.Response:
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    for attempt in itertools.count():
        left = HTTP_TIMEOUT_SEC if deadline is None else deadline - time.monotonic()
        try:
            resp = await client.post(url, headers=headers, json=body,
                                     timeout=max(left, MIN_TIMEOUT_SEC))
            resp.raise_for_status()
            return resp
        except Exception as exc:
            delay = _backoff_sec(exc, attempt)
            if delay is None or (deadline is not None and time.monotonic() >= deadline):
                raise  # an expired deadline makes every retry doomed
            if attempt >= MAX_RETRIES:
                raise InfraError(f"vLLM call failed after {attempt + 1} attempts: "
                                 f"{type(exc).__name__}: {exc}") from exc
        await asyncio.sleep(delay)
        deadline = None if deadline is None else deadline + delay
        if on_sleep is not None:
            on_sleep(delay)


async def generate(prompt_ids: Sequence[int], sampling: dict[str, Any] | None = None, *,
                   endpoint: str | None = None, model: str = "", tinker_fn: TinkerFn | None = None,
                   client: httpx.AsyncClient | None = None,
                   transport: httpx.AsyncBaseTransport | None = None, api_key: str | None = None,
                   timeout_s: float | None = None,
                   on_sleep: Callable[[float], None] | None = None) -> dict[str, Any]:
    """Generate token IDs and logprobs via vLLM TITO `/v1/completions` or a Tinker hook."""
    ids, params = _nums(prompt_ids, "prompt_ids"), dict(sampling or {})
    if not ids:
        raise ValueError("prompt_ids must be non-empty")
    if bool(endpoint) == (tinker_fn is not None):
        raise ValueError("provide exactly one of endpoint or tinker_fn")
    if tinker_fn is not None:
        raw = tinker_fn(list(ids), params)
        return _normalize(await raw if inspect.isawaitable(raw) else raw)
    base = (endpoint or "").rstrip("/")
    url = base if base.endswith("/v1/completions") else (
        f"{base}/completions" if base.endswith("/v1") else f"{base}/v1/completions")
    lp = params.get("logprobs", 0)
    body = {**params, "model": model or params.get("model", ""), "prompt": ids,
            "logprobs": 0 if lp in (None, False) else lp, "return_token_ids": True}
    headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
    if client is not None:
        return _parse_vllm(await _post_vllm(client, url, headers, body, timeout_s, on_sleep), ids)
    async with httpx.AsyncClient(transport=transport) as owned:
        return _parse_vllm(await _post_vllm(owned, url, headers, body, timeout_s, on_sleep), ids)


def check_prefix_continuity(prev_prompt_ids: Sequence[int], prev_completion_ids: Sequence[int],
                            next_prompt_ids: Sequence[int]) -> None:
    """Assert `next_prompt_ids` extends `prev_prompt_ids + prev_completion_ids` without drift."""
    prev, nxt = [*prev_prompt_ids, *prev_completion_ids], list(next_prompt_ids)
    if len(nxt) < len(prev) or nxt[: len(prev)] != prev:
        pos = next((i for i, (a, b) in enumerate(zip(prev, nxt, strict=False)) if a != b),
                   min(len(prev), len(nxt)))
        raise ValueError(f"token prefix drift at index {pos}: expected len {len(prev)}, "
                         f"got {len(nxt)}")


def _render_chunk(events: Iterable[Event],
                  header: tuple[str, str, Iterable[ActionSpec]] | None = None) -> str:
    prefix = "\n"  # keeps the new text from fusing with the previous completion's last token
    if header is not None:
        tools = [f"- {s.name}: {s.description} schema={json.dumps(s.json_schema, sort_keys=True)}"
                 for s in header[2]]
        prefix = f"{header[0]}\nSeat: {header[1]}\nActions:\n" + "\n".join(tools) + "\n"
    rows = [json.dumps({k: v for k, v in e.to_dict().items() if k not in ("ts", "v")},
                       sort_keys=True, allow_nan=False) for e in events]
    return prefix + (("\n".join(rows) + "\nYour action:\n") if rows else "Your action:\n")


async def _act_turn(seat_id: str, port: ActionPort, token: str,
                    parsed: tuple[str, dict[str, Any]] | None) -> tuple[bool, list[str], str]:
    if parsed is None:
        return False, [], "\nInvalid format. Emit one valid action.\n"
    ack = await port.act(seat_id, token, parsed[0], parsed[1])
    if ack.status == "accepted" or ack.code == "stale_token":
        return True, ([token] if ack.status == "accepted" else []), ""
    return False, [], f"\nRejected: {json.dumps({'code': ack.code, 'reason': ack.reason})}\n"


async def _decide_turns(seat_id: str, port: ActionPort, client: httpx.AsyncClient | None,
                        token: str, obs_range: tuple[int, int], deadline_s: float | None,
                        prefix: list[int], prev_turn: PrevTurn, log: Any,
                        cfg: dict[str, Any]) -> tuple[bool, PrevTurn]:
    obs_start, obs_end = obs_range
    deadline = None if deadline_s is None else time.monotonic() + deadline_s
    slept = 0.0

    def on_sleep(delay: float) -> None:  # `Retry-After` time is never charged to the seat
        nonlocal slept
        slept += delay

    for idx in range(cfg["max_turns"]):
        prompt_ids = list(prefix)
        if prev_turn is not None:
            check_prefix_continuity(prev_turn[0], prev_turn[1], prompt_ids)
        left = (None if deadline is None
                else max(deadline + slept - time.monotonic(), MIN_TIMEOUT_SEC))
        gen = await generate(prompt_ids, cfg["sampling"], client=client, timeout_s=left,
                             on_sleep=on_sleep, **cfg["gen_kw"])
        comp_ids = gen["completion_ids"]
        settled, action_ids, feedback = await _act_turn(
            seat_id, port, token, cfg["parse"](gen["text"], list(comp_ids)))
        row = {"prompt_ids": prompt_ids, "completion_ids": comp_ids, "logprobs": gen["logprobs"],
               "weight_version": gen["weight_version"], "action_ids": action_ids,
               "obs_range": [obs_start, obs_end] if idx == 0 else [obs_end, obs_end]}
        log.write(json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
        log.flush()
        prev_turn = (prompt_ids, comp_ids)
        prefix.extend(comp_ids)
        if settled:
            return True, prev_turn
        if feedback and idx + 1 < cfg["max_turns"]:
            prefix.extend(_nums(cfg["encode"](feedback), "encoded feedback"))
    return False, prev_turn


def make_rl_seat(encode: Callable[[str], list[int]],
                 parse_action: Callable[[str, list[int]], tuple[str, dict[str, Any]] | None], *,
                 trial_dir: Path, endpoint: str | None = None, model: str = "",
                 sampling: dict[str, Any] | None = None, tinker_fn: TinkerFn | None = None,
                 transport: httpx.AsyncBaseTransport | None = None, api_key: str | None = None,
                 system_prompt: str = SYSTEM, max_turns: int = 8) -> SeatRunner:
    """Build a token-in-token-out RLVR seat writing `seats/<seat_id>/turns.jsonl`."""
    if bool(endpoint) == (tinker_fn is not None):
        raise ValueError("provide exactly one of endpoint or tinker_fn")
    if max_turns < 1:
        raise ValueError(f"max_turns must be >= 1, got {max_turns!r}")
    cfg = {"encode": encode, "parse": parse_action, "sampling": dict(sampling or {}),
           "max_turns": max_turns, "gen_kw": {"endpoint": endpoint, "model": model,
                                              "tinker_fn": tinker_fn, "api_key": api_key}}

    async def runner(seat_id: str, port: ActionPort, _rng: random.Random) -> None:
        turns_path = Path(trial_dir) / "seats" / seat_id / TURNS_FILE
        turns_path.parent.mkdir(parents=True, exist_ok=True)
        prefix: list[int] = []
        prev_turn: PrevTurn = None
        cursor, obs_start, unseen, init = 0, 0, [], False
        async with httpx.AsyncClient(transport=transport) as client:
            with open(turns_path, "w", encoding="utf-8") as log:
                while (obs := await port.observe(seat_id, cursor, OBSERVE_SEC)).status != "ended":
                    cursor, unseen = obs.cursor, [*unseen, *obs.events]
                    if obs.action_token is None:
                        continue
                    hdr = None if init else (system_prompt, seat_id, port.action_specs(seat_id))
                    init = True
                    prefix.extend(_nums(encode(_render_chunk(unseen, hdr)), "encoded events"))
                    settled, prev_turn = await _decide_turns(
                        seat_id, port, client if endpoint else None, obs.action_token,
                        (obs_start, cursor), obs.deadline_s, prefix, prev_turn, log, cfg)
                    if not settled:
                        return
                    obs_start, unseen = cursor, []

    return runner


def harvest(job_dir: Path, reward_fn: Callable[[dict[str, Any]], Any]) -> list[dict[str, Any]]:
    """Harvest sealed trials (`result.json` + `turns.jsonl`); reward strictly on `completed`."""
    rows: list[dict[str, Any]] = []
    for trial_dir in sorted(Path(job_dir).iterdir(), key=lambda p: p.name):
        if not trial_dir.is_dir() or not (result_path := trial_dir / RESULT_FILE).is_file():
            continue
        raw = result_path.read_text(encoding="utf-8")
        res, seats_dir = json.loads(raw), trial_dir / "seats"
        sdirs = sorted(seats_dir.iterdir(), key=lambda p: p.name) if seats_dir.is_dir() else ()
        seats = {d.name: read_jsonl(d / TURNS_FILE) for d in sdirs
                 if d.is_dir() and (d / TURNS_FILE).is_file()}
        status = res["status"]
        rows.append({"trial_id": trial_dir.name, "status": status, "fault": res.get("fault"),
                     "metrics": res.get("metrics", {}), "reason": res.get("reason", ""),
                     "seats": seats, "turns": [t for ts in seats.values() for t in ts],
                     "terminal_reward": (reward_fn(json.loads(raw)) if status == "completed"
                                         else None)})
    return rows
