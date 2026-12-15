"""LLM seats for evals: native Anthropic, native OpenAI Responses, and a LiteLLM fallback.

Each route keeps the provider's own message list and replays model output verbatim
(thinking signatures, encrypted reasoning), appending only. Prompts carry no wall-clock
time, deadline, token or trial id, and the tool catalog only ever grows, so the static
prefix stays cacheable. Every model call is appended to `seats/<seat_id>/calls.jsonl`.
"""

from __future__ import annotations

import asyncio
import copy
import itertools
import json
import os
import random
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl

import httpx

from loop.core import OBSERVE_SEC, ActionAck, ActionPort, ActionSpec, Event, InfraError, SeatRunner

SYSTEM = (
    "You occupy one seat in a multi-agent contract run by a referee. Each user message "
    "lists the new events visible to your seat as JSON lines, oldest first. You act only by "
    "calling a tool, one action per message. If a call is rejected, read the error code, fix "
    "the call and try again."
)
NUDGE = "You did not call a tool. Call exactly one tool now to take your action."
ROUTES = ("anthropic", "openai", "litellm")
MAX_TOKENS = 16000
MAX_RETRIES = 4
MAX_RETRY_AFTER_SEC = 60.0  # a longer `Retry-After` is cut to this
HTTP_TIMEOUT_SEC = 600.0  # used when the environment sets no deadline
MIN_TIMEOUT_SEC = 0.1
EPHEMERAL = {"type": "ephemeral"}


@dataclass(frozen=True)
class _Call:
    """A provider-neutral view of one tool call; `args` is None if it was not valid JSON."""

    id: str
    name: str
    args: dict[str, Any] | None


def _loads(arguments: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(arguments)
    except (TypeError, ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


def render_prompt(seat_id: str, events: Iterable[Event], specs: Iterable[ActionSpec]) -> str:
    """Render a seat's new events. Excludes `ts`, deadline, token and any trial identity."""
    lines = [f"You are {seat_id}. New events:"]
    for event in events:
        row = {k: v for k, v in event.to_dict().items() if k not in ("ts", "v")}
        lines.append(json.dumps(row, sort_keys=True))
    lines.append("Act now by calling one of: " + ", ".join(s.name for s in specs) + ".")
    return "\n".join(lines)


# Each chat owns a provider-native history and exposes the same operations:
#   offer(specs) grows the tool catalog; user(text) / result(call, text, is_error) append
#   to the history; complete(timeout) sends it and returns (request, response, tool calls).


class _Chat:
    """What the routes share: a model, an append-only history and an append-only tool catalog
    (in first-seen order) per seat."""

    def __init__(self, model: str, history: list[dict[str, Any]] | None = None) -> None:
        self.model, self.history = model, history or []
        self.tools: list[dict[str, Any]] = []
        self.log: Path | None = None  # set by `_decide`, so a refusal can still be logged
        self._offered: set[str] = set()

    def offer(self, specs: Iterable[ActionSpec]) -> None:
        for spec in specs:
            if spec.name not in self._offered:
                self._offered.add(spec.name)
                self.tools.append(self.tool(spec))

    def tool(self, spec: ActionSpec) -> dict[str, Any]:
        return {"type": "function", "name": spec.name, "description": spec.description,
                "parameters": spec.json_schema}

    def user(self, text: str) -> None:
        self.history.append({"role": "user", "content": text})


async def _post(client: httpx.AsyncClient, url: str, headers: dict[str, str],
                body: dict[str, Any], timeout: float) -> dict[str, Any]:
    resp = await client.post(url, headers=headers, json=body, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _append_log(log: Path | None, request: Any, response: Any) -> None:
    if log is not None:
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"request": request, "response": response}, default=str,
                               allow_nan=False) + "\n")


def _env_key(var: str) -> str:
    """A provider key from the environment; lacking one is the harness's fault, not the agent's."""
    if not os.environ.get(var):
        raise InfraError(f"missing {var}")
    return os.environ[var]


class _AnthropicChat(_Chat):
    """POST /v1/messages. Assistant content (thinking, signatures) is replayed untouched."""

    def __init__(self, model: str, client: httpx.AsyncClient, api_key: str | None,
                 thinking: dict[str, Any] | None, effort: str | None) -> None:
        super().__init__(model)
        self.client, self.thinking, self.effort = client, thinking, effort
        self.headers = {"x-api-key": api_key or _env_key("ANTHROPIC_API_KEY"),
                        "anthropic-version": "2023-06-01"}

    def tool(self, spec: ActionSpec) -> dict[str, Any]:
        return {"name": spec.name, "description": spec.description,
                "input_schema": spec.json_schema}

    def user(self, text: str) -> None:
        self._user_block({"type": "text", "text": text})

    def result(self, call: _Call, text: str, is_error: bool) -> None:
        block = {"type": "tool_result", "tool_use_id": call.id, "content": text}
        self._user_block({**block, "is_error": True} if is_error else block)

    def _user_block(self, block: dict[str, Any]) -> None:
        # Tool results and the text that follows them must share one (still unsent) user turn.
        if self.history and self.history[-1]["role"] == "user":
            self.history[-1]["content"].append(block)
        else:
            self.history.append({"role": "user", "content": [block]})

    async def complete(self, timeout: float) -> tuple:
        # Two cache breakpoints: the static tools+system prefix, and the end of the history.
        last = copy.deepcopy(self.history[-1])
        last["content"][-1]["cache_control"] = EPHEMERAL
        budget = (self.thinking or {}).get("budget_tokens", 0)
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": MAX_TOKENS + budget,
            "system": [{"type": "text", "text": SYSTEM, "cache_control": EPHEMERAL}],
            "tools": list(self.tools),
            "messages": [*self.history[:-1], last],
        }
        if self.thinking:  # tool_choice is never sent: forcing it is illegal with thinking
            body["thinking"] = self.thinking
        if self.effort:
            body["output_config"] = {"effort": self.effort}
        resp = await _post(self.client, "https://api.anthropic.com/v1/messages", self.headers,
                           body, timeout)
        if resp.get("stop_reason") == "refusal":
            _append_log(self.log, body, resp)
            raise RuntimeError(f"model refused: {resp.get('stop_details')}")
        content = resp.get("content") or []
        if content:  # an empty assistant turn is illegal to replay
            self.history.append({"role": "assistant", "content": content})
        calls = [_Call(b["id"], b["name"], b["input"] if isinstance(b.get("input"), dict) else None)
                 for b in content if b["type"] == "tool_use"]
        return body, resp, calls


class _OpenAIChat(_Chat):
    """POST /v1/responses, stateless: every `response.output` item is replayed verbatim."""

    def __init__(self, model: str, client: httpx.AsyncClient, api_key: str | None,
                 effort: str | None) -> None:
        super().__init__(model)
        self.client, self.effort = client, effort
        self.headers = {"authorization": f"Bearer {api_key or _env_key('OPENAI_API_KEY')}"}

    def result(self, call: _Call, text: str, is_error: bool) -> None:
        self.history.append({"type": "function_call_output", "call_id": call.id,
                           "output": f"error: {text}" if is_error else text})

    async def complete(self, timeout: float) -> tuple:
        body: dict[str, Any] = {
            "model": self.model,
            "instructions": SYSTEM,
            "tools": list(self.tools),
            "parallel_tool_calls": False,  # one action per decision
            "input": list(self.history),
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        if self.effort:
            body["reasoning"] = {"effort": self.effort}
        resp = await _post(self.client, "https://api.openai.com/v1/responses", self.headers,
                           body, timeout)
        if resp.get("status") == "failed":
            err = resp.get("error") or {}
            msg = f"openai response failed: {err.get('code')}: {err.get('message')}"
            if err.get("code") in ("server_error", "rate_limit_exceeded"):
                raise InfraError(msg)
            raise RuntimeError(msg)
        output = resp.get("output") or []
        self.history.extend(output)
        calls = [_Call(item["call_id"], item["name"], _loads(item["arguments"]))
                 for item in output if item["type"] == "function_call"]
        if not calls and any(part.get("type") == "refusal" for item in output
                             for part in item.get("content") or () if isinstance(part, dict)):
            _append_log(self.log, body, resp)
            raise RuntimeError("model refused")
        return body, resp, calls


class _LiteLLMChat(_Chat):
    """`litellm.acompletion` with nothing dropped, nothing rewritten and no hidden retries."""

    def __init__(self, model: str, api_key: str | None, thinking: dict[str, Any] | None,
                 effort: str | None) -> None:
        super().__init__(model, [{"role": "system", "content": SYSTEM}])
        self.api_key = api_key
        self.extra = {k: v for k, v in (("thinking", thinking), ("reasoning_effort", effort)) if v}

    def tool(self, spec: ActionSpec) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": spec.name, "description": spec.description, "parameters": spec.json_schema}}

    def result(self, call: _Call, text: str, is_error: bool) -> None:
        self.history.append({"role": "tool", "tool_call_id": call.id,
                              "content": f"error: {text}" if is_error else text})

    async def complete(self, timeout: float) -> tuple:
        import litellm  # heavy, and only this route needs it

        litellm.modify_params = False  # a module setting, not an `acompletion` kwarg
        kwargs: dict[str, Any] = {
            "model": self.model, "messages": list(self.history), "tools": list(self.tools),
            "timeout": timeout, "drop_params": False, "num_retries": 0,
            **self.extra,
        }
        secret = {"api_key": self.api_key} if self.api_key else {}  # never logged
        resp = await litellm.acompletion(**kwargs, **secret)
        message = resp.choices[0].message.model_dump()
        self.history.append(message)
        calls = [_Call(c["id"], c["function"]["name"], _loads(c["function"]["arguments"]))
                 for c in message.get("tool_calls") or []]
        return kwargs, resp.model_dump(), calls


def _retry_delay(exc: Exception, attempt: int) -> float | None:
    """Seconds to wait before retrying `exc`; None unless it is a network error, 408/429 or 5xx."""
    resp = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(resp, "status_code", None) or 0
    if not isinstance(exc, httpx.TransportError) and status not in (408, 429) and status < 500:
        return None
    backoff = float(2**attempt)
    try:
        asked = float(resp.headers["retry-after"])
    except (AttributeError, KeyError, TypeError, ValueError):
        asked = backoff
    return min(asked if asked >= 0 else backoff, MAX_RETRY_AFTER_SEC)


async def _send(chat: Any, deadline: float | None) -> tuple[tuple, float | None]:
    """One model call through the single retry loop shared by all three routes.

    `deadline` is a `time.monotonic()` instant; time slept before a retry is added back to
    it, so `Retry-After` is never charged to the seat. Running out of retries is the
    harness's failure, not the agent's: it raises `InfraError` and the trial is rerun.
    """
    for attempt in itertools.count():  # leaves by return or raise
        left = HTTP_TIMEOUT_SEC if deadline is None else deadline - time.monotonic()
        try:
            return await chat.complete(max(left, MIN_TIMEOUT_SEC)), deadline
        except Exception as exc:
            delay = _retry_delay(exc, attempt)
            code = (getattr(exc, "status_code", None)
                    or getattr(getattr(exc, "response", None), "status_code", None))
            timed_out = isinstance(exc, httpx.TimeoutException) or code == 408
            if delay is None or (timed_out and deadline is not None
                                 and time.monotonic() >= deadline):
                raise  # an expired deadline makes every retry doomed
            if attempt == MAX_RETRIES:
                raise InfraError(f"model call failed {attempt + 1} times: "
                                 f"{type(exc).__name__}: {exc}") from exc
        await asyncio.sleep(delay)
        deadline = None if deadline is None else deadline + delay


async def _decide(chat: Any, seat_id: str, port: ActionPort, token: str,
                  deadline_s: float | None, events: list[Event], log: Path,
                  max_turns: int) -> bool:
    """One decision point: talk to the model until the port accepts an action or reports the
    decision gone (True). False if `max_turns` model calls settled nothing."""
    specs = port.action_specs(seat_id)
    chat.offer(specs)
    chat.log = log
    chat.user(render_prompt(seat_id, events, specs))
    deadline = None if deadline_s is None else time.monotonic() + deadline_s
    for _ in range(max_turns):
        (request, response, calls), deadline = await _send(chat, deadline)
        _append_log(log, request, response)
        settled = False
        for call in calls:  # every tool call gets a result, even after one is accepted
            ack = (ActionAck("rejected", "invalid_json") if call.args is None
                   else await port.act(seat_id, token, call.name, call.args))
            verdict = {"status": ack.status, "code": ack.code, "reason": ack.reason}
            chat.result(call, json.dumps(verdict), ack.status != "accepted")
            settled = settled or ack.status == "accepted" or ack.code == "stale_token"
        if settled:
            return True
        if not calls:
            chat.user(NUDGE)
    return False


QUERY_KEYS = ("thinking", "effort")


def _split_query(model: str) -> tuple[str, dict[str, str]]:
    """`<route>/<name>?thinking=adaptive&effort=low` -> (`<route>/<name>`, the two options)."""
    model, mark, query = model.partition("?")
    if not mark:
        return model, {}
    pairs = parse_qsl(query, keep_blank_values=True, separator="&")
    keys = [k for k, _ in pairs]
    if (not pairs or len(set(keys)) != len(keys) or set(keys) - set(QUERY_KEYS)
            or not all(re.fullmatch(r"[a-z_]+", v) for _, v in pairs)):
        raise ValueError(f"bad seat options {query!r}; expected thinking=<word>&effort=<word>"
                         " (each at most once)")
    return model, dict(pairs)


def make_llm_seat(model: str, *, trial_dir: Path, transport: httpx.AsyncBaseTransport | None = None,
                  api_key: str | None = None, thinking: str | None = None,
                  thinking_budget: int | None = None, effort: str | None = None,
                  max_turns: int = 8) -> SeatRunner:
    """Build a seat runner for `anthropic/<m>`, `openai/<m>` or `litellm/<m>`.

    `thinking="adaptive"` (Claude 4.6+, optionally with `effort`) or the legacy
    `thinking_budget` turn thinking on (as does `?thinking=adaptive&effort=low` on the model
    string). `max_turns` bounds model calls per decision point;
    a seat that exhausts it returns, which voids the trial if the seat still owes a move.
    """
    model, opts = _split_query(model)
    thinking, effort = opts.get("thinking", thinking), opts.get("effort", effort)
    route, _, name = model.partition("/")
    if route not in ROUTES or not name:
        raise ValueError(f"model must be <{'|'.join(ROUTES)}>/<name>, got {model!r}")
    if thinking not in (None, "adaptive") or (thinking and thinking_budget):
        raise ValueError("use thinking='adaptive' or thinking_budget=<int>, not both")
    if route == "openai" and (thinking or thinking_budget):
        raise ValueError("thinking is not configurable on the openai route; use effort")
    config = ({"type": "adaptive"} if thinking else
              {"type": "enabled", "budget_tokens": thinking_budget} if thinking_budget else None)

    async def runner(seat_id: str, port: ActionPort, _rng: random.Random) -> None:
        log = Path(trial_dir) / "seats" / seat_id / "calls.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.unlink(missing_ok=True)
        async with httpx.AsyncClient(transport=transport) as client:
            if route == "anthropic":
                chat: Any = _AnthropicChat(name, client, api_key, config, effort)
            elif route == "openai":
                chat = _OpenAIChat(name, client, api_key, effort)
            else:
                chat = _LiteLLMChat(name, api_key, config, effort)
            cursor, unseen = 0, []
            while True:
                obs = await port.observe(seat_id, cursor, OBSERVE_SEC)
                cursor, unseen = obs.cursor, [*unseen, *obs.events]
                if obs.status == "ended":
                    return
                if obs.action_token is None:
                    continue
                if not await _decide(chat, seat_id, port, obs.action_token, obs.deadline_s,
                                     unseen, log, max_turns):
                    return  # out of turns: the kernel voids the trial if a move is still owed
                unseen = []

    return runner
