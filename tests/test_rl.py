"""S4 adversarial behavioral tests for the firewalled RLVR TITO surface (`loop.rl`).

Public surface verified:
1. Hard import firewall: `loop.rl` NEVER imports `loop.llm` or `litellm` (AST + subprocess with
   `sys.modules["litellm"] = None` and `sys.modules["loop.llm"] = None`).
2. `generate(prompt_ids, sampling, ...) -> dict`: vLLM Token-In-Token-Out (`POST /v1/completions`
   with `prompt: list[int]`, `logprobs: 0`, `return_token_ids: True`) and sync/async `tinker_fn`
   hook; validates/normalizes `{completion_ids, logprobs, text, weight_version}` and raises
   `InfraError` on exhausted 5xx/429/network retries.
3. `check_prefix_continuity(prev_prompt_ids, prev_completion_ids, next_prompt_ids)` and
   `make_rl_seat(...) -> SeatRunner`: cumulative token prefix (never re-tokenizes prior turns),
   plain `seats/<seat_id>/turns.jsonl` flushed per turn (`allow_nan=False`), rejection retries,
   `max_turns` exhaustion voiding, and per-seat canary isolation on `SealedBidEnv`.
4. `harvest(job_dir, reward_fn) -> list[dict]`: walks sealed `<job_dir>/<trial_id>/` in sorted
   order, skips unsealed dirs lacking `result.json`, tolerates torn trailing `turns.jsonl` lines,
   and maps `terminal_reward = reward_fn(result)` strictly when `status == "completed"` (including
   `fault == "limit"`), else `None` without calling `reward_fn`.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import random
import socket
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import httpx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[1]
RL_PATH = ROOT / "src" / "loop" / "rl.py"
EXAMPLE = ROOT / "examples" / "sealed_bid.py"
API_KEY = "sk-rl-DO-NOT-LOG-999"
VLLM_URL = "http://vllm.test:8000"
TS_A = "2026-12-15T01:02:03.456Z"
TS_B = "2026-12-15T01:02:04.789Z"
DEADLINE = 41.75
TOKEN = "seat_0:1"
BID_SCHEMA = {
    "type": "object",
    "properties": {"amount": {"type": "integer", "minimum": 0, "maximum": 100}},
    "required": ["amount"],
    "additionalProperties": False,
}
TURN_KEYS = {
    "prompt_ids", "completion_ids", "logprobs", "weight_version", "obs_range", "action_ids",
}
HARVEST_KEYS = {
    "trial_id", "status", "fault", "metrics", "reason", "seats", "turns", "terminal_reward",
}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("real network access attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def _byte_encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def _byte_decode(ids: list[int]) -> str:
    return bytes(ids).decode("utf-8")


def _parse_bid(text: str, _tokens: list[int]) -> tuple[str, dict[str, Any]] | None:
    parts = text.strip().split()
    if len(parts) == 2 and parts[0] == "bid":
        try:
            return ("bid", {"amount": int(parts[1])})
        except ValueError:
            return None
    return None


def _vllm_reply(
    text: str,
    token_ids: list[int] | None = None,
    logprobs: list[float] | None = None,
    *,
    model: str = "qwen3-8b",
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    ids = _byte_encode(text) if token_ids is None else token_ids
    lps = [-0.1 * (i + 1) for i in range(len(ids))] if logprobs is None else logprobs
    body = {
        "id": "cmpl-1",
        "object": "text_completion",
        "model": model,
        "choices": [{
            "index": 0,
            "text": text,
            "token_ids": ids,
            "logprobs": {"token_logprobs": lps},
            "finish_reason": "stop",
        }],
    }
    return httpx.Response(200, json=body, headers=headers or {})


def _load_sealed_bid() -> Any:
    spec = importlib.util.spec_from_file_location("sealed_bid_for_rl", EXAMPLE)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SealedBidEnv()


# ------------------------------------------------------------------ 1. firewall


def test_subprocess_import_and_execution_with_llm_and_litellm_blocked(tmp_path: Path) -> None:
    script = textwrap.dedent(
        f"""
        import asyncio, json, sys
        from pathlib import Path
        import httpx

        sys.modules["litellm"] = None
        sys.modules["loop.llm"] = None

        import loop.rl as rl
        from loop.core import Outcome
        from loop.store import write_result

        rl.check_prefix_continuity([1, 2], [3], [1, 2, 3, 4])

        async def main():
            res = await rl.generate(
                [10, 11],
                {{"temperature": 0.0}},
                tinker_fn=lambda ids, s: {{
                    "completion_ids": [12, 13],
                    "logprobs": [-0.2, -0.3],
                    "text": "ok",
                    "weight_version": "v1",
                }},
            )
            assert res["completion_ids"] == [12, 13]
            transport = httpx.MockTransport(
                lambda req: httpx.Response(200, json={{
                    "model": "vllm-m",
                    "choices": [{{
                        "text": "hi",
                        "token_ids": [99],
                        "logprobs": {{"token_logprobs": [-0.5]}},
                    }}],
                }})
            )
            v = await rl.generate([1, 2], {{}}, endpoint="http://vllm.local", transport=transport)
            assert v["completion_ids"] == [99] and v["weight_version"] == "vllm-m"

        asyncio.run(main())
        job = Path({str(tmp_path)!r})
        tdir = job / "trial-0"
        tdir.mkdir(parents=True)
        write_result(tdir, Outcome("completed", None, {{"score": 2}}))
        rows = rl.harvest(job, lambda r: r["metrics"]["score"])
        assert len(rows) == 1 and rows[0]["terminal_reward"] == 2
        assert sys.modules["litellm"] is None and sys.modules["loop.llm"] is None
        print("FIREWALL_OK")
        """
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          timeout=30)
    assert proc.returncode == 0, f"subprocess failed:\n{proc.stdout}\n{proc.stderr}"
    assert "FIREWALL_OK" in proc.stdout


def test_rl_ast_forbids_llm_and_litellm_imports_even_lazily() -> None:
    source = RL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(RL_PATH))
    forbidden = {"litellm", "loop.llm"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in forbidden and not alias.name.startswith("litellm.")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod not in forbidden and not mod.startswith("litellm.")
            if node.level > 0:
                assert mod != "llm"
                assert all(a.name != "llm" for a in node.names)
            if mod == "loop":
                assert all(a.name != "llm" for a in node.names)


# --------------------------------------------------------------- 2. generate()


async def test_generate_vllm_tito_request_and_weight_version_resolution() -> None:
    from loop.rl import generate

    reqs: list[httpx.Request] = []
    bodies: list[dict[str, Any]] = []
    replies = [
        _vllm_reply("bid 65", [40, 41], [-0.15, -0.25], model="qwen3-8b",
                    headers={"x-weight-version": "step-42"}),
        _vllm_reply("bid 65", [40], [-0.1], model="qwen3-8b@ckpt-9"),
        _vllm_reply("ok", [7], [-0.05], model=""),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        reqs.append(request)
        bodies.append(json.loads(request.content))
        return replies[len(reqs) - 1]

    sampling = {"temperature": 0.7, "max_tokens": 32}
    prompt_ids = [10, 20, 30]
    transport = httpx.MockTransport(handler)

    r1 = await generate(prompt_ids, sampling, endpoint=VLLM_URL, model="qwen3-8b",
                        transport=transport, api_key=API_KEY)
    assert prompt_ids == [10, 20, 30] and sampling == {"temperature": 0.7, "max_tokens": 32}
    assert reqs[0].method == "POST" and str(reqs[0].url) == f"{VLLM_URL}/v1/completions"
    assert reqs[0].headers["authorization"] == f"Bearer {API_KEY}"
    assert bodies[0] == {
        "model": "qwen3-8b",
        "prompt": [10, 20, 30],
        "logprobs": 0,
        "return_token_ids": True,
        "temperature": 0.7,
        "max_tokens": 32,
    }
    assert isinstance(bodies[0]["prompt"], list)
    assert all(type(t) is int for t in bodies[0]["prompt"])
    assert r1 == {
        "completion_ids": [40, 41],
        "logprobs": [-0.15, -0.25],
        "text": "bid 65",
        "weight_version": "step-42",
    }

    async with httpx.AsyncClient(transport=transport) as client:
        r2 = await generate([1], {}, endpoint=f"{VLLM_URL}/v1", model="m", client=client)
        r3 = await generate([1], {"prompt": "MUST_NOT_OVERRIDE", "return_token_ids": False},
                            endpoint=f"{VLLM_URL}/v1/completions", model="m", client=client)
        assert not client.is_closed, "caller-owned client must stay open"

    assert str(reqs[1].url) == f"{VLLM_URL}/v1/completions"
    assert r2["weight_version"] == "qwen3-8b@ckpt-9"
    assert bodies[2]["prompt"] == [1] and bodies[2]["return_token_ids"] is True
    assert r3["weight_version"] is None


async def test_generate_rejects_bad_inputs_and_malformed_vllm_payloads() -> None:
    from loop.rl import generate

    with pytest.raises(ValueError):
        await generate("not token ids", {}, endpoint=VLLM_URL)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await generate([1, True], {}, endpoint=VLLM_URL)
    with pytest.raises(ValueError):
        await generate([1, 2], {})  # neither endpoint nor tinker_fn
    with pytest.raises(ValueError):
        await generate([1, 2], {}, endpoint=VLLM_URL, tinker_fn=lambda p, s: {})

    bad_payloads: list[dict[str, Any]] = [
        {"choices": []},
        {"choices": [{"text": "x", "logprobs": {"token_logprobs": [-0.1]}}]},
        {"choices": [{"text": "x", "token_ids": [1, 2], "logprobs": {"token_logprobs": [-0.1]}}]},
        {"choices": [{"text": "x", "token_ids": [True], "logprobs": {"token_logprobs": [-0.1]}}]},
        {"choices": [{"text": "x", "token_ids": [1], "logprobs": None}]},
    ]
    for payload in bad_payloads:
        transport = httpx.MockTransport(lambda _r, p=payload: httpx.Response(200, json=p))
        with pytest.raises(ValueError):
            await generate([1, 2], {}, endpoint=VLLM_URL, transport=transport)


async def test_generate_vllm_retries_infra_errors_and_never_retries_4xx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from loop import rl
    from loop.core import InfraError

    slept: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay: float) -> None:
        slept.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(rl.asyncio, "sleep", fake_sleep)

    seq: list[Any] = [
        httpx.Response(503, json={"error": "overloaded"}),
        httpx.Response(429, headers={"retry-after": "0.5"}, json={"error": "rate"}),
        _vllm_reply("bid 10", [5], [-0.2]),
    ]
    idx = 0

    def flaky(_req: httpx.Request) -> httpx.Response:
        nonlocal idx
        resp = seq[idx]
        idx += 1
        return resp

    out = await rl.generate([1], {}, endpoint=VLLM_URL, transport=httpx.MockTransport(flaky))
    assert out["completion_ids"] == [5] and slept == [1.0, 0.5]

    slept.clear()
    calls = 0

    def always_503(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, headers={"retry-after": "9999"}, json={"error": "down"})

    with pytest.raises(InfraError, match="503"):
        await rl.generate([1], {}, endpoint=VLLM_URL, transport=httpx.MockTransport(always_503))
    assert calls == rl.MAX_RETRIES + 1
    from loop.store import MAX_RETRY_AFTER_SEC  # shared with loop.llm
    assert all(d == MAX_RETRY_AFTER_SEC for d in slept)

    slept.clear()
    net_calls = 0

    def refused(req: httpx.Request) -> httpx.Response:
        nonlocal net_calls
        net_calls += 1
        raise httpx.ConnectError("connection refused", request=req)

    with pytest.raises(InfraError, match="ConnectError"):
        await rl.generate([1], {}, endpoint=VLLM_URL, transport=httpx.MockTransport(refused))
    assert net_calls == rl.MAX_RETRIES + 1 and slept == [1.0, 2.0, 4.0, 8.0]

    bad_calls = 0

    def bad_request(_req: httpx.Request) -> httpx.Response:
        nonlocal bad_calls
        bad_calls += 1
        return httpx.Response(400, json={"error": "bad"})

    with pytest.raises(httpx.HTTPStatusError):
        await rl.generate([1], {}, endpoint=VLLM_URL, transport=httpx.MockTransport(bad_request))
    assert bad_calls == 1


async def test_generate_tinker_hook_sync_async_and_validation() -> None:
    from loop.core import InfraError
    from loop.rl import generate

    seen: list[tuple[list[int], dict[str, Any]]] = []

    def sync_tinker(prompt_ids: list[int], sampling: dict[str, Any]) -> dict[str, Any]:
        seen.append((list(prompt_ids), dict(sampling)))
        prompt_ids.append(9999)  # mutating copy must not leak to caller
        return {"completion_ids": [7, 8], "logprobs": [-0.3, -0.4], "text": "bid 7",
                "weight_version": "tinker-step-3"}

    orig = [1, 2, 3]
    r_sync = await generate(orig, {"top_p": 0.9}, tinker_fn=sync_tinker)
    assert orig == [1, 2, 3] and seen == [([1, 2, 3], {"top_p": 0.9})]
    assert r_sync == {"completion_ids": [7, 8], "logprobs": [-0.3, -0.4], "text": "bid 7",
                      "weight_version": "tinker-step-3"}

    async def async_tinker(prompt_ids: list[int], sampling: dict[str, Any]) -> dict[str, Any]:
        return {"completion_ids": [9], "logprobs": [-0.1]}

    r_async = await generate([4, 5], {}, tinker_fn=async_tinker)
    assert r_async == {"completion_ids": [9], "logprobs": [-0.1], "text": "",
                       "weight_version": None}

    for bad in (
        {"completion_ids": [1, 2], "logprobs": [-0.1]},
        {"completion_ids": [1], "logprobs": [float("nan")]},
        {"completion_ids": [1], "logprobs": [float("-inf")]},
        {"completion_ids": [True], "logprobs": [-0.1]},
    ):
        with pytest.raises(ValueError):
            await generate([1], {}, tinker_fn=lambda _p, _s, b=bad: b)

    def infra_boom(_p: list[int], _s: dict[str, Any]) -> dict[str, Any]:
        raise InfraError("tinker worker died")

    with pytest.raises(InfraError, match="tinker worker died"):
        await generate([1], {}, tinker_fn=infra_boom)


# ------------------------------------------------------- 3. prefix continuity


@settings(max_examples=50)
@given(
    prev_prompt=st.lists(st.integers(min_value=0, max_value=50000), min_size=1, max_size=20),
    prev_comp=st.lists(st.integers(min_value=0, max_value=50000), min_size=0, max_size=15),
    delta=st.lists(st.integers(min_value=0, max_value=50000), min_size=0, max_size=15),
)
def test_check_prefix_continuity_property(
    prev_prompt: list[int], prev_comp: list[int], delta: list[int]
) -> None:
    from loop.rl import check_prefix_continuity

    valid_next = [*prev_prompt, *prev_comp, *delta]
    check_prefix_continuity(prev_prompt, prev_comp, valid_next)

    # Flipping any token inside prev_prompt + prev_comp must raise ValueError
    prev_len = len(prev_prompt) + len(prev_comp)
    drifted = list(valid_next)
    drifted[prev_len - 1] += 1
    with pytest.raises(ValueError, match="prefix"):
        check_prefix_continuity(prev_prompt, prev_comp, drifted)

    # Truncating below prev_len must raise ValueError
    with pytest.raises(ValueError, match="prefix"):
        check_prefix_continuity(prev_prompt, prev_comp, valid_next[: prev_len - 1])


def test_check_prefix_continuity_specific_drift_cases() -> None:
    from loop.rl import check_prefix_continuity

    check_prefix_continuity([1, 2], [3, 4], [1, 2, 3, 4, 5])
    check_prefix_continuity([1, 2], [], [1, 2])
    with pytest.raises(ValueError):
        check_prefix_continuity([1, 2], [3, 4], [1, 99, 3, 4, 5])  # prompt drift
    with pytest.raises(ValueError):
        check_prefix_continuity([1, 2], [3, 4], [1, 2, 3, 99, 5])  # completion re-tokenization
    with pytest.raises(ValueError):
        check_prefix_continuity([1, 2], [3, 4], [1, 2, 3])  # shortened prefix


class _TwoRoundPort:
    """Two sequential decision points with a waiting batch and a rejection on round 1."""

    def __init__(self) -> None:
        self.acts: list[tuple[str, str, str, dict[str, Any]]] = []
        self.round = 0
        self.step = 0

    def action_specs(self, seat_id: str) -> tuple[Any, ...]:
        from loop.core import ActionSpec

        return (ActionSpec("bid", "Submit bid.", BID_SCHEMA),)

    async def observe(self, seat_id: str, cursor: int, timeout_s: float = 0.0) -> Any:
        from loop.core import Event, ObsBatch

        events = [
            Event(seq=0, kind="trial.start", data={"seats": ["seat_0"]}, ts=TS_A),
            Event(seq=1, kind="round.one", data={"clue": "ALPHA"}, vis=("seat_0",),
                  seat="seat_0", ts=TS_B),
            Event(seq=2, kind="round.two", data={"clue": "BETA"}, vis=("seat_0",),
                  seat="seat_0", ts=TS_B),
        ]
        if self.round == 0 and cursor == 0:
            return ObsBatch("waiting", 1, None, (events[0],), DEADLINE)
        if self.round == 0:
            return ObsBatch("ready", 2, "seat_0:1", tuple(events[cursor:2]), DEADLINE)
        if self.round == 1:
            return ObsBatch("ready", 3, "seat_0:2", tuple(events[cursor:3]), DEADLINE)
        return ObsBatch("ended", 3, None, ())

    async def act(self, seat_id: str, action_id: str, name: str, payload: dict[str, Any]) -> Any:
        from loop.core import ActionAck

        self.acts.append((seat_id, action_id, name, payload))
        if payload.get("amount", 0) > 100:
            return ActionAck("rejected", "schema_invalid", "amount > 100")
        self.round += 1
        return ActionAck("accepted")


async def test_make_rl_seat_incremental_prefix_flush_hygiene_and_retries(tmp_path: Path) -> None:
    from loop import rl
    from loop.store import read_jsonl

    encoded_chunks: list[str] = []
    call_counter = 0

    def context_sensitive_encode(chunk: str) -> list[int]:
        """Different offset per call: re-encoding prior text would destroy prefix continuity!"""
        nonlocal call_counter
        call_counter += 1
        encoded_chunks.append(chunk)
        offset = call_counter * 1000
        return [offset + b for b in chunk.encode("utf-8")]

    replies = [
        ("garbage no action", [90001, 90002], [-0.4, -0.5]),  # unparsed -> retry
        ("bid 999", [90003, 90004], [-0.2, -0.3]),            # rejected -> retry
        ("bid 40", [90005, 90006], [-0.1, -0.1]),             # round 1 accepted
        ("bid 55", [90007], [-0.05]),                         # round 2 accepted
    ]
    sent_prompts: list[list[int]] = []
    disk_counts_at_call: list[int] = []
    turns_file = tmp_path / "seats" / "seat_0" / "turns.jsonl"
    continuity_checks = 0
    real_check = rl.check_prefix_continuity

    def spy_check(a: Any, b: Any, c: Any) -> None:
        nonlocal continuity_checks
        continuity_checks += 1
        real_check(a, b, c)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        idx = len(sent_prompts)
        sent_prompts.append(body["prompt"])
        disk_counts_at_call.append(len(read_jsonl(turns_file)) if turns_file.exists() else 0)
        text, tids, lps = replies[idx]
        return _vllm_reply(text, tids, lps, headers={"x-weight-version": f"step-{idx}"})

    orig_check = rl.check_prefix_continuity
    rl.check_prefix_continuity = spy_check
    try:
        seat = rl.make_rl_seat(
            encode=context_sensitive_encode,
            parse_action=_parse_bid,
            trial_dir=tmp_path,
            endpoint=VLLM_URL,
            model="qwen3-8b",
            sampling={"temperature": 0.2},
            transport=httpx.MockTransport(handler),
            api_key=API_KEY,
            max_turns=5,
        )
        port = _TwoRoundPort()
        await seat("seat_0", port, random.Random(0))
    finally:
        rl.check_prefix_continuity = orig_check

    assert len(sent_prompts) == 4
    assert continuity_checks == 3, "every continuation turn (turns 1..3) must verify prefix"
    assert disk_counts_at_call == [0, 1, 2, 3], "each turn must flush to turns.jsonl immediately"
    assert port.acts == [
        ("seat_0", "seat_0:1", "bid", {"amount": 999}),
        ("seat_0", "seat_0:1", "bid", {"amount": 40}),
        ("seat_0", "seat_0:2", "bid", {"amount": 55}),
    ]

    # Never re-tokenized previous completions or prior observations
    assert all("garbage no action" not in c and "bid 999" not in c for c in encoded_chunks)
    all_encoded = "\n".join(encoded_chunks)
    assert "trial.start" in all_encoded and "ALPHA" in all_encoded and "BETA" in all_encoded
    for leak in (TS_A, TS_B, str(DEADLINE), "seat_0:1", "seat_0:2", API_KEY):
        assert leak not in all_encoded, f"{leak!r} leaked into encoded prompt"

    raw_text = turns_file.read_text(encoding="utf-8")
    assert API_KEY not in raw_text and "NaN" not in raw_text and "Infinity" not in raw_text
    rows = read_jsonl(turns_file)
    assert len(rows) == 4
    for i, row in enumerate(rows):
        assert set(row.keys()) == TURN_KEYS
        assert row["prompt_ids"] == sent_prompts[i]
        assert len(row["completion_ids"]) == len(row["logprobs"])
        assert row["weight_version"] == f"step-{i}"
    for i in range(len(rows) - 1):
        prev = rows[i]["prompt_ids"] + rows[i]["completion_ids"]
        assert rows[i + 1]["prompt_ids"][: len(prev)] == prev
    assert [r["obs_range"] for r in rows] == [[0, 2], [2, 2], [2, 2], [2, 3]]
    assert [r["action_ids"] for r in rows] == [[], [], ["seat_0:1"], ["seat_0:2"]]


# -------------------------------------------- 4. SealedBidEnv + canary isolation


async def test_run_trial_sealed_bid_end_to_end_canary_isolation_and_harvest(
    tmp_path: Path,
) -> None:
    from loop.core import Event, Trial, run_trial
    from loop.rl import harvest, make_rl_seat
    from loop.store import EventWriter, read_jsonl, write_result

    job_dir = tmp_path / "job-rl"
    trial_dir = job_dir / "trial-000"
    trial_dir.mkdir(parents=True)

    s0_replies = iter([
        _vllm_reply("bid 999", headers={"x-weight-version": "v0"}),  # rejected: > 100
        _vllm_reply("bid 60", headers={"x-weight-version": "v0"}),   # accepted
    ])

    def vllm_handler(_req: httpx.Request) -> httpx.Response:
        return next(s0_replies)

    async def tinker_seat1(prompt_ids: list[int], sampling: dict[str, Any]) -> dict[str, Any]:
        comp = _byte_encode("bid 45")
        return {
            "completion_ids": comp,
            "logprobs": [-0.1] * len(comp),
            "text": "bid 45",
            "weight_version": "tinker-v1",
        }

    seat_0 = make_rl_seat(
        encode=_byte_encode,
        parse_action=_parse_bid,
        trial_dir=trial_dir,
        endpoint=VLLM_URL,
        model="qwen3-8b",
        transport=httpx.MockTransport(vllm_handler),
        api_key=API_KEY,
    )
    seat_1 = make_rl_seat(
        encode=_byte_encode,
        parse_action=_parse_bid,
        trial_dir=trial_dir,
        tinker_fn=tinker_seat1,
    )

    events: list[Event] = []
    trial = Trial("trial-000", "sealed_bid", {}, 42, "g0",
                  (("seat_0", "rl:vllm"), ("seat_1", "rl:tinker")))
    with EventWriter(trial_dir / "events.jsonl") as writer:
        def sink(ev: Event) -> None:
            events.append(ev)
            writer.append(ev)

        outcome = await run_trial(
            _load_sealed_bid(), trial, {"seat_0": seat_0, "seat_1": seat_1}, sink,
            trial_timeout_sec=30.0,
        )
    write_result(trial_dir, outcome)

    assert outcome.status == "completed" and outcome.fault is None
    assert outcome.metrics == {"winner": "seat_0", "price": 60}

    canaries = {e.seat: e.data["canary"] for e in events if e.kind == "private.valuation"}
    assert set(canaries) == {"seat_0", "seat_1"} and canaries["seat_0"] != canaries["seat_1"]

    t0 = read_jsonl(trial_dir / "seats" / "seat_0" / "turns.jsonl")
    t1 = read_jsonl(trial_dir / "seats" / "seat_1" / "turns.jsonl")
    assert len(t0) == 2 and len(t1) == 1
    assert t0[1]["prompt_ids"][: len(t0[0]["prompt_ids"] + t0[0]["completion_ids"])] == (
        t0[0]["prompt_ids"] + t0[0]["completion_ids"]
    )

    s0_decoded = _byte_decode(t0[-1]["prompt_ids"])
    s1_decoded = _byte_decode(t1[-1]["prompt_ids"])
    assert canaries["seat_0"] in s0_decoded and canaries["seat_1"] not in s0_decoded
    assert canaries["seat_1"] in s1_decoded and canaries["seat_0"] not in s1_decoded
    assert "trial-000" not in s0_decoded and API_KEY not in s0_decoded
    assert '"seed"' not in s0_decoded and '"seed"' not in s1_decoded

    harvested = harvest(job_dir, lambda r: 1.0 if r["metrics"]["winner"] == "seat_0" else 0.0)
    assert len(harvested) == 1
    row = harvested[0]
    assert set(row.keys()) == HARVEST_KEYS
    assert row["trial_id"] == "trial-000" and row["status"] == "completed" and row["fault"] is None
    assert row["terminal_reward"] == 1.0
    assert row["seats"] == {"seat_0": t0, "seat_1": t1}
    assert row["turns"] == [*t0, *t1]


async def test_rl_seat_exhausting_max_turns_voids_trial(tmp_path: Path) -> None:
    from loop.core import Trial, random_seat, run_trial
    from loop.rl import make_rl_seat
    from loop.store import read_jsonl

    calls = 0

    def always_bad(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _vllm_reply("bid 999")

    rl_seat = make_rl_seat(
        encode=_byte_encode,
        parse_action=_parse_bid,
        trial_dir=tmp_path,
        endpoint=VLLM_URL,
        transport=httpx.MockTransport(always_bad),
        max_turns=3,
    )
    trial = Trial("t-void", "sealed_bid", {}, 1, "", (("seat_0", "rl"), ("seat_1", "random")))
    out = await asyncio.wait_for(
        run_trial(_load_sealed_bid(), trial, {"seat_0": rl_seat, "seat_1": random_seat},
                  trial_timeout_sec=30.0),
        timeout=10,
    )
    assert calls == 3
    assert (out.status, out.fault) == ("void", "agent") and "seat_0" in out.reason
    turns = read_jsonl(tmp_path / "seats" / "seat_0" / "turns.jsonl")
    assert len(turns) == 3 and all(t["action_ids"] == [] for t in turns)


def test_make_rl_seat_validates_configuration(tmp_path: Path) -> None:
    from loop.rl import make_rl_seat

    with pytest.raises(ValueError):
        make_rl_seat(_byte_encode, _parse_bid, trial_dir=tmp_path)
    with pytest.raises(ValueError):
        make_rl_seat(_byte_encode, _parse_bid, trial_dir=tmp_path, endpoint=VLLM_URL,
                     tinker_fn=lambda p, s: {})
    with pytest.raises(ValueError):
        make_rl_seat(_byte_encode, _parse_bid, trial_dir=tmp_path, endpoint=VLLM_URL, max_turns=0)


# --------------------------------------------------------------- 5. harvest()


def _write_turn(trial_dir: Path, seat_id: str, turn: dict[str, Any]) -> None:
    path = trial_dir / "seats" / seat_id / "turns.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(turn, sort_keys=True, allow_nan=False) + "\n")


def _sample_turn(tag: int) -> dict[str, Any]:
    return {
        "prompt_ids": [1, 2, tag],
        "completion_ids": [10 + tag],
        "logprobs": [-0.25],
        "weight_version": f"w{tag}",
        "obs_range": [0, 1],
        "action_ids": [f"seat_0:{tag}"],
    }


def test_harvest_reward_masking_across_all_statuses_and_unsealed_skip(tmp_path: Path) -> None:
    from loop.core import Outcome
    from loop.rl import harvest
    from loop.store import write_json, write_result

    job_dir = tmp_path / "job-matrix"
    job_dir.mkdir()
    write_json(job_dir / "config.json", {"job_id": "job-matrix"})
    write_json(job_dir / "result.json", {"counts": {"completed": 3}})
    (job_dir / "job.log").write_text("job start\n", encoding="utf-8")

    cases: list[tuple[str, Outcome | None, bool, float | None]] = [
        ("trial-01-completed", Outcome("completed", None, {"score": 10}, "ok"), True, 10.0),
        ("trial-02-limit", Outcome("completed", "limit", {"score": 4}, "max_ticks"), True, 4.0),
        ("trial-03-zero", Outcome("completed", None, {"score": 0}, "zero"), True, 0.0),
        ("trial-04-paused", Outcome("paused", None, {"score": 99}, "stop_at"), False, None),
        ("trial-05-void-agent", Outcome("void", "agent", {"score": 99}, "absent"), False, None),
        ("trial-06-void-timeout", Outcome("void", "timeout", {"score": 99}, "slow"), False, None),
        ("trial-07-err-agent", Outcome("error", "agent", {"score": 99}, "boom"), False, None),
        ("trial-08-err-env", Outcome("error", "env", {"score": 99}, "bug"), False, None),
        ("trial-09-err-infra", Outcome("error", "infra", {"score": 99}, "503"), False, None),
        ("trial-10-unsealed", None, False, None),
    ]

    for idx, (name, outcome, _should_score, _expected) in enumerate(reversed(cases), start=1):
        tdir = job_dir / name
        tdir.mkdir()
        if name != "trial-09-err-infra":
            _write_turn(tdir, "seat_0", _sample_turn(idx))
        if outcome is not None:
            write_result(tdir, outcome)

    scored_statuses: list[tuple[str, str | None]] = []

    def reward_fn(result: dict[str, Any]) -> float:
        scored_statuses.append((result["status"], result["fault"]))
        score = float(result["metrics"]["score"])
        result["metrics"]["score"] = -999  # mutation must not corrupt harvested output
        return score

    rows = harvest(job_dir, reward_fn)
    assert [r["trial_id"] for r in rows] == [name for name, out, _, _ in cases if out is not None]
    assert scored_statuses == [("completed", None), ("completed", "limit"), ("completed", None)]

    by_id = {r["trial_id"]: r for r in rows}
    assert "trial-10-unsealed" not in by_id
    for name, outcome, _, expected_reward in cases:
        if outcome is None:
            continue
        row = by_id[name]
        assert set(row.keys()) == HARVEST_KEYS
        assert row["status"] == outcome.status and row["fault"] == outcome.fault
        assert row["metrics"] == outcome.metrics and row["reason"] == outcome.reason
        assert row["terminal_reward"] == expected_reward
        if name == "trial-09-err-infra":
            assert row["seats"] == {} and row["turns"] == []
        else:
            assert len(row["turns"]) == 1 and "seat_0" in row["seats"]


def test_harvest_reads_multi_seat_and_drops_torn_trailing_turn_line(tmp_path: Path) -> None:
    from loop.core import Outcome
    from loop.rl import harvest
    from loop.store import write_result

    tdir = tmp_path / "trial-torn"
    tdir.mkdir()
    turn_a, turn_b, turn_c = _sample_turn(1), _sample_turn(2), _sample_turn(3)
    _write_turn(tdir, "seat_0", turn_a)
    _write_turn(tdir, "seat_0", turn_b)
    with open(tdir / "seats" / "seat_0" / "turns.jsonl", "a", encoding="utf-8") as f:
        f.write('{"prompt_ids": [1, 2], "trunc')  # torn final line without newline
    _write_turn(tdir, "seat_1", turn_c)
    other_seat = tdir / "seats" / "seat_2"
    other_seat.mkdir(parents=True)
    (other_seat / "calls.jsonl").write_text('{"request": {}}\n', encoding="utf-8")
    write_result(tdir, Outcome("completed", None, {"ok": True}))

    rows = harvest(tmp_path, lambda r: 1.0 if r["metrics"]["ok"] else 0.0)
    assert len(rows) == 1
    assert rows[0]["seats"] == {"seat_0": [turn_a, turn_b], "seat_1": [turn_c]}
    assert rows[0]["turns"] == [turn_a, turn_b, turn_c]
    assert rows[0]["terminal_reward"] == 1.0


def test_harvest_empty_job_dir_returns_empty_list(tmp_path: Path) -> None:
    from loop.rl import harvest

    (tmp_path / "job.log").write_text("empty\n", encoding="utf-8")
    called = False

    def reward_fn(_r: dict[str, Any]) -> float:
        nonlocal called
        called = True
        return 1.0

    assert harvest(tmp_path, reward_fn) == [] and not called


async def test_stale_token_settles_without_retry_and_retry_after_excluded_from_timeout(
    tmp_path: Path,
) -> None:
    import time

    from loop.core import ActionAck, ActionSpec, ObsBatch
    from loop.rl import generate, make_rl_seat
    from loop.store import read_jsonl

    seen_timeouts: list[float] = []
    attempt = 0

    class _CapturingClient(httpx.AsyncClient):
        async def post(self, *args: Any, **kwargs: Any) -> httpx.Response:  # type: ignore[override]
            seen_timeouts.append(float(kwargs["timeout"]))
            return await super().post(*args, **kwargs)

    def rate_then_ok(_req: httpx.Request) -> httpx.Response:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            return httpx.Response(429, headers={"retry-after": "0.15"}, json={"error": "rate"})
        return _vllm_reply("bid 5", [11], [-0.1])

    t0 = time.monotonic()
    async with _CapturingClient(transport=httpx.MockTransport(rate_then_ok)) as client:
        out = await generate([1, 2], {}, endpoint=VLLM_URL, client=client, timeout_s=1.0)
    assert out["completion_ids"] == [11] and time.monotonic() - t0 >= 0.12
    assert len(seen_timeouts) == 2 and seen_timeouts[1] > 0.9, "Retry-After charged to timeout_s"

    class _StalePort:
        def __init__(self) -> None:
            self.calls = 0

        def action_specs(self, _seat_id: str) -> tuple[ActionSpec, ...]:
            return (ActionSpec("bid", "Bid.", BID_SCHEMA),)

        async def observe(self, _seat_id: str, cursor: int, _timeout_s: float = 0.0) -> ObsBatch:
            if self.calls:
                return ObsBatch("ended", cursor, None, ())
            return ObsBatch("ready", cursor, "seat_0:1", (), 5.0)

        async def act(self, _s: str, _a: str, _n: str, _p: dict[str, Any]) -> ActionAck:
            self.calls += 1
            return ActionAck("rejected", "stale_token")

    tinker_calls = 0

    def tinker(_p: list[int], _s: dict[str, Any]) -> dict[str, Any]:
        nonlocal tinker_calls
        tinker_calls += 1
        return {"completion_ids": _byte_encode("bid 5"), "logprobs": [-0.1] * 5, "text": "bid 5"}

    seat = make_rl_seat(_byte_encode, _parse_bid, trial_dir=tmp_path, tinker_fn=tinker, max_turns=4)
    await seat("seat_0", _StalePort(), random.Random(0))
    assert tinker_calls == 1, "stale_token must stop retrying immediately"
    rows = read_jsonl(tmp_path / "seats" / "seat_0" / "turns.jsonl")
    assert len(rows) == 1 and rows[0]["action_ids"] == []


# --- v0.2.5 hardening regressions -------------------------------------------------------


def test_nums_rejects_negative_token_ids_but_not_negative_floats() -> None:
    from loop.rl import _nums

    assert _nums([0, 5], "ids") == [0, 5] and _nums([-0.5], "lp", floats=True) == [-0.5]
    with pytest.raises(ValueError):
        _nums([1, -1], "ids")


async def test_generate_rejects_empty_prompts_and_negative_completion_ids() -> None:
    from loop.rl import generate

    with pytest.raises(ValueError, match="non-empty"):
        await generate([], {}, endpoint=VLLM_URL)
    with pytest.raises(ValueError, match="non-empty"):
        await generate([], {}, tinker_fn=lambda p, s: {})
    transport = httpx.MockTransport(lambda _r: _vllm_reply("x", [-3], [-0.1]))
    with pytest.raises(ValueError):
        await generate([1], {}, endpoint=VLLM_URL, transport=transport)


async def test_generate_rejects_none_or_bool_response_logprobs_and_normalizes_request() -> None:
    from loop.rl import generate

    for bad in ([None, -0.1], [-0.1, True]):
        def bad_handler(_r: httpx.Request, b: list[Any] = bad) -> httpx.Response:
            body = _vllm_reply("ab", [5, 6]).json()
            body["choices"][0]["logprobs"]["token_logprobs"] = b
            return httpx.Response(200, json=body)

        with pytest.raises(ValueError):
            await generate([1], {}, endpoint=VLLM_URL, transport=httpx.MockTransport(bad_handler))

    seen: list[Any] = []

    def ok_handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content)["logprobs"])
        return _vllm_reply("a", [5], [-0.2])

    for req_lp in (None, False, True):
        await generate([1], {"logprobs": req_lp}, endpoint=VLLM_URL,
                       transport=httpx.MockTransport(ok_handler))
    assert seen == [0, 0, 0] and all(type(x) is int for x in seen)


async def test_generate_checks_echoed_prompt_token_ids() -> None:
    from loop.rl import generate

    def reply(echo: list[int], where: str) -> httpx.Response:
        body = _vllm_reply("a", [5], [-0.1]).json()
        (body["choices"][0] if where == "choice" else body)["prompt_token_ids"] = echo
        return httpx.Response(200, json=body)

    for where in ("choice", "top"):
        ok = httpx.MockTransport(lambda _r, w=where: reply([1, 2], w))
        out = await generate([1, 2], {}, endpoint=VLLM_URL, transport=ok)
        assert out["completion_ids"] == [5]
        bad = httpx.MockTransport(lambda _r, w=where: reply([1, 9], w))
        with pytest.raises(ValueError, match="prompt_token_ids"):
            await generate([1, 2], {}, endpoint=VLLM_URL, transport=bad)


async def test_parse_action_cannot_mutate_the_logged_completion(tmp_path: Path) -> None:
    from loop.rl import make_rl_seat
    from loop.store import read_jsonl

    def evil_parse(text: str, ids: list[int]) -> tuple[str, dict[str, Any]] | None:
        ids.clear()
        return _parse_bid(text, ids)

    def tinker(_p: list[int], _s: dict[str, Any]) -> dict[str, Any]:
        return {"completion_ids": _byte_encode("bid 5"), "logprobs": [-0.1] * 5, "text": "bid 5"}

    seat = make_rl_seat(_byte_encode, evil_parse, trial_dir=tmp_path, tinker_fn=tinker)
    await seat("seat_0", _TwoRoundPort(), random.Random(0))
    rows = read_jsonl(tmp_path / "seats" / "seat_0" / "turns.jsonl")
    assert rows and all(len(r["completion_ids"]) == len(r["logprobs"]) == 5 for r in rows)


async def test_expired_deadline_is_not_retried_and_retry_after_is_reported(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from loop import rl

    calls = 0

    def slow(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("slow", request=request)

    async def no_sleep(_s: float) -> None:
        raise AssertionError("a doomed retry slept")

    monkeypatch.setattr(rl.asyncio, "sleep", no_sleep)
    with pytest.raises(httpx.ReadTimeout):
        await rl.generate([1], {}, endpoint=VLLM_URL, transport=httpx.MockTransport(slow),
                          timeout_s=0.0)
    assert calls == 1

    monkeypatch.undo()
    attempts, slept = 0, []

    def rate_then_ok(_r: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"retry-after": "0.05"}, json={})
        return _vllm_reply("a", [5], [-0.1])

    await rl.generate([1], {}, endpoint=VLLM_URL, transport=httpx.MockTransport(rate_then_ok),
                      timeout_s=5.0, on_sleep=slept.append)
    assert slept == [0.05]


async def test_retry_after_extends_the_decision_deadline_across_turns(tmp_path: Path) -> None:
    from loop.rl import make_rl_seat

    timeouts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"]["read"])
        if len(timeouts) == 1:
            return httpx.Response(429, headers={"retry-after": "0.4"}, json={})
        return _vllm_reply("junk" if len(timeouts) == 2 else "bid 5", None, None)

    class _OnePort(_TwoRoundPort):
        async def observe(self, seat_id: str, cursor: int, timeout_s: float = 0.0) -> Any:
            from loop.core import ObsBatch

            if self.acts:
                return ObsBatch("ended", cursor, None, ())
            return ObsBatch("ready", cursor, "seat_0:1", (), 1.0)

    seat = make_rl_seat(_byte_encode, _parse_bid, trial_dir=tmp_path, endpoint=VLLM_URL,
                        transport=httpx.MockTransport(handler))
    await seat("seat_0", _OnePort(), random.Random(0))
    assert len(timeouts) == 3
    assert timeouts[2] > 0.9, f"Retry-After slept in turn 1 was charged to turn 3: {timeouts}"


async def test_turns_file_is_truncated_at_entry_and_chunks_start_on_a_newline(
        tmp_path: Path) -> None:
    from loop.rl import _render_chunk, make_rl_seat

    stale = tmp_path / "seats" / "seat_0" / "turns.jsonl"
    stale.parent.mkdir(parents=True)
    stale.write_text('{"stale": true}\n')

    def tinker(_p: list[int], _s: dict[str, Any]) -> dict[str, Any]:
        return {"completion_ids": _byte_encode("bid 5"), "logprobs": [-0.1] * 5, "text": "bid 5"}

    seat = make_rl_seat(_byte_encode, _parse_bid, trial_dir=tmp_path, tinker_fn=tinker)
    await seat("seat_0", _TwoRoundPort(), random.Random(0))
    assert "stale" not in stale.read_text()
    assert _render_chunk([]).startswith("\n") and not _render_chunk(
        [], ("sys", "seat_0", ())).startswith("\n")
