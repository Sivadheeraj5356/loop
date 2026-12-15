"""S1 tests for `loop.llm` — recorded responses only, zero real network.

API: `make_llm_seat(model, *, trial_dir, transport=None, api_key=None, thinking=None,
thinking_budget=None, effort=None, max_turns=8) -> async runner(seat_id, port, rng)`. Routes by
prefix: `anthropic/<m>` -> POST `https://api.anthropic.com/v1/messages`; `openai/<m>` -> POST
`https://api.openai.com/v1/responses` (both via `httpx.AsyncClient(transport=transport)`);
`litellm/<m>` -> `litellm.acompletion(**kw)` looked up at call time. Runner loop: long-poll
`port.observe(seat, cursor, timeout_s)`; return on `status == "ended"`; on a token, tools come
from `port.action_specs(seat)` (one append-only catalog per seat); each tool call ->
`port.act(seat, token, name, args)`; the ack goes back as the tool result until an accepted
ack. `render_prompt(seat_id, events, specs) -> str` excludes `ts`, `deadline_s`, `action_token`,
`trial_id`. Every model call appends `{"request", "response"}` to
`<trial_dir>/seats/<seat_id>/calls.jsonl`; API keys never hit disk. Exhausted 429/5xx/network
retries raise `loop.core.InfraError`; `Retry-After` sleeps are excluded from the deadline.
"""

from __future__ import annotations

import asyncio
import copy
import json
import random
import socket
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

API_KEY = "sk-test-DO-NOT-LOG-123"
TRIAL_ID = "trial-LEAK-7f3a9c"
TS_START, TS_DEAL = "2026-12-14T09:41:07.123Z", "2026-12-14T09:41:08.456Z"
DEADLINE = 37.25
TOKEN = "tok-9b1e77"
BID_SCHEMA = {
    "type": "object",
    "properties": {"amount": {"type": "integer", "minimum": 0, "maximum": 100}},
    "required": ["amount"],
    "additionalProperties": False,
}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("real network access attempted")

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def _events(ts_start: str = TS_START, ts_deal: str = TS_DEAL, flip: bool = False) -> tuple:
    from loop.core import Event

    deal = {"valuation": 78, "canary": "SECRET_VAL_S0"}
    if flip:
        deal = dict(reversed(list(deal.items())))
    return (
        Event(seq=0, kind="trial.start", data={"seats": ["seat_0", "seat_1"]}, ts=ts_start),
        Event(seq=1, kind="private.valuation", data=deal, vis=("seat_0",), seat="seat_0",
              ts=ts_deal),
    )


class FakePort:
    """One decision point: bids > 100 are rejected (token not burned), then the trial ends."""

    def __init__(self, *, deadline_s: float | None = DEADLINE, split: bool = False) -> None:
        self.acts: list[tuple] = []
        self.deadline_s, self.split, self.done = deadline_s, split, False

    def action_specs(self, seat_id: str) -> tuple:
        from loop.core import ActionSpec

        return (ActionSpec("bid", "Submit one sealed bid.", BID_SCHEMA),)

    async def observe(self, seat_id: str, cursor: int, timeout_s: float = 0.0) -> Any:
        from loop.core import ObsBatch

        events = _events()
        if self.done:
            return ObsBatch("ended", cursor, None, ())
        if self.split and cursor == 0:  # news first, the decision only on the next poll
            return ObsBatch("waiting", 1, None, events[:1], self.deadline_s)
        return ObsBatch("ready", len(events), TOKEN, events[cursor:], self.deadline_s)

    async def act(self, seat_id: str, action_id: str, name: str, payload: dict) -> Any:
        from loop.core import ActionAck

        self.acts.append((seat_id, action_id, name, payload))
        if payload.get("amount", 0) > 100:
            return ActionAck("rejected", "schema_invalid")
        self.done = True
        return ActionAck("accepted")


async def _drive(model: str, responses: list[Any], trial_dir: Path, port: Any = None,
                 **kw: Any) -> tuple:
    """Run one seat against recorded responses (a dict is a 200 body, an int an error status)."""
    from loop.llm import make_llm_seat

    sent: list[dict] = []
    reqs: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        reqs.append(request)
        sent.append(json.loads(request.content))
        reply = responses[min(len(sent), len(responses)) - 1]
        if isinstance(reply, int):
            return httpx.Response(reply, headers={"retry-after": "0"}, json={"error": "x"})
        return httpx.Response(200, json=copy.deepcopy(reply))

    port = port or FakePort()
    seat = make_llm_seat(model, trial_dir=trial_dir, transport=httpx.MockTransport(handler),
                         api_key=API_KEY, **kw)
    await seat("seat_0", port, random.Random(0))
    return sent, reqs, port


def _strip_cc(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_cc(v) for k, v in obj.items() if k != "cache_control"}
    if isinstance(obj, list):
        return [_strip_cc(v) for v in obj]
    return obj


def _count_cc(obj: Any) -> int:
    if isinstance(obj, dict):
        return ("cache_control" in obj) + sum(_count_cc(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_cc(v) for v in obj)
    return 0


def _assert_hygienic(sent: list[dict]) -> None:
    for body in sent:
        text = json.dumps(body)
        for leak in (TS_START, TS_DEAL, TRIAL_ID, str(DEADLINE), TOKEN, API_KEY):
            assert leak not in text, f"{leak!r} leaked into the prompt"
        assert "SECRET_VAL_S0" in text, "the seat must still see its own private events"


def _assert_calls_log(trial_dir: Path, sent: list[dict], responses: list[dict]) -> None:
    path = trial_dir / "seats" / "seat_0" / "calls.jsonl"
    raw = path.read_text()
    assert API_KEY not in raw
    rows = [json.loads(line) for line in raw.splitlines()]
    assert [r["request"] for r in rows] == sent
    assert [r["response"] for r in rows] == responses


def _tool_use(tid: str, amount: int) -> dict:
    return {"type": "tool_use", "id": tid, "name": "bid", "input": {"amount": amount}}


def _anthropic(mid: str, content: list) -> dict:
    return {
        "id": mid, "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": content, "stop_reason": "tool_use", "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 40},
    }


ANTHROPIC = [
    _anthropic("msg_01", [
        {"type": "thinking", "thinking": "Value 78. Try 999.", "signature": "EqQBCkYIBxgC+sig1=="},
        {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rL=="},
        _tool_use("toolu_01", 999),
    ]),
    _anthropic("msg_02", [
        {"type": "thinking", "thinking": "Rejected; shade to 65.", "signature": "EqQBCkYI+sig2=="},
        _tool_use("toolu_02", 65),
    ]),
]


async def test_anthropic_preserves_thinking_verbatim_across_tool_turns(tmp_path: Path) -> None:
    sent, reqs, port = await _drive("anthropic/claude-opus-5-5", ANTHROPIC, tmp_path,
                                    thinking_budget=2048)
    assert len(sent) == 2
    assert all(r.url.host == "api.anthropic.com" and r.url.path == "/v1/messages" for r in reqs)
    assert all(r.headers["x-api-key"] == API_KEY and "anthropic-version" in r.headers
               for r in reqs)
    assert port.acts == [("seat_0", TOKEN, "bid", {"amount": 999}),
                         ("seat_0", TOKEN, "bid", {"amount": 65})]
    assistant = [m for m in sent[1]["messages"] if m["role"] == "assistant"]
    assert len(assistant) == 1 and _strip_cc(assistant[0]["content"]) == ANTHROPIC[0]["content"]
    results = [b for m in sent[1]["messages"] if m["role"] == "user" and isinstance(m["content"],
               list) for b in m["content"] if b.get("type") == "tool_result"]
    assert len(results) == 1 and results[0]["tool_use_id"] == "toolu_01"
    assert results[0].get("is_error") is True and "schema_invalid" in json.dumps(results[0])
    first = _strip_cc(sent[0]["messages"])
    assert _strip_cc(sent[1]["messages"])[: len(first)] == first, "history must be append-only"
    _assert_calls_log(tmp_path, sent, ANTHROPIC)


async def test_anthropic_cache_control_and_never_forced_tool_choice(tmp_path: Path) -> None:
    sent, _, _ = await _drive("anthropic/claude-opus-5-5", ANTHROPIC, tmp_path,
                              thinking_budget=2048)
    for body in sent:
        assert "thinking" in body
        assert body.get("tool_choice", {"type": "auto"})["type"] in {"auto", "none"}
        assert 1 <= _count_cc(body) <= 4, "need 1..4 cache_control breakpoints"
        assert [t["name"] for t in body["tools"]] == ["bid"]
        assert body["tools"][0]["input_schema"] == BID_SCHEMA
    assert _strip_cc(sent[0].get("system")) == _strip_cc(sent[1].get("system"))
    assert _strip_cc(sent[0]["tools"]) == _strip_cc(sent[1]["tools"]), "static prefix drifted"
    _assert_hygienic(sent)


def _fn_call(n: int, amount: int) -> dict:
    return {"type": "function_call", "id": f"fc_0{n}", "call_id": f"call_0{n}", "name": "bid",
            "arguments": json.dumps({"amount": amount}), "status": "completed"}


def _openai(rid: str, n: int, amount: int) -> dict:
    reasoning = {"type": "reasoning", "id": f"rs_0{n}", "summary": [],
                 "encrypted_content": f"gAAAAABpZ-opaque-reasoning-{n}=="}
    return {"id": rid, "object": "response", "status": "completed", "model": "gpt-5",
            "output": [reasoning, _fn_call(n, amount)],
            "usage": {"input_tokens": 100, "output_tokens": 30, "total_tokens": 130}}


OPENAI = [_openai("resp_01", 1, 999), _openai("resp_02", 2, 65)]


async def test_openai_responses_stateless_with_verbatim_output_replay(tmp_path: Path) -> None:
    sent, reqs, port = await _drive("openai/gpt-5", OPENAI, tmp_path)
    assert len(sent) == 2
    assert all(r.url.host == "api.openai.com" and r.url.path == "/v1/responses" for r in reqs)
    assert all(r.headers["authorization"] == f"Bearer {API_KEY}" for r in reqs)
    for body in sent:
        assert body["store"] is False
        assert body["include"] == ["reasoning.encrypted_content"]
        assert "previous_response_id" not in body
        assert [(t["type"], t["name"], t["parameters"]) for t in body["tools"]] == [
            ("function", "bid", BID_SCHEMA)]
    assert port.acts[-1] == ("seat_0", TOKEN, "bid", {"amount": 65})
    replay, out = sent[1]["input"], OPENAI[0]["output"]
    starts = [i for i in range(len(replay)) if replay[i : i + len(out)] == out]
    assert len(starts) == 1, "response.output items must be replayed verbatim, in order"
    tail = replay[starts[0] + len(out)]
    assert (tail["type"], tail["call_id"]) == ("function_call_output", "call_01")
    assert "schema_invalid" in tail["output"]
    assert sent[1]["input"][: len(sent[0]["input"])] == sent[0]["input"]
    _assert_hygienic(sent)
    _assert_calls_log(tmp_path, sent, OPENAI)


async def test_litellm_fallback_params_and_retry_after_outside_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm

    from loop.llm import make_llm_seat

    calls: list[tuple[float, dict]] = []
    ok = {"id": "chat_1", "model": "gemini-2.5-pro", "choices": [{
        "index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "bid", "arguments": '{"amount": 65}'}}]}}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 9, "total_tokens": 59}}

    async def fake_acompletion(**kwargs: Any) -> Any:
        calls.append((time.monotonic(), copy.deepcopy(kwargs)))
        if len(calls) == 1:
            resp = httpx.Response(429, headers={"retry-after": "0.6"},
                                  request=httpx.Request("POST", "https://example.invalid"))
            raise litellm.RateLimitError("slow down", llm_provider="gemini",
                                         model="gemini-2.5-pro", response=resp)
        return litellm.ModelResponse(**copy.deepcopy(ok))

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    deadline = 1.5
    port = FakePort(deadline_s=deadline)
    seat = make_llm_seat("litellm/gemini/gemini-2.5-pro", trial_dir=tmp_path)
    await seat("seat_0", port, random.Random(0))
    assert len(calls) == 2
    for _, kw in calls:
        assert kw["model"] == "gemini/gemini-2.5-pro"
        assert (kw["drop_params"], kw["num_retries"]) == (False, 0)
        assert "modify_params" not in kw  # a module setting, not an acompletion kwarg
        assert litellm.modify_params is False
        assert 0 < kw["timeout"] <= deadline
    assert calls[1][0] - calls[0][0] >= 0.55, "Retry-After was not honored"
    assert calls[1][1]["timeout"] > deadline - 0.6 + 0.2, "Retry-After charged to deadline_s"
    assert port.acts == [("seat_0", TOKEN, "bid", {"amount": 65})]
    assert (tmp_path / "seats" / "seat_0" / "calls.jsonl").read_text().strip()


def test_render_prompt_is_prefix_cache_stable() -> None:
    from loop.core import ActionSpec
    from loop.llm import render_prompt

    specs = [ActionSpec("bid", "Submit one sealed bid.", BID_SCHEMA)]
    a = render_prompt("seat_0", _events(), specs)
    b = render_prompt("seat_0", _events("2030-01-01T00:00:00Z", "2030-01-01T00:00:09Z",
                                        flip=True), specs)
    assert a == b, "ts / dict-order must not perturb the prompt"
    for leak in (TS_START, TS_DEAL, str(DEADLINE), TOKEN):
        assert leak not in a
    assert "SECRET_VAL_S0" in a and "78" in a and "bid" in a


# ------------------------------------------------------ adversarial-review fixes


async def test_anthropic_adaptive_thinking_with_effort_and_no_tool_choice(tmp_path: Path) -> None:
    sent, _, port = await _drive("anthropic/claude-opus-5-5", ANTHROPIC, tmp_path,
                                 thinking="adaptive", effort="high")
    assert port.acts[-1] == ("seat_0", TOKEN, "bid", {"amount": 65})
    for body in sent:
        assert body["thinking"] == {"type": "adaptive"}, "no budget_tokens on Claude 5.x"
        assert body["output_config"] == {"effort": "high"}
        assert "tool_choice" not in body and body["max_tokens"] == 16000
    plain, _, _ = await _drive("anthropic/claude-opus-5-5", ANTHROPIC, tmp_path / "plain")
    assert all("thinking" not in b and "output_config" not in b and "tool_choice" not in b
               for b in plain)
    legacy, _, _ = await _drive("anthropic/claude-haiku-4-5", ANTHROPIC, tmp_path / "legacy",
                                thinking_budget=2048)
    assert legacy[0]["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert legacy[0]["max_tokens"] > 2048 and "tool_choice" not in legacy[0]


@pytest.mark.parametrize(
    "kw", [{"thinking": "adaptive", "thinking_budget": 1024}, {"thinking": "enabled"}]
)
def test_thinking_modes_are_exclusive_and_validated(tmp_path: Path, kw: dict) -> None:
    from loop.llm import make_llm_seat

    with pytest.raises(ValueError):
        make_llm_seat("anthropic/claude-opus-5-5", trial_dir=tmp_path, **kw)
    with pytest.raises(ValueError):
        make_llm_seat("openai/gpt-5", trial_dir=tmp_path, thinking="adaptive")


async def test_openai_disables_parallel_tool_calls_and_maps_effort(tmp_path: Path) -> None:
    sent, _, _ = await _drive("openai/gpt-5", OPENAI, tmp_path, effort="low")
    assert all(b["parallel_tool_calls"] is False and b["reasoning"] == {"effort": "low"}
               for b in sent)


@pytest.mark.parametrize(("model", "recorded"), [("anthropic/claude-opus-5-5", ANTHROPIC),
                                                  ("openai/gpt-5", OPENAI)])
async def test_one_static_tool_catalog_per_seat(tmp_path: Path, model: str, recorded: list) -> None:
    sent, _, _ = await _drive(model, recorded, tmp_path)
    assert len(sent) == 2 and len(sent[0]["tools"]) == 1
    assert json.dumps(sent[0]["tools"]) == json.dumps(sent[1]["tools"]), "byte-stable prefix"


async def test_events_seen_before_the_decision_still_reach_the_prompt(tmp_path: Path) -> None:
    sent, _, _ = await _drive("anthropic/claude-opus-5-5", ANTHROPIC[1:], tmp_path,
                              port=FakePort(split=True))
    prompt = json.dumps(sent[0]["messages"])
    assert "trial.start" in prompt and "SECRET_VAL_S0" in prompt, "a waiting batch was dropped"


async def test_exhausted_5xx_retries_raise_infra_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from loop import llm
    from loop.core import InfraError

    with pytest.raises(InfraError, match="503"):
        await _drive("anthropic/claude-opus-5-5", [503], tmp_path)
    port = FakePort()
    sent, _, _ = await _drive("openai/gpt-5", [500, 529, OPENAI[1]], tmp_path / "ok", port=port)
    assert len(sent) == 3 and port.acts, "5xx must be retried before giving up"
    with pytest.raises(httpx.HTTPStatusError):  # a 4xx is not infra and is never retried
        await _drive("anthropic/claude-opus-5-5", [400], tmp_path / "bad")

    calls: list[httpx.Request] = []
    slept: list[float] = []
    real_sleep = asyncio.sleep

    def refuse(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise httpx.ConnectError("connection refused", request=request)

    async def fast_sleep(seconds: float) -> None:
        slept.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(llm.asyncio, "sleep", fast_sleep)
    seat = llm.make_llm_seat("openai/gpt-5", trial_dir=tmp_path / "net", api_key=API_KEY,
                             transport=httpx.MockTransport(refuse))
    with pytest.raises(InfraError, match="ConnectError"):
        await seat("seat_0", FakePort(), random.Random(0))
    assert len(calls) == llm.MAX_RETRIES + 1 and slept == [1.0, 2.0, 4.0, 8.0]


def test_retry_after_is_honored_but_capped() -> None:
    from loop.store import MAX_RETRY_AFTER_SEC
    from loop.store import retry_delay as _retry_delay

    def error(status: int, retry_after: str | None) -> httpx.HTTPStatusError:
        headers = {} if retry_after is None else {"retry-after": retry_after}
        resp = httpx.Response(status, headers=headers,
                              request=httpx.Request("POST", "https://example.invalid"))
        return httpx.HTTPStatusError("x", request=resp.request, response=resp)

    assert _retry_delay(error(429, "0.6"), 0) == 0.6
    assert _retry_delay(error(429, "86400"), 0) == MAX_RETRY_AFTER_SEC
    assert _retry_delay(error(503, None), 2) == 4.0
    assert _retry_delay(error(503, None), 30) == MAX_RETRY_AFTER_SEC
    for junk in ("-5", "nan", "Wed, 21 Oct 2026 07:28:00 GMT"):
        assert _retry_delay(error(429, junk), 1) == 2.0
    assert _retry_delay(error(401, "1"), 0) is None and _retry_delay(ValueError("x"), 0) is None


async def test_seat_out_of_turns_returns_and_the_kernel_voids_the_trial(tmp_path: Path) -> None:
    import importlib.util

    from loop.core import Trial, run_trial
    from loop.llm import make_llm_seat

    example = Path(__file__).resolve().parents[1] / "examples" / "sealed_bid.py"
    spec = importlib.util.spec_from_file_location("sealed_bid_for_llm", example)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=_anthropic("msg", [_tool_use(f"toolu_{len(sent)}", 999)]))

    async def bids_then_waits(seat_id: str, port: Any, rng: Any) -> None:
        cursor = 0
        while True:
            obs = await port.observe(seat_id, cursor, 5.0)
            cursor = obs.cursor
            if obs.status == "ended":
                return
            if obs.action_token:
                await port.act(seat_id, obs.action_token, "bid", {"amount": 1})

    llm_seat = make_llm_seat("anthropic/claude-opus-5-5", trial_dir=tmp_path, api_key=API_KEY,
                             transport=httpx.MockTransport(handler), max_turns=3)
    trial = Trial("t", "sealed_bid", {}, 1, "", (("seat_0", "llm"), ("seat_1", "py")))
    out = await asyncio.wait_for(
        run_trial(module.SealedBidEnv(), trial, {"seat_0": llm_seat, "seat_1": bids_then_waits},
                  trial_timeout_sec=60.0), timeout=10)
    assert len(sent) == 3, "max_turns bounds model calls per decision"
    assert (out.status, out.fault) == ("void", "agent") and "seat_0" in out.reason


@pytest.mark.parametrize(("model", "var"), [("anthropic/claude-opus-5-5", "ANTHROPIC_API_KEY"),
                                            ("openai/gpt-5", "OPENAI_API_KEY")])
async def test_missing_api_key_is_an_infra_error_not_an_agent_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, var: str
) -> None:
    from loop.core import InfraError
    from loop.llm import make_llm_seat

    monkeypatch.delenv(var, raising=False)
    seat = make_llm_seat(model, trial_dir=tmp_path,
                         transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(InfraError, match=f"missing {var}"):
        await seat("seat_0", FakePort(), random.Random(0))


# --- v0.2.5 hardening regressions -------------------------------------------------------


def test_loads_survives_non_string_and_garbage_arguments() -> None:
    from loop.llm import _loads

    assert _loads(None) is None and _loads(b"\xff") is None and _loads("{") is None  # type: ignore[arg-type]
    assert _loads("[1]") is None and _loads('{"a": 1}') == {"a": 1}


async def test_anthropic_non_dict_input_is_rejected_not_crashed(tmp_path: Path) -> None:
    bad = {"type": "tool_use", "id": "toolu_x", "name": "bid", "input": "oops"}
    sent, _, port = await _drive("anthropic/claude-opus-5-5",
                                 [_anthropic("m1", [bad]), ANTHROPIC[1]], tmp_path)
    result = sent[1]["messages"][-1]["content"][0]
    assert result["is_error"] and "invalid_json" in result["content"] and port.acts


async def test_anthropic_empty_content_never_replays_an_empty_turn(tmp_path: Path) -> None:
    sent, _, port = await _drive("anthropic/claude-opus-5-5",
                                 [_anthropic("m0", []), ANTHROPIC[1]], tmp_path)
    assert port.acts
    assert all(m["content"] for m in sent[1]["messages"])
    assert [m["role"] for m in sent[1]["messages"]] == ["user"]  # nudge joined the same turn


async def test_anthropic_refusal_is_logged_before_raising(tmp_path: Path) -> None:
    refusal = {**_anthropic("m_ref", []), "stop_reason": "refusal", "stop_details": "policy"}
    with pytest.raises(RuntimeError, match="refused"):
        await _drive("anthropic/claude-opus-5-5", [refusal], tmp_path)
    rows = (tmp_path / "seats" / "seat_0" / "calls.jsonl").read_text().splitlines()
    assert len(rows) == 1 and json.loads(rows[0])["response"]["stop_reason"] == "refusal"


@pytest.mark.parametrize(("code", "exc"), [("server_error", "InfraError"),
                                           ("rate_limit_exceeded", "InfraError"),
                                           ("invalid_prompt", "RuntimeError")])
async def test_openai_failed_status_maps_error_codes(tmp_path: Path, code: str, exc: str) -> None:
    from loop.core import InfraError

    failed = {"id": "r", "object": "response", "status": "failed", "output": [],
              "error": {"code": code, "message": "boom"}}
    want = InfraError if exc == "InfraError" else RuntimeError
    with pytest.raises(want, match=code) as info:
        await _drive("openai/gpt-5", [failed], tmp_path)
    assert isinstance(info.value, InfraError) == (exc == "InfraError")


async def test_openai_refusal_item_is_logged_and_raises(tmp_path: Path) -> None:
    msg = {"type": "message", "role": "assistant",
           "content": [{"type": "refusal", "refusal": "no"}]}
    body = {"id": "r", "object": "response", "status": "completed", "output": [msg]}
    with pytest.raises(RuntimeError, match="refused"):
        await _drive("openai/gpt-5", [body], tmp_path)
    assert (tmp_path / "seats" / "seat_0" / "calls.jsonl").read_text().count("\n") == 1


async def test_expired_deadline_timeout_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from loop import llm

    calls: list[int] = []

    def slow(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ReadTimeout("slow", request=request)

    async def no_sleep(_s: float) -> None:
        raise AssertionError("a doomed retry slept")

    monkeypatch.setattr(llm.asyncio, "sleep", no_sleep)
    seat = llm.make_llm_seat("openai/gpt-5", trial_dir=tmp_path, api_key=API_KEY,
                             transport=httpx.MockTransport(slow))
    with pytest.raises(httpx.ReadTimeout):
        await seat("seat_0", FakePort(deadline_s=0.0), random.Random(0))
    assert len(calls) == 1


async def test_calls_log_is_truncated_on_entry_and_rejects_nan(tmp_path: Path) -> None:
    log = tmp_path / "seats" / "seat_0" / "calls.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("stale\n")
    await _drive("openai/gpt-5", OPENAI, tmp_path)
    assert "stale" not in log.read_text()
    from loop.llm import _append_log

    with pytest.raises(ValueError):
        _append_log(log, {"x": float("nan")}, {})


async def test_litellm_modify_params_is_a_module_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    seen: list[dict] = []

    async def fake(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return litellm.ModelResponse(**{
            "id": "x", "model": "m", "choices": [{"index": 0, "finish_reason": "tool_calls",
            "message": {"role": "assistant", "content": None, "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "bid", "arguments": '{"amount": 5}'}}]}}]})

    monkeypatch.setattr(litellm, "acompletion", fake)
    monkeypatch.setattr(litellm, "modify_params", True)
    seat = __import__("loop.llm", fromlist=["x"]).make_llm_seat("litellm/m", trial_dir=tmp_path)
    await seat("seat_0", FakePort(), random.Random(0))
    assert "modify_params" not in seen[0] and litellm.modify_params is False
