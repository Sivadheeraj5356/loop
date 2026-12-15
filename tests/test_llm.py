"""S1 red tests for `loop.llm` — recorded responses only, zero real network.

API: `make_llm_seat(model, *, trial_dir, transport=None, api_key=None, thinking_budget=None,
max_turns=8) -> async runner(seat_id, port, ctx)`. Routes by prefix: `anthropic/<m>` -> POST
`https://api.anthropic.com/v1/messages`; `openai/<m>` -> POST `https://api.openai.com/v1/responses`
(both via `httpx.AsyncClient(transport=transport)`); `litellm/<m>` -> `litellm.acompletion(**kw)`
looked up at call time. Runner loop: `obs = await port.observe(seat, cursor)`; stop on `obs.done`;
tools come from sync `port.action_specs(seat)`; each tool call -> `port.act(seat,
obs.action_token, name, args)`; the ack goes back as the tool result (rejected -> error result
carrying `ack.code`) until an accepted ack, then observe again. `render_prompt(obs, specs) -> str`
excludes `ts`, `deadline_s`, `action_token`, `trial_id` and is key-order independent.
Every model call appends `{"request": <native body>, "response": <native body>, ...}` to
`<trial_dir>/seats/<seat_id>/calls.jsonl`; API keys never hit disk. LiteLLM: per-call
`timeout=` = remaining `ObsBatch.deadline_s` budget, with `Retry-After` sleeps excluded from it.
"""

from __future__ import annotations

import copy
import json
import socket
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

RED = pytest.mark.xfail(strict=True, reason="S1 red test")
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
    """One decision point: bids > 100 are rejected (token not burned), then the seat is done."""

    def __init__(self) -> None:
        self.acts: list[tuple] = []
        self.done = False

    def action_specs(self, seat_id: str) -> list[Any]:
        from loop.core import ActionSpec

        return [ActionSpec("bid", "Submit one sealed bid.", BID_SCHEMA)]

    async def observe(self, seat_id: str, cursor: int) -> Any:
        from loop.core import ObsBatch

        if self.done:
            return ObsBatch(seat_id, (), cursor, done=True)
        events = _events()
        return ObsBatch(seat_id, events[cursor:], len(events), action_token=TOKEN,
                        deadline_s=DEADLINE)

    async def act(self, seat_id: str, action_id: str, name: str, payload: dict) -> Any:
        from loop.core import ActionAck

        self.acts.append((seat_id, action_id, name, payload))
        if payload.get("amount", 0) > 100:
            return ActionAck("rejected", "schema_invalid")
        self.done = True
        return ActionAck("accepted")


def _ctx() -> Any:
    from loop.core import EnvContext, SeatSpec, Trial

    seats = (SeatSpec("seat_0", "bidder"), SeatSpec("seat_1", "bidder"))
    return EnvContext(Trial(TRIAL_ID, 42, seats))


async def _drive(model: str, responses: list[dict], trial_dir: Path, **kw: Any) -> tuple:
    from loop.llm import make_llm_seat

    sent: list[dict] = []
    reqs: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        reqs.append(request)
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=copy.deepcopy(responses[len(sent) - 1]))

    port = FakePort()
    seat = make_llm_seat(model, trial_dir=trial_dir, transport=httpx.MockTransport(handler),
                         api_key=API_KEY, **kw)
    await seat("seat_0", port, _ctx())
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


@RED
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


@RED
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


@RED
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


@RED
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
    port = FakePort()
    deadline = 1.5
    port_observe = port.observe

    async def observe(seat_id: str, cursor: int) -> Any:
        import dataclasses

        obs = await port_observe(seat_id, cursor)
        return obs if obs.done else dataclasses.replace(obs, deadline_s=deadline)

    port.observe = observe  # type: ignore[method-assign]
    await make_llm_seat("litellm/gemini/gemini-2.5-pro", trial_dir=tmp_path)("seat_0", port,
                                                                              _ctx())
    assert len(calls) == 2
    for _, kw in calls:
        assert kw["model"] == "gemini/gemini-2.5-pro"
        assert (kw["drop_params"], kw["modify_params"], kw["num_retries"]) == (False, False, 0)
        assert 0 < kw["timeout"] <= deadline
    assert calls[1][0] - calls[0][0] >= 0.55, "Retry-After was not honored"
    assert calls[1][1]["timeout"] > deadline - 0.6 + 0.2, "Retry-After charged to deadline_s"
    assert port.acts == [("seat_0", TOKEN, "bid", {"amount": 65})]
    assert (tmp_path / "seats" / "seat_0" / "calls.jsonl").read_text().strip()


@RED
def test_render_prompt_is_prefix_cache_stable() -> None:
    from loop.core import ActionSpec, ObsBatch
    from loop.llm import render_prompt

    specs = [ActionSpec("bid", "Submit one sealed bid.", BID_SCHEMA)]
    a = render_prompt(ObsBatch("seat_0", _events(), 2, action_token=TOKEN, deadline_s=DEADLINE),
                      specs)
    b = render_prompt(
        ObsBatch("seat_0", _events("2030-01-01T00:00:00Z", "2030-01-01T00:00:09Z", flip=True), 2,
                 action_token="tok-other", deadline_s=3.0),
        specs,
    )
    assert a == b, "ts / deadline / token / dict-order must not perturb the prompt"
    for leak in (TS_START, TS_DEAL, str(DEADLINE), TOKEN):
        assert leak not in a
    assert "SECRET_VAL_S0" in a and "78" in a and "bid" in a
