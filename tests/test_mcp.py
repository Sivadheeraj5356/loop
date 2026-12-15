"""S2 red tests: `loop.mcp`, the capability-URL Streamable-HTTP MCP bridge over `ActionPort`.

Contract under test (slice card S2, locks on S2 exit):

- `MCPBridge(host="127.0.0.1", port=0, public_base_url=None)` is an async context manager that
  serves a REAL aiohttp loopback server; `.port` is the bound port. `.register(seat_id, port,
  *, hold_sec=25.0) -> str` mints a fresh capability token (>= 32 bytes of entropy, URL-safe)
  for an `ActionPort` and returns the *public* URL: `<base>/mcp/<token>` where `<base>` is
  `public_base_url`, else `$LOOP_MCP_PUBLIC_URL`, else `http://host.docker.internal:<port>`.
  `.local_url(seat_id)` is always `http://127.0.0.1:<port>/mcp/<token>`. `.revoke(seat_id)`
  makes the token 404 at once. Leaving the context stops the server.
- Stateless JSON-RPC over `POST /mcp/<token>` (JSON responses): the token is the sole auth,
  no header is required or inspected. Notifications -> `202` with an empty body; `GET` ->
  `405`; unknown or revoked token -> `404`.
- `tools/list` is frozen per seat: `await_turn(cursor: int)` plus one tool per `ActionSpec`
  whose `inputSchema` is the spec's schema plus a required string `turn_id`.
- `tools/call` results carry one text content item holding a JSON object. `await_turn` holds
  up to `hold_sec` (capped at 25.0s) and returns `{"status": "waiting"|"ready"|"ended",
  "cursor": int, "events": [...seat-redacted event dicts...], "turn_id": str|None, ...}`;
  a waiting result carries the hint `"Call await_turn(cursor=<N>) again now."` and nothing
  wall-clock dependent. Action tools strip `turn_id` and call `ActionPort.act(seat_id,
  action_id=turn_id, ...)`, returning the `ActionAck` as `{"status", "code", ...}`.
- `scrub_tokens(text) -> str` replaces every `/mcp/[A-Za-z0-9_-]{32,}` with `/mcp/<REDACTED>`;
  `scrub_file(path)` does the same in place.
"""

from __future__ import annotations

import asyncio
import copy
import importlib.util
import json
import re
import secrets
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[1]
TOKEN_RE = re.compile(r"/mcp/[A-Za-z0-9_-]{32,}")
URL_SAFE = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "pytest", "version": "0"}}}
INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}
MOVE_SCHEMA = {"type": "object", "properties": {"n": {"type": "integer", "minimum": 0}},
               "required": ["n"], "additionalProperties": False}


def _sealed_bid() -> Any:
    spec = importlib.util.spec_from_file_location("s2_sealed_bid", ROOT / "examples" /
                                                  "sealed_bid.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SequentialEnv:
    """Two players alternate; only `p0` owes the first move. Specs are frozen for both."""

    def __init__(self) -> None:
        from loop.core import ActionSpec

        self.spec = ActionSpec("move", "Make your move.", copy.deepcopy(MOVE_SCHEMA))
        self.turn = "p0"
        self.moves: list[tuple[str, int]] = []

    def seats(self, params: dict) -> tuple:
        from loop.core import SeatSpec

        return (SeatSpec("p0", "player"), SeatSpec("p1", "player"))

    async def start(self, ctx: Any) -> None:
        return None

    def action_specs(self, seat_id: str) -> tuple:
        return (self.spec,)

    def awaiting(self, seat_id: str) -> bool:
        return seat_id == self.turn

    async def act(self, seat_id: str, action_id: str, name: str, payload: dict) -> Any:
        from loop.core import ActionAck

        self.moves.append((seat_id, payload["n"]))
        self.turn = "p1" if seat_id == "p0" else "p0"
        return ActionAck("accepted")

    async def wait(self, ctx: Any) -> Any:
        await asyncio.Event().wait()

    async def close(self, ctx: Any) -> None:
        return None


def _kernel(env: Any = None) -> Any:
    """A real `MediatedPort` that has emitted nothing and not lifted its ready barrier."""
    from loop.core import MediatedPort, Trial

    env = env or SequentialEnv()
    trial = Trial("t-0", "seq", {}, 0, "main", (("p0", "x"), ("p1", "x")))
    return MediatedPort(env, trial)


class RecordingPort:
    """An `ActionPort` that records the hold the bridge asks for and answers at once."""

    def __init__(self) -> None:
        from loop.core import ActionSpec

        self.spec = ActionSpec("move", "Make your move.", copy.deepcopy(MOVE_SCHEMA))
        self.holds: list[float] = []

    def action_specs(self, seat_id: str) -> tuple:
        return (self.spec,)

    async def observe(self, seat_id: str, cursor: int, timeout_s: float = 0.0) -> Any:
        from loop.core import ObsBatch

        self.holds.append(timeout_s)
        return ObsBatch("waiting", cursor, None, ())

    async def act(self, seat_id: str, action_id: str, name: str, payload: dict) -> Any:
        raise AssertionError("not used")


async def _rpc(client: httpx.AsyncClient, url: str, body: dict,
               headers: dict | None = None) -> httpx.Response:
    return await client.post(url, content=json.dumps(body), headers=headers or HEADERS)


async def _call(client: httpx.AsyncClient, url: str, name: str, args: dict,
                rid: int = 7) -> tuple[dict, bytes]:
    """`tools/call`; returns (the tool's JSON payload, raw HTTP body)."""
    resp = await _rpc(client, url, {"jsonrpc": "2.0", "id": rid, "method": "tools/call",
                                    "params": {"name": name, "arguments": args}})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    if "error" in body:
        return {"status": "rejected", "code": "jsonrpc_error", "error": body["error"]}, \
            resp.content
    return json.loads(body["result"]["content"][0]["text"]), resp.content


def _token(url: str) -> str:
    return url.rsplit("/mcp/", 1)[1]


# --------------------------------------------------------------------- transport


async def test_initialize_returns_protocol_capabilities_and_server_info() -> None:
    from loop.mcp import MCPBridge

    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", _seat(_kernel(), "p1"))
        resp = await _rpc(client, bridge.local_url("p1"), INIT)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/json")
        body = resp.json()
        assert body["jsonrpc"] == "2.0" and body["id"] == 1
        result = body["result"]
        assert isinstance(result["protocolVersion"], str) and result["protocolVersion"]
        assert "tools" in result["capabilities"]
        assert isinstance(result["serverInfo"]["name"], str)


def _seat(port: Any, seat_id: str) -> Any:
    from loop.core import seat_port

    return seat_port(port, seat_id)


async def test_notification_is_202_with_empty_body_and_get_is_405() -> None:
    from loop.mcp import MCPBridge

    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", _seat(_kernel(), "p1"))
        url = bridge.local_url("p1")
        resp = await _rpc(client, url, INITIALIZED)
        assert resp.status_code == 202
        assert resp.content == b""
        assert (await client.get(url, headers=HEADERS)).status_code == 405


async def test_unknown_prefix_and_revoked_tokens_are_404() -> None:
    from loop.mcp import MCPBridge

    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", _seat(_kernel(), "p1"))
        url = bridge.local_url("p1")
        base = url.rsplit("/mcp/", 1)[0]
        forged = f"{base}/mcp/{secrets.token_urlsafe(32)}"
        assert (await _rpc(client, forged, INIT)).status_code == 404
        assert (await _rpc(client, url[:-1], INIT)).status_code == 404  # a prefix is no key
        assert (await _rpc(client, f"{base}/mcp/", INIT)).status_code == 404
        assert (await _rpc(client, url, INIT)).status_code == 200
        bridge.revoke("p1")
        assert (await _rpc(client, url, INIT)).status_code == 404
        assert (await _rpc(client, url, INITIALIZED)).status_code == 404


async def test_leaving_the_context_stops_the_server() -> None:
    from loop.mcp import MCPBridge

    async with asyncio.timeout(30), httpx.AsyncClient() as client:
        async with MCPBridge() as bridge:
            bridge.register("p1", _seat(_kernel(), "p1"))
            url = bridge.local_url("p1")
            assert (await _rpc(client, url, INIT)).status_code == 200
        with pytest.raises(httpx.TransportError):
            await _rpc(client, url, INIT)


async def test_capability_url_is_sole_auth_and_headers_are_never_inspected() -> None:
    from loop.mcp import MCPBridge

    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        public = bridge.register("p0", _seat(port := _kernel(), "p0"))
        bridge.register("p1", _seat(port, "p1"))
        tokens = {_token(public), _token(bridge.local_url("p1"))}
        assert len(tokens) == 2  # every seat gets its own key
        assert all(len(t) >= 43 and re.fullmatch(r"[A-Za-z0-9_-]+", t) for t in tokens)
        assert _token(bridge.local_url("p0")) == _token(public)
        url = bridge.local_url("p0")
        bare = await client.post(url, content=json.dumps(INIT))  # no headers at all
        assert bare.status_code == 200
        noisy = await _rpc(client, url, INIT, headers={
            **HEADERS, "Authorization": "Bearer definitely-wrong", "X-Api-Key": "nope",
            "Mcp-Session-Id": "bogus-session"})
        assert noisy.status_code == 200
        assert noisy.content == (await _rpc(client, url, INIT)).content


async def test_public_and_local_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    from loop.mcp import MCPBridge

    monkeypatch.delenv("LOOP_MCP_PUBLIC_URL", raising=False)
    async with asyncio.timeout(30), MCPBridge() as bridge:
        public = bridge.register("p1", _seat(_kernel(), "p1"))
        tok = _token(public)
        assert public == f"http://host.docker.internal:{bridge.port}/mcp/{tok}"
        assert bridge.local_url("p1") == f"http://127.0.0.1:{bridge.port}/mcp/{tok}"
    monkeypatch.setenv("LOOP_MCP_PUBLIC_URL", "https://tunnel-7f.example.dev/")
    async with asyncio.timeout(30), MCPBridge() as bridge:
        public = bridge.register("p1", _seat(_kernel(), "p1"))
        tok = _token(public)
        assert public == f"https://tunnel-7f.example.dev/mcp/{tok}"
        assert bridge.local_url("p1") == f"http://127.0.0.1:{bridge.port}/mcp/{tok}"
    async with asyncio.timeout(30), MCPBridge(public_base_url="https://x.example") as bridge:
        public = bridge.register("p1", _seat(_kernel(), "p1"))
        assert public == f"https://x.example/mcp/{_token(public)}"


async def test_jsonrpc_garbage_is_answered_without_killing_the_server() -> None:
    from loop.mcp import MCPBridge

    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", _seat(_kernel(), "p1"))
        url = bridge.local_url("p1")
        bad = await client.post(url, content=b"{not json", headers=HEADERS)
        assert bad.status_code == 400 or bad.json()["error"]["code"] == -32700
        unknown = await _rpc(client, url, {"jsonrpc": "2.0", "id": 3, "method": "no/such"})
        assert unknown.status_code == 200 and unknown.json()["error"]["code"] == -32601
        neg, _ = await _call(client, url, "await_turn", {"cursor": -1})
        assert neg.get("status") != "ready"
        ghost, _ = await _call(client, url, "no_such_tool", {"turn_id": "p1:1"})
        assert ghost.get("status") != "accepted"
        assert (await _rpc(client, url, INIT)).status_code == 200


# --------------------------------------------------------------------- tools/list


async def test_tools_list_is_frozen_and_adds_required_turn_id_without_mutating_specs() -> None:
    from loop.mcp import MCPBridge

    env = SequentialEnv()
    port = _kernel(env)
    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", _seat(port, "p1"))  # p1 owes nothing at t=0
        assert env.awaiting("p1") is False
        url = bridge.local_url("p1")
        body = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        first = await _rpc(client, url, body)
        tools = {t["name"]: t for t in first.json()["result"]["tools"]}
        assert set(tools) == {"await_turn", "move"}
        cursor = tools["await_turn"]["inputSchema"]["properties"]["cursor"]
        assert cursor["type"] == "integer"
        move = tools["move"]["inputSchema"]
        assert move["properties"]["turn_id"]["type"] == "string"
        assert set(move["required"]) == {"n", "turn_id"}
        assert move["properties"]["n"] == MOVE_SCHEMA["properties"]["n"]
        assert move["additionalProperties"] is False
        assert "Make your move." in tools["move"]["description"]
        assert env.spec.json_schema == MOVE_SCHEMA  # the contract's schema is untouched
        port.begin(60.0)
        env.turn = "p1"  # the game moved on; the catalog must not
        again = await _rpc(client, url, body)
        assert again.content == first.content
        assert env.spec.json_schema == MOVE_SCHEMA


# --------------------------------------------------------------------- await_turn


async def test_await_turn_idle_hold_is_byte_stable_with_exact_hint() -> None:
    from loop.mcp import MCPBridge

    port = _kernel()
    port.begin(60.0)  # deadline_s now ticks down: it must not leak into the response
    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", _seat(port, "p1"), hold_sec=0.15)
        url = bridge.local_url("p1")
        raws, elapsed = [], []
        for _ in range(2):
            start = time.monotonic()
            obs, raw = await _call(client, url, "await_turn", {"cursor": 0}, rid=9)
            elapsed.append(time.monotonic() - start)
            raws.append(raw)
            assert obs["status"] == "waiting"
            assert obs["cursor"] == 0 and obs["events"] == []
            assert obs.get("turn_id") is None
            assert "Call await_turn(cursor=0) again now." in obs.values()
        assert raws[0] == raws[1]
        assert all(0.12 <= e < 3.0 for e in elapsed), elapsed


async def test_hold_does_not_block_other_seats() -> None:
    from loop.mcp import MCPBridge

    port = _kernel()
    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", _seat(port, "p1"), hold_sec=1.0)
        bridge.register("p0", _seat(port, "p0"))
        holding = asyncio.ensure_future(_call(client, bridge.local_url("p1"), "await_turn",
                                              {"cursor": 0}))
        await asyncio.sleep(0.05)
        start = time.monotonic()
        assert (await _rpc(client, bridge.local_url("p0"), INIT)).status_code == 200
        assert time.monotonic() - start < 0.5
        assert not holding.done()
        assert (await holding)[0]["status"] == "waiting"


@pytest.mark.parametrize("asked", [0.15, 25.0, 30.0, 999.0])
async def test_hold_sec_is_capped_at_25s(asked: float) -> None:
    from loop.mcp import MCPBridge

    recorder = RecordingPort()
    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", recorder, hold_sec=asked)
        obs, _ = await _call(client, bridge.local_url("p1"), "await_turn", {"cursor": 0})
    assert obs["status"] == "waiting"
    assert recorder.holds and all(h == pytest.approx(min(asked, 25.0)) for h in recorder.holds)


async def test_await_turn_wakes_when_the_seat_becomes_owed() -> None:
    from loop.mcp import MCPBridge

    env = SequentialEnv()
    port = _kernel(env)
    port.begin(60.0)
    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", _seat(port, "p1"), hold_sec=10.0)
        bridge.register("p0", _seat(port, "p0"))
        start = time.monotonic()
        waiter = asyncio.ensure_future(_call(client, bridge.local_url("p1"), "await_turn",
                                             {"cursor": 0}))
        p0, _ = await _call(client, bridge.local_url("p0"), "await_turn", {"cursor": 0})
        assert p0["status"] == "ready" and isinstance(p0["turn_id"], str)
        ack, _ = await _call(client, bridge.local_url("p0"), "move",
                             {"n": 3, "turn_id": p0["turn_id"]})
        assert ack["status"] == "accepted"
        p1, _ = await waiter
        assert time.monotonic() - start < 5.0  # woken by the kernel, not the 10s hold
        assert p1["status"] == "ready" and isinstance(p1["turn_id"], str)
        assert env.moves == [("p0", 3)]  # turn_id was stripped before the contract saw it


# --------------------------------------------------------------------- full hidden-info game


async def test_sealed_bid_over_live_http_idempotency_and_redaction() -> None:
    from loop.core import Trial, random_seat, run_trial
    from loop.mcp import MCPBridge

    sealed = _sealed_bid()
    env, log, raw_seen = sealed.SealedBidEnv(), [], []
    checks: dict[str, Any] = {}

    async with MCPBridge() as bridge, httpx.AsyncClient(timeout=30) as client:

        async def http_seat(seat_id: str, port: Any, rng: Any) -> None:
            bridge.register(seat_id, port, hold_sec=1.0)
            url = bridge.local_url(seat_id)
            assert (await _rpc(client, url, INIT)).status_code == 200
            assert (await _rpc(client, url, INITIALIZED)).status_code == 202
            cursor, obs = 0, {}
            while obs.get("status") != "ready":
                obs, raw = await _call(client, url, "await_turn", {"cursor": cursor})
                raw_seen.append(raw)
                cursor = obs["cursor"]
            turn = obs["turn_id"]
            checks["turn"] = turn
            checks["missing"], _ = await _call(client, url, "bid", {"amount": 41})
            checks["stale"], _ = await _call(client, url, "bid",
                                             {"amount": 41, "turn_id": f"{seat_id}:999"})
            checks["ok"], _ = await _call(client, url, "bid", {"amount": 41, "turn_id": turn})
            checks["replay"], _ = await _call(client, url, "bid", {"amount": 41, "turn_id": turn})
            checks["conflict"], _ = await _call(client, url, "bid",
                                                {"amount": 42, "turn_id": turn})
            while obs["status"] != "ended":
                obs, raw = await _call(client, url, "await_turn", {"cursor": cursor})
                raw_seen.append(raw)
                cursor = obs["cursor"]

        trial = Trial("t-0", "sealed_bid", {}, 42, "main",
                      (("seat_0", "mcp"), ("seat_1", "policy:random")))
        async with asyncio.timeout(60):
            outcome = await run_trial(env, trial, {"seat_0": http_seat, "seat_1": random_seat},
                                      log.append, trial_timeout_sec=30.0)

    assert outcome.status == "completed", outcome
    assert checks["missing"]["status"] == "rejected"
    assert checks["stale"] == {**checks["stale"], "status": "rejected", "code": "stale_token"}
    assert checks["ok"]["status"] == "accepted"
    assert checks["replay"]["status"] == "accepted"
    assert checks["conflict"]["status"] == "rejected"
    assert checks["conflict"]["code"] == "idempotency_conflict"
    assert env.bids["seat_0"] == 41
    actions = [e for e in log if e.kind == "action" and e.seat == "seat_0"]
    assert len(actions) == 1 and actions[0].data["action_id"] == checks["turn"]
    assert actions[0].data["payload"] == {"amount": 41}  # turn_id never reaches the log
    deals = {e.seat: e.data["canary"] for e in log if e.kind == "private.valuation"}
    seen = b"".join(raw_seen)
    assert deals["seat_0"].encode() in seen  # it did see its own private deal...
    assert deals["seat_1"].encode() not in seen  # ...and never the other seat's
    assert b'"kernel"' not in seen and b"trial.meta" not in seen
    kinds = [json.loads(json.loads(r)["result"]["content"][0]["text"]) for r in raw_seen]
    assert kinds[-1]["status"] == "ended"


# --------------------------------------------------------------------- token scrubbing


def test_scrub_tokens_examples() -> None:
    from loop.mcp import scrub_tokens

    tok = secrets.token_urlsafe(32)
    text = (f"GET http://host.docker.internal:8123/mcp/{tok} 200\n"
            f'{{"url": "https://t.example/mcp/{tok}", "n": 1}}\n'
            f"Traceback (most recent call last):\n  File x, in post\n"
            f"httpx.ConnectError: /mcp/{tok}?x=1#frag\n"
            "health: /mcp/health and /mcp/" + "a" * 31 + " stay\n")
    out = scrub_tokens(text)
    assert tok not in out
    assert out.count("/mcp/<REDACTED>") == 3
    assert "/mcp/health" in out and "/mcp/" + "a" * 31 + " stay" in out
    assert "?x=1#frag" in out and out.endswith(" stay\n")
    assert json.loads(out.splitlines()[1])["url"] == "https://t.example/mcp/<REDACTED>"


@settings(max_examples=200, suppress_health_check=[HealthCheck.too_slow])
@given(prefix=st.text(), suffix=st.text(), tok=st.text(URL_SAFE, min_size=32, max_size=90))
def test_scrub_tokens_property(prefix: str, suffix: str, tok: str) -> None:
    from loop.mcp import scrub_tokens

    out = scrub_tokens(f"{prefix}/mcp/{tok}{suffix}")
    assert f"/mcp/{tok}" not in out
    assert TOKEN_RE.search(out) is None
    assert "/mcp/<REDACTED>" in out
    assert scrub_tokens(out) == out


@given(text=st.text().filter(lambda t: "/mcp/" not in t))
def test_scrub_tokens_leaves_unrelated_text_alone(text: str) -> None:
    from loop.mcp import scrub_tokens

    assert scrub_tokens(text) == text


def test_scrub_file_rewrites_in_place(tmp_path: Path) -> None:
    from loop.mcp import scrub_file

    tok = secrets.token_urlsafe(32)
    traj = tmp_path / "trajectory.json"
    traj.write_text(json.dumps({"steps": [{"tool": "await_turn",
                                           "server": f"http://h:1/mcp/{tok}"}],
                                "note": "/mcp/health"}, indent=2), encoding="utf-8")
    log = tmp_path / "job.log"
    log.write_text("".join(f"line {i} /mcp/{tok}\n" for i in range(500)), encoding="utf-8")
    scrub_file(traj)
    scrub_file(log)
    for path in (traj, log):
        assert tok not in path.read_text(encoding="utf-8")
    data = json.loads(traj.read_text(encoding="utf-8"))
    assert data["steps"][0]["server"] == "http://h:1/mcp/<REDACTED>"
    assert data["note"] == "/mcp/health"
    assert log.read_text(encoding="utf-8").count("/mcp/<REDACTED>\n") == 500


# --- v0.2.5 hardening regressions -------------------------------------------------------


def test_tool_injects_turn_id_into_every_union_branch() -> None:
    from loop.core import ActionSpec
    from loop.mcp import TURN_ID, _tool

    union = {"anyOf": [
        {"type": "object", "properties": {"kind": {"const": "a"}}, "required": ["kind"]},
        {"properties": {"kind": {"const": "b"}, "n": {"type": "integer"}}},
    ]}
    tool = _tool(ActionSpec("post", "d", copy.deepcopy(union)))["inputSchema"]
    assert tool["type"] == "object" and "properties" not in tool
    for branch in tool["anyOf"]:
        assert branch["type"] == "object" and branch["properties"]["turn_id"] == TURN_ID
        assert branch["required"][-1] == "turn_id"
    assert tool["anyOf"][0]["required"] == ["kind", "turn_id"]
    oneof = _tool(ActionSpec("post", "d", {"oneOf": [{"type": "object"}]}))["inputSchema"]
    assert oneof["oneOf"][0]["required"] == ["turn_id"]
    clash = {"anyOf": [{"type": "object"}, {"properties": {"turn_id": {}}}]}
    with pytest.raises(ValueError, match="turn_id"):
        _tool(ActionSpec("post", "d", clash))


def test_tool_accepts_the_public_board_template_schema() -> None:
    from loop.core import ActionSpec
    from loop.kit import PublicBoard
    from loop.mcp import _tool

    board = PublicBoard("template", {"offer": {"item": ["wheat", "ore"], "price": [1, 2]}})
    tool = _tool(ActionSpec("post", "d", board.schema))["inputSchema"]
    assert all(b["required"][-1] == "turn_id" for b in tool["anyOf"]) and "properties" not in tool


@pytest.mark.parametrize(("body", "status"), [
    ({}, 400), ({"id": 1}, 400), ({"id": 1, "method": 5}, 400), ({"method": 5}, 400),
    ({"jsonrpc": "2.0", "method": "notifications/initialized"}, 202),
    ({"jsonrpc": "2.0", "id": 1, "result": {}}, 202),
    ({"jsonrpc": "2.0", "id": 1, "error": {"code": -1, "message": "x"}}, 202),
])
async def test_only_true_notifications_and_responses_get_202(body: dict, status: int) -> None:
    from loop.mcp import MCPBridge

    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", _seat(_kernel(), "p1"))
        resp = await _rpc(client, bridge.local_url("p1"), body)
        assert resp.status_code == status
        if status == 400:
            assert resp.json()["error"]["code"] == -32600


async def test_deeply_nested_json_is_a_parse_error_not_a_500() -> None:
    from loop.mcp import MCPBridge

    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", _seat(_kernel(), "p1"))
        url = bridge.local_url("p1")
        resp = await client.post(url, content=b"[" * 200_000, headers=HEADERS)
        assert resp.status_code == 400 and resp.json()["error"]["code"] == -32700
        assert (await _rpc(client, url, INIT)).status_code == 200


async def test_oversized_body_is_413_with_a_jsonrpc_error() -> None:
    from loop.mcp import MCPBridge

    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", _seat(_kernel(), "p1"))
        resp = await client.post(bridge.local_url("p1"), content=b" " * (2 * 1024 * 1024),
                                 headers=HEADERS)
        assert resp.status_code == 413 and resp.json()["error"]["code"] == -32600


@pytest.mark.parametrize("raw", [0, False, [], "", [1]])
async def test_falsy_or_non_dict_arguments_are_invalid_params(raw: Any) -> None:
    from loop.mcp import MCPBridge

    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", _seat(_kernel(), "p1"))
        resp = await _rpc(client, bridge.local_url("p1"), {
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "await_turn", "arguments": raw}})
        assert resp.json()["error"]["code"] == -32602


async def test_null_or_absent_arguments_mean_empty_and_await_turn_rejects_unknown_keys() -> None:
    from loop.mcp import MCPBridge

    port = RecordingPort()
    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", port)
        url = bridge.local_url("p1")
        for params in ({"name": "await_turn", "arguments": None}, {"name": "await_turn"}):
            resp = await _rpc(client, url, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                            "params": params})
            assert json.loads(resp.json()["result"]["content"][0]["text"])["status"] == "waiting"
        out, _ = await _call(client, url, "await_turn", {"cursor": 0, "turn_id": "x", "z": 1})
        assert out["code"] == "schema_invalid" and len(port.holds) == 2


async def test_huge_cursor_is_clamped_to_sys_maxsize() -> None:
    import sys

    from loop.core import ObsBatch
    from loop.mcp import MCPBridge

    seen: list[int] = []

    class Port(RecordingPort):
        async def observe(self, seat_id: str, cursor: int, timeout_s: float = 0.0) -> Any:
            seen.append(cursor)
            return ObsBatch("waiting", 0, None, ())

    async with asyncio.timeout(30), MCPBridge() as bridge, httpx.AsyncClient() as client:
        bridge.register("p1", Port())
        await _call(client, bridge.local_url("p1"), "await_turn", {"cursor": 10**30})
    assert seen == [sys.maxsize]


async def test_local_url_follows_the_bind_host() -> None:
    from loop.mcp import MCPBridge

    async with asyncio.timeout(30), MCPBridge(host="0.0.0.0") as bridge:
        bridge.register("p1", RecordingPort())
        tok = bridge._tokens["p1"]
        assert bridge.local_url("p1") == f"http://127.0.0.1:{bridge.port}/mcp/{tok}"
        for host, want in (("", "127.0.0.1"), ("::", "[::1]"), ("::1", "[::1]"),
                           ("127.0.0.2", "127.0.0.2")):
            bridge.host = host
            assert bridge.local_url("p1") == f"http://{want}:{bridge.port}/mcp/{tok}"


def test_scrub_file_scrubs_the_bare_token(tmp_path: Path) -> None:
    from loop.mcp import scrub_file, scrub_text

    tok = "AbC-dEf_0123456789AbC-dEf_0123456789AbC"
    src = tmp_path / "t.json"
    src.write_text(json.dumps({"x": f"bare {tok} and https://h/mcp/{tok}"}))
    scrub_file(src, tmp_path / "o.json", tok)
    assert tok not in (tmp_path / "o.json").read_text()
    assert scrub_text(f"a{tok}b", tok) == "a<REDACTED>b" and scrub_text("x", "") == "x"
