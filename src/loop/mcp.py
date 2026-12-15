"""Capability-URL MCP bridge: one seat's `ActionPort` served as stateless Streamable HTTP.

`POST /mcp/<token>` carries one JSON-RPC message and gets one JSON reply. The unguessable
token in the URL is the only credential (some agent CLIs cannot send MCP HTTP headers), so no
header is ever read and the URL must be scrubbed from anything kept: see `scrub_tokens`.
"""

from __future__ import annotations

import copy
import json
import os
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from aiohttp import web

from loop import __version__
from loop.core import ActionPort, ActionSpec, ObsBatch, scrub_tokens

MAX_HOLD_SEC = 25.0  # under the ~30s tool-call timeouts of common agent CLIs and proxies
PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")  # newest first
INSTRUCTIONS = ("You occupy one seat in a multi-agent contract. Call await_turn(cursor=0). "
                "When its status is 'ready', read the events and call one action tool with the "
                "returned turn_id, then call await_turn again with the returned cursor. Stop "
                "when the status is 'ended'.")
AWAIT_TURN = {
    "name": "await_turn",
    "description": "Wait for news in the contract: returns the events you may see past `cursor`, "
                   "and a turn_id once you owe an action. Follow the returned hint.",
    "inputSchema": {
        "type": "object",
        "properties": {"cursor": {"type": "integer", "minimum": 0, "default": 0,
                                  "description": "The cursor of your last await_turn result."}},
        "additionalProperties": False,
    },
}
TURN_ID = {"type": "string", "description": "The turn_id of your latest 'ready' await_turn."}
_METHODS = ("initialize", "notifications/initialized", "ping", "tools/list", "tools/call")


def scrub_text(text: str, token: str = "") -> str:
    """`text` without capability URLs, nor the bare (or URL/JSON-escaped) `token`."""
    text = scrub_tokens(text)
    for form in {token, quote(token, safe=""), json.dumps(token)[1:-1]} - {""}:
        text = text.replace(form, "<REDACTED>")
    return text


def scrub_file(src: Path, dst: Path | None = None, token: str = "") -> None:
    """Write `src` with its capability URLs scrubbed to `dst` (default: back in place)."""
    text = scrub_text(Path(src).read_text(encoding="utf-8", errors="replace"), token)
    target = Path(dst or src)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class _Seat:
    """What one token unlocks: a seat's port and the tool catalog frozen at registration."""

    seat_id: str
    port: ActionPort
    hold_sec: float
    tools: tuple[dict[str, Any], ...]


def _deref_branch(node: Any, root: dict[str, Any]) -> Any:
    if isinstance(node, dict) and isinstance(ref := node.get("$ref"), str) and ref.startswith("#/"):
        target: Any = root
        for part in ref[2:].split("/"):
            if not isinstance(target, dict) or part not in target:
                return node
            target = target[part]
        if isinstance(target, dict):
            return {**copy.deepcopy(target), **{k: v for k, v in node.items() if k != "$ref"}}
    return node


def _tool(spec: ActionSpec) -> dict[str, Any]:
    """An action as an MCP tool: a copy of its schema plus the required `turn_id`."""
    schema = copy.deepcopy(spec.json_schema)
    if spec.name == AWAIT_TURN["name"]:
        raise ValueError(f"action {spec.name!r} collides with the reserved await_turn")
    branches: list[Any] = []
    for key in ("anyOf", "oneOf"):
        if isinstance(schema.get(key), list):
            schema[key] = [_deref_branch(b, schema) for b in schema[key]]
            branches.extend(schema[key])
    for node in branches or [schema]:  # a union carries turn_id in every object branch
        if not isinstance(node, dict) or "turn_id" in node.get("properties", {}):
            raise ValueError(f"action {spec.name!r} collides with the reserved turn_id")
        node.setdefault("properties", {})["turn_id"] = TURN_ID
        node.setdefault("type", "object")
        node["required"] = [*node.get("required", ()), "turn_id"]
    if branches and schema.get("additionalProperties") is False:
        schema.setdefault("properties", {})["turn_id"] = TURN_ID
    schema.setdefault("type", "object")
    return {"name": spec.name, "description": spec.description, "inputSchema": schema}


def _rejected(code: str, reason: str) -> dict[str, Any]:
    return {"status": "rejected", "code": code, "reason": reason}


def _turn(obs: ObsBatch) -> dict[str, Any]:
    """An observation as the `await_turn` result. Nothing here depends on the wall clock, so
    an idle hold repeats byte for byte (and stays cacheable in the caller's context)."""
    hint = {"waiting": f"Call await_turn(cursor={obs.cursor}) again now.",
            "ready": f"Call one action tool with turn_id={json.dumps(obs.action_token)}, then "
                     f"await_turn(cursor={obs.cursor}).",
            "ended": "The contract has ended. Stop calling tools."}[obs.status]
    events = [{"seq": e.seq, "kind": e.kind, "seat": e.seat, "data": e.data} for e in obs.events]
    return {"status": obs.status, "cursor": obs.cursor, "turn_id": obs.action_token,
            "events": events, "hint": hint}


async def _await_turn(seat: _Seat, args: dict[str, Any]) -> dict[str, Any]:
    cursor = args.get("cursor", 0)
    if extra := set(args) - {"cursor"}:
        return _rejected("schema_invalid", f"await_turn takes only cursor, got {sorted(extra)}")
    if isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0:
        return _rejected("bad_cursor", "cursor must be a non-negative integer")
    return _turn(await seat.port.observe(seat.seat_id, min(cursor, sys.maxsize), seat.hold_sec))


async def _call(seat: _Seat, params: Any) -> dict[str, Any]:
    """`tools/call`: the result is one text item holding a JSON object."""
    raw = params.get("arguments") if isinstance(params, dict) else None
    args = {} if raw is None else raw
    if not isinstance(params, dict) or not isinstance(args, dict):
        raise _RpcError(-32602, "tools/call needs params {name, arguments: object}")
    name = params.get("name")
    if name == AWAIT_TURN["name"]:
        out = await _await_turn(seat, args)
    elif name not in {tool["name"] for tool in seat.tools}:
        out = _rejected("unknown_action", f"no such tool: {name!r}")
    elif not isinstance(args.get("turn_id"), str):
        out = _rejected("schema_invalid", "turn_id is required: pass the turn_id of your "
                                          "latest 'ready' await_turn")
    else:
        payload = {k: v for k, v in args.items() if k != "turn_id"}
        ack = await seat.port.act(seat.seat_id, args["turn_id"], name, payload)
        out = {"status": ack.status, "code": ack.code, "reason": ack.reason}
    return {"content": [{"type": "text", "text": json.dumps(out)}],
            "isError": out["status"] == "rejected"}


async def _dispatch(seat: _Seat, method: str, params: Any) -> dict[str, Any]:
    if method == "initialize":
        asked = params.get("protocolVersion") if isinstance(params, dict) else None
        version = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        return {"protocolVersion": version, "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "loop", "version": __version__},
                "instructions": INSTRUCTIONS}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": list(seat.tools)}
    if method == "tools/call":
        return await _call(seat, params)
    raise _RpcError(-32601, f"Method not found: {method}")


def _reply(rid: Any, result: Any = None, *, error: tuple[int, str] | None = None,
           status: int = 200) -> web.Response:
    body = {"error": {"code": error[0], "message": error[1]}} if error else {"result": result}
    return web.Response(status=status, content_type="application/json",
                        body=json.dumps({"jsonrpc": "2.0", "id": rid, **body}).encode())


def _is_one_way(message: dict[str, Any]) -> bool:
    """A true notification, or a client's response to a server request: neither gets a reply."""
    method = message.get("method")
    if "id" not in message:
        return isinstance(method, str)
    return method is None and ("result" in message or "error" in message)


class MCPBridge:
    """An aiohttp server (`async with`) that exposes registered seats, one token each."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0,
                 public_base_url: str | None = None) -> None:
        self.host, self.port, self._public = host, port, public_base_url
        self._seats: dict[str, _Seat] = {}  # token -> seat
        self._tokens: dict[str, str] = {}  # seat_id -> token
        self.seen: dict[str, set[str]] = {}  # seat_id -> MCP methods it has called so far
        self._runner: web.AppRunner | None = None

    async def __aenter__(self) -> MCPBridge:
        app = web.Application()
        app.router.add_route("*", "/mcp/{token:.*}", self._handle)
        # No access log: it would write every capability URL. A hold still in flight at
        # exit is cancelled after `shutdown_timeout` (a finished trial has none).
        self._runner = web.AppRunner(app, access_log=None, shutdown_timeout=1.0)
        await self._runner.setup()
        await web.TCPSite(self._runner, self.host, self.port).start()
        self.port = self._runner.addresses[0][1]
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._seats.clear()
        self._tokens.clear()
        if self._runner is not None:
            await self._runner.cleanup()

    def register(self, seat_id: str, port: ActionPort, *, hold_sec: float = MAX_HOLD_SEC) -> str:
        """Mint a fresh token for `seat_id` (voiding any earlier one); return its public URL."""
        tools = (AWAIT_TURN, *(_tool(spec) for spec in port.action_specs(seat_id)))
        self.revoke(seat_id)
        token = secrets.token_urlsafe(32)
        hold_sec = max(0.0, min(hold_sec, MAX_HOLD_SEC))
        self._seats[token] = _Seat(seat_id, port, hold_sec, tools)
        self._tokens[seat_id], self.seen[seat_id] = token, set()
        base = (self._public or os.environ.get("LOOP_MCP_PUBLIC_URL")
                or f"http://host.docker.internal:{self.port}")
        return f"{base.rstrip('/')}/mcp/{token}"

    def __contains__(self, seat_id: str) -> bool:
        return seat_id in self._tokens

    def local_url(self, seat_id: str) -> str:
        """The seat's URL for processes on this host. `KeyError` once revoked."""
        host = ("127.0.0.1" if self.host in ("0.0.0.0", "") else
                "[::1]" if self.host in ("::", "::1") else self.host)
        return f"http://{host}:{self.port}/mcp/{self._tokens[seat_id]}"

    def revoke(self, seat_id: str) -> None:
        """Void the seat's token: its URL answers 404 from now on."""
        self._seats.pop(self._tokens.pop(seat_id, ""), None)

    async def _handle(self, request: web.Request) -> web.Response:
        if request.method != "POST":
            return web.Response(status=405, headers={"Allow": "POST"})
        seat = self._seats.get(request.match_info["token"])
        if seat is None:
            return web.Response(status=404)
        try:
            message = json.loads(await request.read())
        except web.HTTPRequestEntityTooLarge:
            return _reply(None, error=(-32600, "Request too large"), status=413)
        except (ValueError, RecursionError):
            return _reply(None, error=(-32700, "Parse error"), status=400)
        if not isinstance(message, dict):
            return _reply(None, error=(-32600, "Invalid Request"), status=400)
        method = message.get("method")
        if method in _METHODS:
            self.seen[seat.seat_id].add(method)
        if _is_one_way(message):
            return web.Response(status=202)  # a notification or a client response: no reply
        if "id" not in message or not isinstance(method, str):
            return _reply(None, error=(-32600, "Invalid Request"), status=400)
        try:
            return _reply(message["id"], await _dispatch(seat, method, message.get("params")))
        except _RpcError as exc:
            return _reply(message["id"], error=(exc.code, str(exc)))
        except Exception as exc:  # the port's own failure: name it, never echo its text
            return _reply(message["id"], error=(-32603, f"Internal error: {type(exc).__name__}"))
