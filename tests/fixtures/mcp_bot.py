"""Stdlib-only Streamable-HTTP MCP client bot used as a REAL out-of-process seat in S2 tests.

As a script (an `@exec` seat): reads `LOOP_MCP_URL` and `LOOP_SEAT_ID`, deliberately prints its
capability URL to stdout and stderr (the harness must scrub it from every log it keeps), plays
`initialize` -> `notifications/initialized` -> `tools/list` -> `await_turn` -> `bid` -> drains
`await_turn` until `"ended"`, appending every raw response body to `--log` when given.

    mcp_bot.py [--amount N] [--log PATH] [--pidfile PATH] [--hang]

`--hang` never exits after bidding (the harness must kill it: no orphans). As a module it
exposes `post()` and `play()` for the fake Harbor executable.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any

ACCEPT = "application/json, text/event-stream"


def post(url: str, body: dict[str, Any], log: str | None = None) -> tuple[int, bytes]:
    """POST one JSON-RPC message with NO auth headers; return (HTTP status, raw body)."""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Accept": ACCEPT})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    if log:
        with open(log, "ab") as f:
            f.write(raw + b"\n")
    return status, raw


def tool(url: str, rid: int, name: str, args: dict[str, Any], log: str | None) -> dict:
    status, raw = post(url, {"jsonrpc": "2.0", "id": rid, "method": "tools/call",
                             "params": {"name": name, "arguments": args}}, log)
    assert status == 200, (status, raw)
    return json.loads(json.loads(raw)["result"]["content"][0]["text"])


def handshake(url: str, log: str | None = None) -> dict[str, int]:
    statuses = {}
    statuses["initialize"], _ = post(url, {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "mcp_bot", "version": "0"}}}, log)
    statuses["initialized"], _ = post(
        url, {"jsonrpc": "2.0", "method": "notifications/initialized"}, log)
    statuses["tools/list"], _ = post(url, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                                     log)
    return statuses


def play(url: str, amount: int, log: str | None = None, drain: bool = True) -> dict:
    """Bid `amount` on the first owed turn; optionally drain until the trial ends."""
    handshake(url, log)
    cursor, rid, ack = 0, 10, None
    while True:
        rid += 1
        obs = tool(url, rid, "await_turn", {"cursor": cursor}, log)
        cursor = obs["cursor"]
        if obs["status"] == "ended":
            return ack or {}
        if obs["status"] == "ready" and ack is None:
            rid += 1
            ack = tool(url, rid, "bid", {"amount": amount, "turn_id": obs["turn_id"]}, log)
            if not drain:
                return ack


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--amount", type=int, default=37)
    parser.add_argument("--log")
    parser.add_argument("--pidfile")
    parser.add_argument("--hang", action="store_true")
    args = parser.parse_args()
    url, seat = os.environ["LOOP_MCP_URL"], os.environ["LOOP_SEAT_ID"]
    if args.pidfile:
        with open(args.pidfile, "w") as f:
            f.write(str(os.getpid()))
    print(f"bot {seat} connecting to {url}", flush=True)
    print(f"bot {seat} stderr leak {url}", file=sys.stderr, flush=True)
    play(url, args.amount, args.log, drain=not args.hang)
    while args.hang:
        time.sleep(1)


if __name__ == "__main__":
    main()
