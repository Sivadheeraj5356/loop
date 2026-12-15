"""Python upstream repo adapter: 1 virtualenv subprocess per trial over a 3-message JSONL pipe."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import os
import re
import signal
import sys
from asyncio.subprocess import PIPE, Process
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loop.core import Event, InfraError, Outcome, Vis
from loop.store import EVENTS_FILE, EventWriter, log_line, no_nan, write_result

CompleteFn = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]
_EmitFn = Callable[..., None]
_dumps = functools.partial(json.dumps, sort_keys=True, allow_nan=False, separators=(",", ":"))
_SEAT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_AUX_RE = re.compile(r"^\$aux:[a-z0-9][a-z0-9_-]{0,47}$")
_RESERVED = frozenset({"trial.start", "trial.meta", "trial.end"})
_CREDENTIAL_RE = re.compile(r"(?:^|_)(?:(?:API)?KEY|TOKEN|SECRET|PASSWORD|CREDENTIALS?)(?:_|$)"
                            r"|^(?:OPENAI|ANTHROPIC|GEMINI|COHERE|MISTRAL|AZURE_STORAGE|LOOP_MCP)_"
                            r"|(?:^|_)(?:PAT|COOKIE)$|^(?:DATABASE_URL|SSH_AUTH_SOCK)$", re.I)

# Stdlib-only child bootstrap (zero `loop` imports): dups fd 1 & redirects stdout->stderr FIRST.
_BOOTSTRAP = """
import os, sys
_fd = os.dup(1); os.dup2(2, 1); sys.stdout = sys.stderr; os.environ["LOOP_PROTO_FD"] = str(_fd)
import contextlib, importlib, importlib.util, json, threading
from pathlib import Path
_out = os.fdopen(_fd, "w", buffering=1, encoding="utf-8", closefd=False)
_lock = threading.Lock()
def _send(m):
    _out.write(json.dumps(m, allow_nan=False, separators=(",", ":")) + "\\n"); _out.flush()
class AdapterHost:
    _n = 0
    def event(self, kind, data, *, vis="public", seat=None):
        v = list(vis) if isinstance(vis, tuple) else vis
        m = {"op": "event", "vis": v, "kind": kind, "data": data}
        with _lock: _send(m if seat is None else {**m, "seat": seat})
    def complete(self, seat, request, *, call_id=None):
        with _lock:
            self._n += 1; cid = str(self._n if call_id is None else call_id)
            _send({"op": "complete", "id": cid, "seat": seat, "request": request})
            if not (raw := sys.stdin.buffer.readline()): raise RuntimeError("host closed pipe")
        rep = json.loads(raw.decode("utf-8"))
        if rep.get("id") != cid or not rep.get("ok"): raise RuntimeError(rep.get("error", "failed"))
        return rep["response"]
    def outcome(self, status="completed", metrics=None, *, fault=None, reason=""):
        with _lock:
            _send({"op": "outcome", "status": status, "fault": fault,
                   "metrics": {} if metrics is None else metrics, "reason": reason})
tgt, entry, seed, params = sys.argv[1], sys.argv[2], int(sys.argv[3]), json.loads(sys.argv[4])
sys.argv = [tgt]
try:
    if (p := Path(tgt)).is_file() or tgt.endswith(".py"):
        r = p.resolve(); sys.path.insert(0, str(r.parent))
        sp = importlib.util.spec_from_file_location("_loop_upstream", r)
        mod = importlib.util.module_from_spec(sp); sys.modules[sp.name] = mod
        sp.loader.exec_module(mod)
    else: sys.path.insert(0, os.getcwd()); mod = importlib.import_module(tgt)
    if entry and hasattr(res := getattr(mod, entry)(AdapterHost(), params, seed), "__await__"):
        import asyncio; asyncio.run(res)
finally:
    for fn in (_out.flush, lambda: os.close(_fd)):
        with contextlib.suppress(OSError): fn()
""".strip()


def scrub_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of `env` (default `os.environ`) stripped of all provider credentials."""
    return {k: v for k, v in (os.environ if env is None else env).items()
            if not _CREDENTIAL_RE.search(k)}


def _check_seat(seat: Any, *, allow_aux: bool) -> bool:
    if isinstance(seat, str) and allow_aux and _AUX_RE.fullmatch(seat):
        return True
    if isinstance(seat, str) and _SEAT_RE.fullmatch(seat):
        return False
    raise ValueError(f"invalid seat id: {seat!r}")


def _handle_event(msg: dict[str, Any], emit: _EmitFn) -> None:
    kind, data, raw_vis = msg.get("kind"), msg.get("data"), msg.get("vis")
    if not isinstance(kind, str) or not kind or kind in _RESERVED or not isinstance(data, dict):
        raise ValueError(f"invalid event: kind={kind!r}")
    vis: Vis = (raw_vis if raw_vis in ("public", "kernel") else tuple(raw_vis)
                if isinstance(raw_vis, list) and raw_vis
                and all(isinstance(s, str) and _SEAT_RE.fullmatch(s) for s in raw_vis) else "")
    if not vis:
        raise ValueError(f"invalid event vis: {raw_vis!r}")
    if (seat := msg.get("seat")) is not None:
        _check_seat(seat, allow_aux=(vis == "kernel"))
    emit(kind, data, vis=vis, seat=seat)


async def _handle_complete(msg: dict[str, Any], proc: Process, trial_dir: Path,
                           complete_fn: CompleteFn | None, emit: _EmitFn) -> None:
    cid, req = msg.get("id"), msg.get("request")
    if not (bool(cid) if isinstance(cid, str) else type(cid) is int) or not isinstance(req, dict):
        raise ValueError("complete requires non-empty 'id' and dict 'request'")
    is_aux, seat = _check_seat(msg.get("seat"), allow_aux=True), msg["seat"]
    _dumps(req)  # refuses overflow floats (1e999 -> inf) before any model call is made
    try:
        resp = await complete_fn(seat, req) if complete_fn else None
        if not isinstance(resp, dict):
            raise TypeError("no complete_fn" if complete_fn is None else "response must be dict")
        reply = _dumps({"id": cid, "ok": True, "response": resp})
    except InfraError:
        raise
    except Exception as exc:
        err = f"model call failed: {type(exc).__name__}"  # never relay provider text to the child
        reply = _dumps({"id": cid, "ok": False, "error": err})
    else:
        if is_aux:
            emit("aux.complete", {"id": cid, "seat": seat, "request": req, "response": resp},
                 vis="kernel", seat=seat)
        else:
            p = trial_dir / "seats" / seat / "calls.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(_dumps({"request": req, "response": resp}) + "\n")
    with contextlib.suppress(AttributeError, BrokenPipeError, ConnectionResetError):
        proc.stdin.write((reply + "\n").encode())  # type: ignore[union-attr]
        await proc.stdin.drain()  # type: ignore[union-attr]


async def _run_protocol(proc: Process, trial_dir: Path, complete_fn: CompleteFn | None,
                        emit: _EmitFn) -> Outcome | None:
    assert proc.stdout is not None
    while raw := await proc.stdout.readline():
        msg = json.loads(raw.decode("utf-8"), parse_constant=no_nan)
        if not isinstance(msg, dict):
            raise ValueError("protocol line must be a JSON object")
        op = msg.get("op")
        if op == "event":
            _handle_event(msg, emit)
        elif op == "complete":
            await _handle_complete(msg, proc, trial_dir, complete_fn, emit)
        elif op == "outcome":
            metrics, reason = msg.get("metrics", {}), msg.get("reason", "")
            if not isinstance(metrics, dict) or not isinstance(reason, str):
                raise ValueError("outcome requires dict 'metrics' and str 'reason'")
            _dumps(metrics)  # rejects overflow floats (e.g. 1e999 -> inf) before sealing
            return Outcome(msg.get("status"), msg.get("fault"), metrics, reason)
        else:
            raise ValueError(f"unknown protocol op: {op!r}")
    return None


async def _drain_stderr(stream: asyncio.StreamReader, trial_dir: Path) -> None:
    while True:
        with contextlib.suppress(ValueError):
            if not (chunk := await stream.readline()):
                return
            if text := chunk.decode("utf-8", "replace").rstrip("\r\n"):
                log_line(trial_dir.parent, f"{trial_dir.name}: {text}")


async def _discard(stream: asyncio.StreamReader) -> None:
    while await stream.read(65536):  # a noisy child must never block on a full pipe
        pass


async def _teardown(proc: Process, stderr_task: asyncio.Task[None], stop_wait_sec: float) -> None:
    if proc.stdin:
        proc.stdin.close()
    drain = asyncio.create_task(_discard(proc.stdout))  # type: ignore[arg-type]
    try:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.send_signal(signal.SIGINT)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), stop_wait_sec)
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(TimeoutError):  # bounded: a grandchild may still hold the pipes
        await asyncio.wait_for(proc.wait(), stop_wait_sec)
    await asyncio.wait([stderr_task, drain], timeout=1.0)
    for task in (stderr_task, drain):
        task.cancel()
    await asyncio.gather(stderr_task, drain, return_exceptions=True)
    proc._transport.close()  # type: ignore[attr-defined]  # release pipes a grandchild holds


async def _execute_child(cmd: list[str], trial_dir: Path, complete_fn: CompleteFn | None,
                         emit: _EmitFn, *, cwd: str | Path | None, env: dict[str, str],
                         timeout_sec: float, stop_wait_sec: float) -> Outcome:
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdin=PIPE, stdout=PIPE, stderr=PIPE, cwd=cwd, env=env,
            start_new_session=True, limit=2**22)
    except OSError as exc:
        return Outcome("error", "infra", reason=f"cannot launch {cmd[0]}: {exc.strerror or exc}")
    stderr_task = asyncio.create_task(_drain_stderr(proc.stderr, trial_dir))  # type: ignore[arg-type]
    try:
        async with asyncio.timeout(timeout_sec):
            outcome = await _run_protocol(proc, trial_dir, complete_fn, emit)
        if proc.stdin:
            proc.stdin.close()
        with contextlib.suppress(TimeoutError):
            grace = stop_wait_sec if outcome else min(1.0, stop_wait_sec)
            await asyncio.wait_for(proc.wait(), grace)
        rc = proc.returncode
        if outcome and outcome.status == "completed" and rc != 0:  # never seal a dirty exit
            return Outcome("error", "env", reason="child did not exit cleanly after its outcome"
                           + ("" if rc is None else f" (status {rc})"))
        return outcome or Outcome("error", "env", reason=(f"child exited with status {rc}"
                                                          if rc else "child sent no outcome"))
    except TimeoutError:
        return Outcome("void", "timeout", reason=f"adapter timed out after {timeout_sec:.3g}s")
    except InfraError as exc:
        return Outcome("error", "infra", reason=f"infra: {exc}")
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        return Outcome("error", "env", reason=f"protocol error: {exc}")
    finally:
        await _teardown(proc, stderr_task, stop_wait_sec)


async def run_adapted_trial(
    target: str | Path, trial_dir: Path, complete_fn: CompleteFn | None = None, *,
    params: dict[str, Any] | None = None, seed: int = 0, python_bin: str | Path = sys.executable,
    entry: str | None = "run", cwd: str | Path | None = None, env: Mapping[str, str] | None = None,
    timeout_sec: float = 60.0, stop_wait_sec: float = 2.0, contract: str | None = None,
    branch: str = "main", provenance: dict[str, Any] | None = None,
) -> Outcome:
    """Run an upstream Python script in a scrubbed virtualenv subprocess and seal `trial_dir`."""
    params = {} if params is None else params
    if not isinstance(params, dict) or type(seed) is not int:
        raise TypeError("params must be a dict and seed must be an int")
    raw, fn = str(target), entry or ""
    if isinstance(target, str) and ":" in raw and not Path(raw).is_file():
        head, _, tail = raw.rpartition(":")
        raw, fn = (head, tail) if head and (not tail or tail.isidentifier()) else (raw, fn)
    target_str, params_json, trial_dir = (
        str(Path(raw).resolve()) if Path(raw).is_file() else raw, _dumps(params), Path(trial_dir))
    trial_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(python_bin), "-u", "-c", _BOOTSTRAP, target_str, fn, str(seed), params_json]
    with EventWriter(trial_dir / EVENTS_FILE) as writer:
        seq = 0
        def emit(kind: str, data: dict[str, Any], vis: Vis = "public",
                 seat: str | None = None) -> None:
            nonlocal seq
            ts = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            writer.append(Event(seq, kind, data, vis, seat, ts))
            seq += 1
        emit("trial.start", {"adapter": "python", "contract": contract or Path(target_str).stem})
        emit("trial.meta", {"branch": branch, "from_state": None,
                            "params": json.loads(params_json), "seed": seed}, vis="kernel")
        outcome = await _execute_child(
            cmd, trial_dir, complete_fn, emit, cwd=cwd, env=scrub_env(env),
            timeout_sec=timeout_sec, stop_wait_sec=stop_wait_sec)
        emit("trial.end", outcome.public())
    write_result(trial_dir, outcome, {"adapter": "python", "target": target_str,
                                      **(provenance or {})})
    return outcome
