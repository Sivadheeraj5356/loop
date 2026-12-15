"""Out-of-process seats that reach the trial through an `MCPBridge` capability URL: a sandboxed
Harbor trial (driven only through the `harbor` CLI, never imported) or a local argv (`exec:`).

Either way the child runs in its own session, its output is kept only token-scrubbed, and
nothing it started outlives the seat.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import random
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from loop.core import ActionAck, ActionPort, InfraError, ObsBatch, SeatRunner
from loop.mcp import INSTRUCTIONS, MCPBridge, scrub_file, scrub_tokens
from loop.store import log_line

ENVS = ("docker", "daytona", "modal", "e2b")
EXEC_STOP_SEC = 2.0  # how long a local seat gets to exit on SIGINT
L1_TIMEOUT_SEC = 600.0  # a cold image build is slow; a healthy probe takes seconds
_FLAGS = ("--path", "--env", "--agent", "--model", "--trial-name", "--trials-dir", "--config",
          "--extra-docker-compose", "--allow-environment-host")
_HANDSHAKE = ("initialize", "notifications/initialized", "tools/list")
_TASK_TOML = '[[environment.mcp_servers]]\nname = "loop"\ntransport = "streamable-http"\n'
_DOCKERFILE = ("FROM ubuntu:24.04\nRUN apt-get update && apt-get install -y --no-install-recommends"
               " curl ca-certificates && rm -rf /var/lib/apt/lists/*\nWORKDIR /app\n")
_OVERLAY = 'services:\n  main:\n    extra_hosts:\n      - "host.docker.internal:host-gateway"\n'
_TASK = ("You play seat `{seat}` of a multi-agent game through the tools of the `loop` MCP "
         f"server. {INSTRUCTIONS} Use no other tool and touch no files.")
# What Harbor's `oracle` agent runs in the sandbox: the bare MCP handshake, for `doctor`.
_SOLVE_SH = """#!/bin/bash
set -eu
for body in '{"id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18",\
"capabilities":{},"clientInfo":{"name":"loop-oracle","version":"0"}}}' \\
  '{"method":"notifications/initialized"}' '{"id":2,"method":"tools/list"}'; do
  curl -fsS -H 'Content-Type: application/json' -d "$body" __URL__
done
"""


def build_task_dir(mcp_url: str, instruction: str, *, parent: Path | None = None) -> Path:
    """A fresh mode-0700 Harbor task whose one MCP server is `mcp_url`. It holds the raw
    capability URL: the caller deletes it."""
    task = Path(tempfile.mkdtemp(prefix="loop-task-", dir=parent))
    files = {"task.toml": f"{_TASK_TOML}url = {json.dumps(mcp_url)}\n",  # JSON string = TOML
             "instruction.md": f"{instruction}\n",
             "environment/Dockerfile": _DOCKERFILE,
             "solution/solve.sh": _SOLVE_SH.replace("__URL__", shlex.quote(mcp_url)),
             "tests/test.sh": "#!/bin/sh\nexit 0\n"}
    for name, text in files.items():
        (task / name).parent.mkdir(exist_ok=True)
        (task / name).write_text(text, encoding="utf-8")
    (task / "solution" / "solve.sh").chmod(0o700)
    (task / "tests" / "test.sh").chmod(0o700)
    return task


def build_harbor_cmd(task_dir: Path, *, env: str, agent: str, trial_name: str, trials_dir: Path,
                     mcp_url: str, model: str | None = None,
                     harbor_bin: str = "harbor") -> list[str]:
    """The `harbor trial start` argv (config and compose overlay are written into `task_dir`).
    The capability URL is never in it: argv is readable by every local user."""
    if env not in ENVS:
        raise ValueError(f"harbor env must be one of {ENVS}, got {env!r}")
    config = Path(task_dir) / "trial.config.json"
    # Harbor ignores --path/--trial-name once -c is given, so the config repeats them.
    config.write_text(json.dumps({"task": {"path": str(task_dir)}, "trial_name": trial_name,
                                  "trials_dir": str(trials_dir), "verifier": {"disable": True}}))
    cmd = [harbor_bin, "trial", "start", "--path", str(task_dir), "--env", env, "--agent", agent,
           "--trial-name", trial_name, "--trials-dir", str(trials_dir), "-c", str(config)]
    if model:
        cmd += ["--model", model]
    host = urlsplit(mcp_url).hostname or ""
    if env == "docker":  # Linux containers do not resolve host.docker.internal on their own
        overlay = Path(task_dir) / "docker-compose.loop.yaml"
        overlay.write_text(_OVERLAY)
        cmd += ["--extra-docker-compose", str(overlay)]
    elif host not in ("localhost", "host.docker.internal", "::1") and not host.startswith("127."):
        cmd += ["--allow-environment-host", host]
    return cmd


def _logger(trial_dir: Path, seat_id: str, url: str) -> Callable[[str], None]:
    """Log a seat's lines to the job's `job.log` with `url` and its token scrubbed."""
    token = url.rsplit("/", 1)[1]

    def log(text: str) -> None:
        clean = scrub_tokens(text).replace(token, "<REDACTED>")
        log_line(trial_dir.parent, f"{trial_dir.name}/{seat_id}: {clean}")

    return log


async def _pump(stream: asyncio.StreamReader, log: Callable[[str], None]) -> None:
    while True:
        try:
            raw = await stream.readline()
        except ValueError:  # a line over the reader's limit is dropped, never logged raw
            continue
        if not raw:
            return
        log(raw.decode("utf-8", "replace"))


async def _supervise(cmd: list[str], log: Callable[[str], None], stop_wait_sec: float,
                     env: dict[str, str] | None = None) -> int:
    """Run `cmd` in its own session until it exits. However this returns (exit, error or
    cancellation) the child got SIGINT, `stop_wait_sec` to finish, and its whole process
    group SIGKILL. Never SIGTERM: Harbor installs no handler for it and would leak sandboxes.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env=env, start_new_session=True, limit=2 ** 22)
    except OSError as exc:
        raise InfraError(f"cannot launch {cmd[0]}: {exc.strerror}") from exc
    pump = asyncio.ensure_future(_pump(proc.stdout, log))
    try:
        return await proc.wait()
    finally:
        try:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.send_signal(signal.SIGINT)
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(stop_wait_sec):
                        await proc.wait()
        finally:  # synchronous, so even a second cancellation cannot skip it
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)  # pgid == pid: it leads its own session
            pump.cancel()
        await proc.wait()
        await asyncio.wait([pump], timeout=1.0)  # EOF, unless an escaped child holds the pipe


def _compose_down(docker_bin: str, project: str, log: Callable[[str], None]) -> None:
    """Remove what Harbor's compose project left behind (its own cleanup dies on SIGKILL)."""
    cmd = [docker_bin, "compose", "-p", project, "down", "-v", "--remove-orphans"]
    try:
        subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        log(f"docker compose down failed: {exc}")


def _harbor_error(out_dir: Path, code: int) -> str:
    """Harbor `trial.run()` and `oracle` often exit 0 on failure; inspect their files too."""
    if code:
        return f"harbor exited with status {code} (see job.log)"
    result = out_dir / "result.json"
    if result.is_file():
        with contextlib.suppress(OSError, ValueError):
            exc = json.loads(result.read_text(encoding="utf-8")).get("exception_info")
            if isinstance(exc, dict):
                kind = exc.get("exception_type") or "error"
                msg = exc.get("exception_message") or ""
                return scrub_tokens(f"harbor {kind}: {msg}")[:240]
    exit_file = out_dir / "agent" / "exit-code.txt"
    if exit_file.is_file():
        rc = exit_file.read_text(encoding="utf-8", errors="replace").strip()
        if rc and rc != "0":
            return f"harbor agent exited with status {rc} (see job.log)"
    return ""


def make_harbor_seat(bridge: MCPBridge, *, agent: str, env: str, trial_dir: Path,
                     model: str | None = None, harbor_bin: str = "harbor",
                     docker_bin: str = "docker", sigint_wait_sec: float = 90.0) -> SeatRunner:
    """A seat played by a Harbor agent in a sandbox. Its token-scrubbed `trajectory.json`
    lands in `trial_dir/seats/<seat_id>/`; everything else Harbor wrote is deleted."""
    if env not in ENVS:
        raise ValueError(f"harbor env must be one of {ENVS}, got {env!r}")
    if shutil.which(harbor_bin) is None:
        raise ValueError(f"{harbor_bin} is not an executable (try `loop doctor harbor`)")

    async def runner(seat_id: str, port: ActionPort, _rng: random.Random) -> None:
        work = Path(tempfile.mkdtemp(prefix="loop-harbor-"))
        name = f"loop-{secrets.token_hex(6)}"  # Harbor's compose project is `<name>__env`
        try:
            url = bridge.register(seat_id, port)
            log = _logger(trial_dir, seat_id, url)
            task = build_task_dir(url, _TASK.format(seat=seat_id), parent=work)
            cmd = build_harbor_cmd(task, env=env, agent=agent, trial_name=name, mcp_url=url,
                                   trials_dir=work / "trials", model=model, harbor_bin=harbor_bin)
            out_dir = work / "trials" / name
            try:
                code = await _supervise(cmd, log, sigint_wait_sec)
            finally:
                if env == "docker":
                    await asyncio.to_thread(_compose_down, docker_bin, f"{name}__env", log)
                trajectory = out_dir / "agent" / "trajectory.json"
                if trajectory.is_file():
                    scrub_file(trajectory, trial_dir / "seats" / seat_id / "trajectory.json")
            if err := _harbor_error(out_dir, code):
                raise InfraError(err)
        finally:
            bridge.revoke(seat_id)
            shutil.rmtree(work, ignore_errors=True)

    return runner


def make_exec_seat(bridge: MCPBridge, argv: Sequence[str], *, trial_dir: Path,
                   free_text_contract: bool = False,
                   unsafe_host_seats: bool = False) -> SeatRunner:
    """A seat played by a local process: `argv` is executed as given, never through a shell,
    with `LOOP_MCP_URL` (loopback) and `LOOP_SEAT_ID` in its environment."""
    if isinstance(argv, str | bytes) or not isinstance(argv, Sequence):
        raise TypeError("exec seat argv must be a sequence of strings, never a shell string")
    if not argv or not all(isinstance(arg, str) for arg in argv):
        raise ValueError(f"exec seat argv must be a non-empty sequence of strings: {argv!r}")
    if shutil.which(argv[0]) is None:
        raise ValueError(f"not an executable file: {argv[0]}")
    if free_text_contract and not unsafe_host_seats:
        raise ValueError("this contract carries other seats' free text and an exec seat runs "
                         "unsandboxed on this host; pass --unsafe-host-seats to allow it")

    async def runner(seat_id: str, port: ActionPort, _rng: random.Random) -> None:
        bridge.register(seat_id, port)
        url = bridge.local_url(seat_id)
        env = {**os.environ, "LOOP_MCP_URL": url, "LOOP_SEAT_ID": seat_id}
        try:
            code = await _supervise(list(argv), _logger(trial_dir, seat_id, url), EXEC_STOP_SEC,
                                    env)
        finally:
            bridge.revoke(seat_id)
        if code:
            raise RuntimeError(f"{argv[0]} exited with status {code} (see job.log)")

    return runner


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "ok": ok, "detail": scrub_tokens(detail)}


def _probe(name: str, argv: list[str], needs: Sequence[str] = ()) -> dict[str, Any]:
    """Run `argv`; it passes when it exits 0 and its output names every flag in `needs`."""
    env = {**os.environ, "COLUMNS": "200", "NO_COLOR": "1"}  # unwrapped, uncoloured --help
    try:
        proc = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=60, env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return _check(name, False, f"{argv[0]}: {exc}")
    out, err = proc.stdout.strip(), proc.stderr.strip()
    if proc.returncode:
        return _check(name, False, (err or out or f"exit status {proc.returncode}")[-300:])
    missing = [f for f in needs if not re.search(rf"(?<![\w-]){f}(?![\w-])", out)]
    if missing:
        return _check(name, False, f"missing flags: {' '.join(missing)}")
    return _check(name, True, f"{len(needs)} flags present" if needs else out[:100] or "ok")


class _IdlePort:
    """The doctor's seat: no actions and never a turn, only something to register."""

    def action_specs(self, _seat_id: str) -> tuple[()]:
        return ()

    async def observe(self, _seat_id: str, cursor: int, _timeout_s: float = 0.0) -> ObsBatch:
        return ObsBatch("waiting", cursor, None, ())

    async def act(self, *_call: Any) -> ActionAck:
        return ActionAck("rejected", "stale_token")


def _live(bridge: MCPBridge, seat_id: str) -> bool:
    try:
        return bool(bridge.local_url(seat_id))
    except KeyError:
        return False


async def _l1(harbor_bin: str, docker_bin: str) -> list[dict[str, Any]]:
    """A real `oracle` trial in Docker whose solve.sh handshakes with a live bridge."""
    work = Path(tempfile.mkdtemp(prefix="loop-doctor-"))
    try:
        async with MCPBridge(host=os.environ.get("LOOP_MCP_HOST", "0.0.0.0")) as bridge:
            seat = make_harbor_seat(bridge, agent="oracle", env="docker", harbor_bin=harbor_bin,
                                    docker_bin=docker_bin, trial_dir=work / "doctor",
                                    sigint_wait_sec=30.0)
            try:
                async with asyncio.timeout(L1_TIMEOUT_SEC):
                    await seat("doctor", _IdlePort(), random.Random(0))
                failure = ""
            except (InfraError, TimeoutError) as exc:
                log = work / "job.log"  # already scrubbed
                tail = log.read_text(encoding="utf-8").splitlines()[-5:] if log.exists() else []
                failure = " | ".join([str(exc) or "timed out", *tail])
            unseen = [m for m in _HANDSHAKE if m not in bridge.seen.get("doctor", ())]
            revoked = "doctor" not in bridge.seen or not _live(bridge, "doctor")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return [_check("l1_trial", not failure, failure or "oracle trial exited 0"),
            _check("l1_mcp", not unseen, f"sandbox never sent: {', '.join(unseen)}" if unseen
                   else "sandbox reached the bridge: initialize, 202 on initialized, tools/list"),
            _check("l1_cleanup", revoked, "capability revoked, task dir deleted" if revoked
                   else "capability URL still live after the trial")]


async def doctor_harbor(*, harbor_bin: str = "harbor", docker_bin: str = "docker",
                        l1: bool = True) -> dict[str, Any]:
    """L0: the Harbor CLI, the flags this module passes it, and Docker. L1 (only when L0
    passed): one live trial. Returns `{"ok", "checks": [{"name", "ok", "detail"}]}`."""
    checks = [
        _probe("harbor_version", [harbor_bin, "--version"]),
        _probe("flags", [harbor_bin, "trial", "start", "--help"], _FLAGS),
        _probe("docker", [docker_bin, "version", "--format", "{{.Server.Version}}"]),
    ]
    if l1 and all(c["ok"] for c in checks):
        checks += await _l1(harbor_bin, docker_bin)
    elif l1:
        checks.append(_check("l1_trial", False, "skipped: fix the checks above first"))
    return {"ok": all(c["ok"] for c in checks), "checks": checks}
