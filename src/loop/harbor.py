"""Out-of-process MCP seats: Harbor CLI sandboxes (never `import harbor`) and local `exec:`."""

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

from loop.core import ActionPort, InfraError, SeatRunner, scrub_tokens
from loop.mcp import INSTRUCTIONS, MCPBridge, scrub_file, scrub_text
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
_TASK = (f"You play seat `{{seat}}` via the `loop` MCP server. {INSTRUCTIONS} "
         "Use no other tool and touch no files.")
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
    """Create a mode-0700 Harbor task pointing at `mcp_url` (caller deletes it)."""
    task = Path(tempfile.mkdtemp(prefix="loop-task-", dir=parent))
    files = {"task.toml": f"{_TASK_TOML}url = {json.dumps(mcp_url)}\n",  # JSON string = TOML
             "instruction.md": f"{instruction}\n",
             "environment/Dockerfile": _DOCKERFILE,
             "solution/solve.sh": _SOLVE_SH.replace("__URL__", shlex.quote(mcp_url)),
             "tests/test.sh": "#!/bin/sh\nexit 0\n"}
    for name, text in files.items():
        (task / name).parent.mkdir(exist_ok=True)
        (task / name).write_text(text, encoding="utf-8")
    for script in ("solution/solve.sh", "tests/test.sh"):
        (task / script).chmod(0o700)
    return task


def build_harbor_cmd(task_dir: Path, *, env: str, agent: str, trial_name: str, trials_dir: Path,
                     mcp_url: str, model: str | None = None,
                     harbor_bin: str = "harbor") -> list[str]:
    """Build `harbor trial start` argv; never puts the capability URL in `ps`-visible argv."""
    if env not in ENVS:
        raise ValueError(f"harbor env must be one of {ENVS}, got {env!r}")
    host = urlsplit(mcp_url).hostname or ""
    if env != "docker" and host == "host.docker.internal":
        raise InfraError(f"set LOOP_MCP_PUBLIC_URL for remote harbor env {env!r}")
    config = Path(task_dir) / "trial.config.json"
    # Harbor ignores --path/--trial-name once -c is given, so the config repeats them.
    config.write_text(json.dumps({"task": {"path": str(task_dir)}, "trial_name": trial_name,
                                  "trials_dir": str(trials_dir), "verifier": {"disable": True}}))
    cmd = [harbor_bin, "trial", "start", "--path", str(task_dir), "--env", env, "--agent", agent,
           "--trial-name", trial_name, "--trials-dir", str(trials_dir), "-c", str(config)]
    if model:
        cmd += ["--model", model]
    if env == "docker":  # Linux containers do not resolve host.docker.internal on their own
        overlay = Path(task_dir) / "docker-compose.loop.yaml"
        overlay.write_text(_OVERLAY)
        cmd += ["--extra-docker-compose", str(overlay)]
    elif host not in ("localhost", "host.docker.internal", "::1") and not host.startswith("127."):
        cmd += ["--allow-environment-host", host]
    return cmd


def _logger(trial_dir: Path, seat_id: str, url: str) -> Callable[[str], None]:
    """Append token-scrubbed seat stdout lines to `seats/<seat_id>/stdout.log`."""
    token, path = url.rsplit("/", 1)[1], trial_dir / "seats" / seat_id / "stdout.log"
    def log(text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(scrub_text(text, token).rstrip("\r\n") + "\n")
    return log


def _job_logger(trial_dir: Path, seat_id: str) -> Callable[[str], None]:
    """Job-level notes (cleanup failures) go to `job.log`, not a seat's stdout."""
    return lambda text: log_line(trial_dir.parent, f"{trial_dir.name}/{seat_id}: {text}")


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
                     env: dict[str, str] | None = None, cwd: Path | None = None) -> int:
    """Run `cmd` in its own session; teardown sends SIGINT (never SIGTERM), then SIGKILL pgid."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env=env, cwd=cwd, start_new_session=True, limit=2 ** 22)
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
        finally:  # the kill is synchronous, so even a second cancellation cannot skip it
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)  # pgid == pid: it leads its own session
            try:
                await asyncio.wait([pump], timeout=1.0)
            finally:
                pump.cancel()
                if (transport := getattr(proc, "_transport", None)) is not None:
                    transport.close()  # an escaped grandchild holding stdio must not block `wait`
        await asyncio.gather(pump, return_exceptions=True)
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(1.0):
                await proc.wait()


def _compose_down(docker_bin: str, project: str, log: Callable[[str], None]) -> None:
    """Remove Harbor's compose project (its own cleanup dies on SIGKILL)."""
    try:
        subprocess.run([docker_bin, "compose", "-p", project, "down", "-v", "--remove-orphans"],
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        log(f"docker compose down failed: {exc}")


def _safe(out_dir: Path, *parts: str) -> Path | None:
    """`out_dir/parts` if it is a regular file reached without symlinks and inside `out_dir`
    (the sandbox wrote these files; a symlink there would exfiltrate host files)."""
    path = out_dir.joinpath(*parts)
    linked = any(out_dir.joinpath(*parts[:i + 1]).is_symlink() for i in range(len(parts)))
    inside = path.is_file() and path.resolve().is_relative_to(out_dir.resolve())
    return path if inside and not linked else None


def _harbor_error(out_dir: Path, code: int, token: str = "", seat_id: str = "") -> str:
    """Harbor `trial.run()` and `oracle` can exit 0 on failure; inspect their files too."""
    where = f"(see seats/{seat_id}/stdout.log)"
    if code:
        return f"harbor exited with status {code} {where}"
    if result := _safe(out_dir, "result.json"):
        with contextlib.suppress(OSError, ValueError):
            exc = json.loads(result.read_text(encoding="utf-8")).get("exception_info")
            if isinstance(exc, dict):
                kind, msg = exc.get("exception_type") or "error", exc.get("exception_message") or ""
                return scrub_text(f"harbor {kind}: {msg}", token)[:240]
    if exit_file := _safe(out_dir, "agent", "exit-code.txt"):
        rc = exit_file.read_text(encoding="utf-8", errors="replace").strip()
        if rc and rc != "0":
            return f"harbor agent exited with status {rc} {where}"
    return ""


def make_harbor_seat(bridge: MCPBridge, *, agent: str, env: str, trial_dir: Path,
                     model: str | None = None, harbor_bin: str = "harbor",
                     docker_bin: str = "docker", sigint_wait_sec: float = 90.0) -> SeatRunner:
    """Run one Harbor sandbox seat; keep only its scrubbed `trajectory.json`."""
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
                    await asyncio.to_thread(_compose_down, docker_bin, f"{name}__env",
                                            _job_logger(trial_dir, seat_id))
                if trajectory := _safe(out_dir, "agent", "trajectory.json"):
                    scrub_file(trajectory, trial_dir / "seats" / seat_id / "trajectory.json",
                               url.rsplit("/", 1)[1])
            if err := _harbor_error(out_dir, code, url.rsplit("/", 1)[1], seat_id):
                raise InfraError(err)
        finally:
            bridge.revoke(seat_id)
            shutil.rmtree(work, ignore_errors=True)

    return runner


def _exec_argv(cmd: str) -> list[str]:
    """A literal file path (spaces and all) runs as-is, else shell-like words (never a shell)."""
    if os.path.isfile(cmd) or shutil.which(cmd):
        return [cmd]
    try:
        argv = shlex.split(cmd)
    except ValueError as exc:
        raise ValueError(f"bad exec seat command {cmd!r}: {exc}") from None
    if not argv:
        raise ValueError("exec seat needs a command: exec:<path> [args...]")
    return argv


def make_seat(spec: str, bridge: MCPBridge, *, trial_dir: Path, free_text_contract: bool = False,
              unsafe_host_seats: bool = False) -> SeatRunner:
    """A seat from its `-s` spec: `exec:<cmd> [args]`, `claude-code[:<model>]` or
    `harbor:<agent>[@<env>][=<model>]`."""
    if spec.startswith("exec:"):
        return make_exec_seat(bridge, _exec_argv(spec[5:]), trial_dir=trial_dir,
                              free_text_contract=free_text_contract,
                              unsafe_host_seats=unsafe_host_seats)
    if spec == "claude-code" or spec.startswith("claude-code:"):
        return make_claude_seat(bridge, model=spec.partition(":")[2] or "haiku",
                                trial_dir=trial_dir)
    head, eq, model = spec.removeprefix("harbor:").partition("=")
    left, at, right = head.rpartition("@")  # `acp:opencode@1.3.9@docker`: split at the last @
    agent, env = (left, right) if at and (right in ENVS or "@" not in left) else (head, "")
    if not agent or (at and not env) or (eq and not model) or not spec.startswith("harbor:"):
        raise ValueError(f"bad seat {spec!r}; expected harbor:<agent>[@<env>][=<model>]")
    return make_harbor_seat(bridge, agent=agent, env=env or "docker", model=model or None,
                            trial_dir=trial_dir)


def make_exec_seat(bridge: MCPBridge, argv: Sequence[str], *, trial_dir: Path,
                   free_text_contract: bool = False,
                   unsafe_host_seats: bool = False) -> SeatRunner:
    """Run a local process seat via `argv` (never a shell) with `LOOP_MCP_URL`."""
    if (isinstance(argv, str | bytes) or not isinstance(argv, Sequence)
            or not argv or not all(isinstance(arg, str) for arg in argv)):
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
            raise RuntimeError(f"{argv[0]} exited with status {code} "
                               f"(see seats/{seat_id}/stdout.log)")

    return runner


CLAUDE_SETTINGS = '{"showThinkingSummaries": true}'
_CLAUDE_FLAGS = ("--setting-sources", "--strict-mcp-config", "--mcp-config", "--tools",
                 "--allowedTools", "--system-prompt", "--settings", "--output-format")


def claude_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """`base` (default `os.environ`) minus what would pull `claude` off the subscription."""
    return {k: v for k, v in (os.environ if base is None else base).items()
            if k not in ("CLAUDECODE", "ANTHROPIC_API_KEY")
            and (k == "CLAUDE_CODE_OAUTH_TOKEN" or not k.startswith("CLAUDE_CODE_"))}


def build_claude_cmd(mcp_config: Path, *, model: str, seat_id: str,
                     claude_bin: str = "claude") -> list[str]:
    """`claude -p` argv with every host tool off; the capability URL lives only in `mcp_config`."""
    prompt = f"You are seat `{seat_id}`. Call await_turn now and keep playing until it says ended."
    return [claude_bin, "-p", prompt, "--setting-sources", "", "--strict-mcp-config",
            "--mcp-config", str(mcp_config), "--tools", "", "--allowedTools", "mcp__loop",
            "--system-prompt", INSTRUCTIONS, "--settings", CLAUDE_SETTINGS,
            "--output-format", "stream-json", "--verbose", "--model", model]


def make_claude_seat(bridge: MCPBridge, *, model: str, trial_dir: Path,
                     claude_bin: str = "claude") -> SeatRunner:
    """Run `claude -p` on the claude.ai subscription as one seat, in an empty temp cwd.

    `--tools ""` plus `--strict-mcp-config` leave it only the loop tools, so this seat needs no
    `--unsafe-host-seats`. Its stream-json stdout goes to `seats/<id>/stdout.log`.
    """
    if not re.fullmatch(r"[A-Za-z0-9][\w.\[\]:/-]*", model):
        raise ValueError(f"bad claude-code model {model!r}; expected claude-code[:<model>]")
    if shutil.which(claude_bin) is None:
        raise ValueError(f"{claude_bin} is not an executable (try `loop doctor claude`)")

    async def runner(seat_id: str, port: ActionPort, _rng: random.Random) -> None:
        bridge.register(seat_id, port)
        work: Path | None = None
        try:
            work = Path(tempfile.mkdtemp(prefix="loop-claude-"))  # mode 0700
            url = bridge.local_url(seat_id)
            config = {"mcpServers": {"loop": {"type": "http", "url": url}}}
            fd = os.open(work / "mcp.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(config, fh)
            (work / "cwd").mkdir()
            cmd = build_claude_cmd(work / "mcp.json", model=model, seat_id=seat_id,
                                   claude_bin=claude_bin)
            code = await _supervise(cmd, _logger(trial_dir, seat_id, url), EXEC_STOP_SEC,
                                    claude_env(), work / "cwd")
        finally:
            bridge.revoke(seat_id)
            if work is not None:
                shutil.rmtree(work, ignore_errors=True)
        if code:
            raise RuntimeError(f"claude exited with status {code} "
                               f"(see seats/{seat_id}/stdout.log)")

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
    """Minimal ActionPort stub for L1 doctor registration (no actions)."""

    def action_specs(self, _seat_id: str) -> tuple[()]:
        return ()


async def _l1(harbor_bin: str, docker_bin: str) -> list[dict[str, Any]]:
    """Run an `oracle` Docker trial whose solve.sh handshakes with a live bridge."""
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
                log = work / "doctor" / "seats" / "doctor" / "stdout.log"  # already scrubbed
                tail = log.read_text(encoding="utf-8").splitlines()[-5:] if log.exists() else []
                failure = " | ".join([str(exc) or "timed out", *tail])
            unseen = [m for m in _HANDSHAKE if m not in bridge.seen.get("doctor", ())]
            revoked = "doctor" not in bridge
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return [_check("l1_trial", not failure, failure or "oracle trial exited 0"),
            _check("l1_mcp", not unseen, f"sandbox never sent: {', '.join(unseen)}" if unseen
                   else "sandbox reached the bridge: initialize, 202 on initialized, tools/list"),
            _check("l1_cleanup", revoked, "capability revoked, task dir deleted" if revoked
                   else "capability URL still live after the trial")]


async def doctor_harbor(*, harbor_bin: str = "harbor", docker_bin: str = "docker",
                        l1: bool = True) -> dict[str, Any]:
    """L0 (Harbor CLI, flags, Docker) + optional live L1 oracle trial."""
    checks = [
        _probe("harbor_version", [harbor_bin, "--version"]),
        _probe("flags", [harbor_bin, "trial", "start", "--help"], _FLAGS),
        _probe("docker", [docker_bin, "version", "--format", "{{.Server.Version}}"]),
    ]
    if l1:
        checks += (await _l1(harbor_bin, docker_bin) if all(c["ok"] for c in checks)
                   else [_check("l1_trial", False, "skipped: fix the checks above first")])
    return {"ok": all(c["ok"] for c in checks), "checks": checks}


def doctor_claude(claude_bin: str = "claude") -> dict[str, Any]:
    """The `claude` binary, the flags the seat passes, and a claude.ai subscription login."""
    checks = [_probe("claude_version", [claude_bin, "--version"])]
    if not checks[0]["ok"]:
        return {"ok": False, "checks": [*checks, _check("claude_auth", False, "skipped")]}
    checks.append(_probe("claude_flags", [claude_bin, "--help"], _CLAUDE_FLAGS))
    try:
        proc = subprocess.run([claude_bin, "auth", "status"], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=30, env=claude_env())
    except (OSError, subprocess.TimeoutExpired) as exc:
        checks.append(_check("claude_auth", False, f"{claude_bin}: {exc}"))
    else:
        out = (proc.stdout.strip() or proc.stderr.strip())
        try:
            info = json.loads(out)
        except ValueError:
            info = {}
        info = info if isinstance(info, dict) else {}
        ok = proc.returncode == 0 and info.get("loggedIn", True) is not False
        detail = (f"logged in via {info.get('authMethod', 'claude')}" if ok else
                  f"not logged in: run `{claude_bin} auth login` ({out[-200:]})")
        checks.append(_check("claude_auth", ok, detail))
    return {"ok": all(c["ok"] for c in checks), "checks": checks}
