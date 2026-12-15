"""S2 red tests: `loop.harbor`, the Harbor CLI launcher (zero `import harbor`) and `@exec` seats.

Contract under test (slice card S2):

- `build_task_dir(mcp_url, instruction, *, parent=None) -> Path`: a fresh mode-0700 directory
  (inside `parent` when given) holding `instruction.md` and a `task.toml` whose one
  `[[environment.mcp_servers]]` entry is `{name, transport = "streamable-http", url}` and
  never carries `headers`.
- `build_harbor_cmd(task_dir, *, env, agent, trial_name, trials_dir, mcp_url, model=None,
  harbor_bin="harbor") -> list[str]`: `harbor trial start --path <task_dir> --env <env>
  --agent <agent> --trial-name <id> --trials-dir <dir> -c <config.json>` with config
  `{"verifier": {"disable": true}}`; never `--allow-agent-host`; `--extra-docker-compose
  <overlay mapping host.docker.internal:host-gateway>` only for `docker`;
  `--allow-environment-host <host>` for `daytona|modal|e2b` when the MCP host is not local.
  The capability token never appears in argv (argv is world-readable via `ps`).
- `make_harbor_seat(bridge, *, agent, env, trial_dir, model=None, harbor_bin="harbor",
  docker_bin="docker", sigint_wait_sec=90.0) -> SeatRunner`: registers the seat on the
  `MCPBridge`, launches Harbor with `start_new_session=True`, and on teardown sends SIGINT
  (never SIGTERM), waits `sigint_wait_sec`, SIGKILLs the process group, runs
  `<docker_bin> compose -p <proj> down -v --remove-orphans` in `finally:` when `env ==
  "docker"`, copies `<trials_dir>/<trial_name>/agent/trajectory.json` token-scrubbed to
  `trial_dir/seats/<seat_id>/trajectory.json`, revokes the token and deletes the task dir.
- `make_exec_seat(bridge, argv, *, trial_dir, free_text_contract=False,
  unsafe_host_seats=False) -> SeatRunner`: runs `argv` (a sequence, never a shell string)
  with `LOOP_MCP_URL` (the bridge's local URL) and `LOOP_SEAT_ID`; no process outlives the
  trial; refuses free-text contracts unless `unsafe_host_seats`.
- `doctor_harbor(*, harbor_bin="harbor", docker_bin="docker", l1=True)` (sync, or awaitable)
  -> `{"ok": bool, "checks": [{"name", "ok", "detail"}, ...]}`. L0 checks are named
  `harbor_version`, `flags`, `docker`; L1 check names start with `l1` (an `oracle` agent
  trial against a live capability URL: handshake, `202`, `tools/list`, revocation, cleanup).

Harbor and Docker are played by real executables in `tmp_path` (`fixtures/fake_harbor.py`,
a logging docker stub) so signals, process groups and files are all real.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import inspect
import json
import os
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
TOKEN_RE = re.compile(r"/mcp/[A-Za-z0-9_-]{32,}")
TOKEN = "Zk3v9QpLr2Xw8mN4bT6yH1cJ5dF7gS0aE_-uVxYzQwEr"  # 45 URL-safe chars
L0_CHECKS = {"harbor_version", "flags", "docker"}


# --------------------------------------------------------------------- helpers


def _sealed_bid() -> Any:
    spec = importlib.util.spec_from_file_location("s2h_sealed_bid", ROOT / "examples" /
                                                  "sealed_bid.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sh(path: Path, *argv: str) -> Path:
    """An executable `/bin/sh` wrapper (the venv path may contain spaces: no shebang games)."""
    path.write_text("#!/bin/sh\nexec " + " ".join(shlex.quote(a) for a in argv) + ' "$@"\n')
    path.chmod(0o755)
    return path


def _fake_harbor(tmp_path: Path, **cfg: Any) -> tuple[Path, Path]:
    """A fake `harbor` executable plus the JSONL log it writes."""
    log = tmp_path / "harbor.log.jsonl"
    conf = tmp_path / "harbor.cfg.json"
    conf.write_text(json.dumps({"mode": "graceful", "log": str(log), **cfg}))
    return _sh(tmp_path / "harbor", sys.executable, str(FIXTURES / "fake_harbor.py"),
               str(conf)), log


def _fake_docker(tmp_path: Path, code: int = 0) -> tuple[Path, Path]:
    """A docker stub that logs its argv as JSON lines and exits `code`."""
    log = tmp_path / "docker.log.jsonl"
    script = tmp_path / "docker_stub.py"
    script.write_text(
        "import json, sys\n"
        f"open({str(log)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        f"if {code}:\n"
        "    print('Cannot connect to the Docker daemon. Is the docker daemon running?',"
        " file=sys.stderr)\n"
        f"sys.exit({code})\n")
    return _sh(tmp_path / "docker", sys.executable, str(script)), log


def _records(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


def _field(log: Path, key: str) -> Any:
    found = [r[key] for r in _records(log) if key in r]
    assert found, f"fake never recorded {key!r}: {_records(log)}"
    return found[0]


def _opt(argv: list[str], *names: str) -> str | None:
    for i, arg in enumerate(argv[:-1]):
        if arg in names:
            return argv[i + 1]
    return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_dead(pids: list[int], within: float = 5.0) -> list[int]:
    give_up = time.monotonic() + within
    while time.monotonic() < give_up and any(_alive(p) for p in pids):
        time.sleep(0.05)
    return [p for p in pids if _alive(p)]


def _kill_all(pids: list[int]) -> None:
    for pid in pids:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


def _leaks(root: Path, token: str | None = None) -> list[str]:
    """Files under `root` holding a raw capability URL (or `token` anywhere)."""
    leaked = []
    for path in (p for p in root.rglob("*") if p.is_file()):
        text = path.read_bytes().decode("utf-8", "replace")
        if TOKEN_RE.search(text) or (token and token in text):
            leaked.append(str(path))
    return leaked


def _trial(seat_0_agent: str) -> Any:
    from loop.core import Trial

    return Trial("trial-000", "sealed_bid", {}, 42, "main",
                 (("seat_0", seat_0_agent), ("seat_1", "policy:random")))


def _trial_dir(tmp_path: Path) -> Path:
    trial_dir = tmp_path / "runs" / "job" / "trial-000"
    for seat in ("seat_0", "seat_1"):
        (trial_dir / "seats" / seat).mkdir(parents=True)
    return trial_dir


async def _doctor(**kw: Any) -> dict:
    from loop.harbor import doctor_harbor

    result = doctor_harbor(**kw)
    if inspect.isawaitable(result):
        result = await result
    json.dumps(result)  # structured means serializable
    return result


def _checks(result: dict) -> dict[str, dict]:
    checks = {c["name"]: c for c in result["checks"]}
    assert all(isinstance(c["ok"], bool) and isinstance(c["detail"], str)
               for c in checks.values())
    return checks


# --------------------------------------------------------------------- build_task_dir


def test_build_task_dir_is_private_headerless_and_streamable_http(tmp_path: Path) -> None:
    from loop.harbor import build_task_dir

    url = f"http://host.docker.internal:40123/mcp/{TOKEN}"
    task = build_task_dir(url, "Win the sealed-bid auction.", parent=tmp_path)
    other = build_task_dir(url, "again", parent=tmp_path)
    assert task.parent == tmp_path and other != task
    assert stat.S_IMODE(task.stat().st_mode) == 0o700
    raw = (task / "task.toml").read_text(encoding="utf-8")
    assert "headers" not in raw.lower() and "authorization" not in raw.lower()
    (server,) = tomllib.loads(raw)["environment"]["mcp_servers"]
    assert server["transport"] == "streamable-http"
    assert server["url"] == url
    assert isinstance(server["name"], str) and server["name"]
    assert "Win the sealed-bid auction." in (task / "instruction.md").read_text()


def test_task_toml_validates_against_real_harbor_task_config(tmp_path: Path) -> None:
    from loop.harbor import build_task_dir

    task = build_task_dir(f"https://t.example/mcp/{TOKEN}", "Play.", parent=tmp_path)
    harbor = shutil.which("harbor")
    first = Path(harbor).read_text(errors="replace").splitlines()[0] if harbor else ""
    python = first[2:].strip() if first.startswith("#!") else ""
    if not python or not Path(python).exists():
        pytest.skip("real Harbor install not found")
    check = ("import sys; from pathlib import Path; "
             "from harbor.models.task.task import Task; "
             "t = Task(Path(sys.argv[1])); "
             "print(t.config.environment.mcp_servers[0].transport)")
    proc = subprocess.run([python, "-c", check, str(task)],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "streamable-http"


# --------------------------------------------------------------------- build_harbor_cmd


def _cmd(tmp_path: Path, env: str, url: str, **kw: Any) -> list[str]:
    from loop.harbor import build_harbor_cmd

    task = tmp_path / "task"
    task.mkdir(mode=0o700, exist_ok=True)
    cmd = build_harbor_cmd(task, env=env, agent="claude-code", trial_name="trial-007",
                           trials_dir=tmp_path / "trials", mcp_url=url, **kw)
    assert all(isinstance(a, str) for a in cmd)
    assert cmd[:3] == ["harbor", "trial", "start"]
    assert _opt(cmd, "--path", "-p") == str(task)
    assert _opt(cmd, "--env") == env
    assert _opt(cmd, "--agent", "-a") == "claude-code"
    assert _opt(cmd, "--trial-name") == "trial-007"
    assert _opt(cmd, "--trials-dir") == str(tmp_path / "trials")
    config = json.loads(Path(_opt(cmd, "-c", "--config")).read_text())
    assert config["verifier"]["disable"] is True
    assert "--allow-agent-host" not in cmd
    assert TOKEN not in " ".join(cmd)  # argv is visible to every local user via `ps`
    return cmd


def test_docker_cmd_maps_host_gateway_and_never_allows_environment_host(tmp_path: Path) -> None:
    cmd = _cmd(tmp_path, "docker", f"http://host.docker.internal:40123/mcp/{TOKEN}")
    overlay = _opt(cmd, "--extra-docker-compose")
    assert overlay and "host.docker.internal:host-gateway" in Path(overlay).read_text()
    assert "--allow-environment-host" not in cmd


@pytest.mark.parametrize("env", ["daytona", "modal", "e2b"])
def test_cloud_cmd_allows_the_public_mcp_host_only(tmp_path: Path, env: str) -> None:
    cmd = _cmd(tmp_path, env, f"https://abc123.ngrok.app/mcp/{TOKEN}", model="anthropic/x")
    assert "--extra-docker-compose" not in cmd
    assert _opt(cmd, "--allow-environment-host") == "abc123.ngrok.app"
    assert cmd.count("--allow-environment-host") == 1
    assert _opt(cmd, "--model", "-m") == "anthropic/x"


def test_cloud_cmd_with_local_mcp_host_adds_no_allowance(tmp_path: Path) -> None:
    cmd = _cmd(tmp_path, "modal", f"http://127.0.0.1:40123/mcp/{TOKEN}")
    assert "--allow-environment-host" not in cmd and "--extra-docker-compose" not in cmd


@pytest.mark.parametrize("env", ["local", "kubernetes", "", "docker; rm -rf /"])
def test_unknown_env_is_refused(tmp_path: Path, env: str) -> None:
    from loop.harbor import build_harbor_cmd

    with pytest.raises(ValueError):
        build_harbor_cmd(tmp_path, env=env, agent="oracle", trial_name="t",
                         trials_dir=tmp_path, mcp_url=f"http://127.0.0.1:1/mcp/{TOKEN}")


# --------------------------------------------------------------------- make_harbor_seat


async def _play_harbor(tmp_path: Path, bridge: Any, env: str, **kw: Any) -> tuple[Any, Any,
                                                                                  float]:
    from loop.core import random_seat, run_trial
    from loop.harbor import make_harbor_seat

    sealed = _sealed_bid()
    contract = sealed.SealedBidEnv()
    runner = make_harbor_seat(bridge, agent="oracle", env=env, trial_dir=_trial_dir(tmp_path),
                              **kw)
    start = time.monotonic()
    async with asyncio.timeout(120):
        outcome = await run_trial(contract, _trial("harbor:oracle"),
                                  {"seat_0": runner, "seat_1": random_seat},
                                  trial_timeout_sec=60.0, connect_timeout_sec=60.0)
    return outcome, contract, time.monotonic() - start


async def test_harbor_seat_sigint_teardown_scrubs_revokes_and_cleans(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loop.mcp import MCPBridge

    monkeypatch.delenv("LOOP_MCP_PUBLIC_URL", raising=False)
    harbor, hlog = _fake_harbor(tmp_path, mode="graceful", amount=37)
    docker, dlog = _fake_docker(tmp_path)
    async with MCPBridge() as bridge:
        outcome, contract, _ = await _play_harbor(
            tmp_path, bridge, "docker", harbor_bin=str(harbor), docker_bin=str(docker),
            sigint_wait_sec=10.0)
        url = _field(hlog, "url")
        token = url.rsplit("/mcp/", 1)[1]
        assert url == f"http://host.docker.internal:{bridge.port}/mcp/{token}"
        async with httpx.AsyncClient() as client:
            dead = await client.post(f"http://127.0.0.1:{bridge.port}/mcp/{token}",
                                     content=json.dumps({"jsonrpc": "2.0", "id": 1,
                                                         "method": "tools/list"}))
        assert dead.status_code == 404  # revoked while the bridge itself lives on
    assert outcome.status == "completed", outcome
    assert contract.bids["seat_0"] == 37
    signals = [r["signal"] for r in _records(hlog) if "signal" in r]
    assert "INT" in signals and "TERM" not in signals
    argv, pid = _field(hlog, "argv"), _field(hlog, "pid")
    assert _field(hlog, "sid") == pid  # its own session: SIGKILL on the pgid spares us
    assert "--allow-agent-host" not in argv and _opt(argv, "--env") == "docker"
    assert not Path(_field(hlog, "task_dir")).exists()
    (down,) = _records(dlog)
    assert down[:2] == ["compose", "-p"] and down[2]
    assert down[3:] == ["down", "-v", "--remove-orphans"]
    trial_dir = tmp_path / "runs" / "job" / "trial-000"
    copied = trial_dir / "seats" / "seat_0" / "trajectory.json"
    traj = json.loads(copied.read_text())
    assert traj["mcp_servers"][0]["url"].endswith("/mcp/<REDACTED>")
    assert traj["steps"][0]["note"] == "/mcp/health"
    assert _leaks(tmp_path / "runs", token) == []  # job.log, seat logs, copies
    assert _wait_dead([pid]) == []


async def test_harbor_seat_escalates_to_sigkill_on_the_process_group(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loop.mcp import MCPBridge

    monkeypatch.delenv("LOOP_MCP_PUBLIC_URL", raising=False)
    harbor, hlog = _fake_harbor(tmp_path, mode="stubborn", amount=12)
    docker, dlog = _fake_docker(tmp_path)
    try:
        async with MCPBridge() as bridge:
            outcome, contract, elapsed = await _play_harbor(
                tmp_path, bridge, "docker", harbor_bin=str(harbor), docker_bin=str(docker),
                sigint_wait_sec=0.2)
        assert outcome.status == "completed", outcome
        assert contract.bids["seat_0"] == 12
        pids = [_field(hlog, "pid"), _field(hlog, "grandchild")]
        assert _wait_dead(pids) == [], "harbor or its grandchild survived the teardown"
        signals = [r["signal"] for r in _records(hlog) if "signal" in r]
        assert "INT" in signals and "TERM" not in signals
        assert elapsed < 30.0  # honoured sigint_wait_sec=0.2, not the 90s default
        assert [a[3:] for a in _records(dlog)] == [["down", "-v", "--remove-orphans"]]
    finally:
        _kill_all([r[k] for r in _records(hlog) for k in ("pid", "grandchild") if k in r])


async def test_harbor_seat_on_cloud_env_never_touches_docker(tmp_path: Path) -> None:
    from loop.mcp import MCPBridge

    harbor, hlog = _fake_harbor(tmp_path, mode="graceful", amount=64)
    docker, dlog = _fake_docker(tmp_path)
    port = _free_port()
    async with MCPBridge(port=port, public_base_url=f"http://127.0.0.1:{port}") as bridge:
        outcome, contract, _ = await _play_harbor(
            tmp_path, bridge, "daytona", harbor_bin=str(harbor), docker_bin=str(docker),
            sigint_wait_sec=10.0)
    assert outcome.status == "completed", outcome
    assert contract.bids["seat_0"] == 64
    argv = _field(hlog, "argv")
    assert _opt(argv, "--env") == "daytona" and "--extra-docker-compose" not in argv
    assert _records(dlog) == []  # no `docker compose down` for a cloud sandbox
    assert _wait_dead([_field(hlog, "pid")]) == []


# --------------------------------------------------------------------- make_exec_seat


@pytest.mark.parametrize("argv", [f"{sys.executable} bot.py", "python bot.py; touch pwned",
                                  b"python bot.py", []])
async def test_exec_seat_refuses_shell_strings_and_empty_argv(argv: Any) -> None:
    from loop.harbor import make_exec_seat
    from loop.mcp import MCPBridge

    async with MCPBridge() as bridge:
        with pytest.raises((TypeError, ValueError)):
            make_exec_seat(bridge, argv, trial_dir=Path("."))


async def test_exec_seat_refuses_free_text_contracts_unless_unsafe(tmp_path: Path) -> None:
    from loop.harbor import make_exec_seat
    from loop.mcp import MCPBridge

    argv = [sys.executable, str(FIXTURES / "mcp_bot.py")]
    async with MCPBridge() as bridge:
        with pytest.raises(ValueError):
            make_exec_seat(bridge, argv, trial_dir=tmp_path, free_text_contract=True)
        runner = make_exec_seat(bridge, argv, trial_dir=tmp_path, free_text_contract=True,
                                unsafe_host_seats=True)
        assert callable(runner)


async def _play_exec(tmp_path: Path, *bot_args: str) -> tuple[Any, Any, list]:
    from loop.core import random_seat, run_trial
    from loop.harbor import make_exec_seat
    from loop.mcp import MCPBridge

    contract, log = _sealed_bid().SealedBidEnv(), []
    async with MCPBridge() as bridge:
        runner = make_exec_seat(bridge, [sys.executable, str(FIXTURES / "mcp_bot.py"),
                                         *bot_args], trial_dir=_trial_dir(tmp_path))
        async with asyncio.timeout(120):
            outcome = await run_trial(contract, _trial("exec"),
                                      {"seat_0": runner, "seat_1": random_seat}, log.append,
                                      trial_timeout_sec=60.0, connect_timeout_sec=60.0)
    return outcome, contract, log


async def test_exec_seat_plays_a_real_subprocess_bot_over_http(tmp_path: Path) -> None:
    weird = tmp_path / "dir with spaces; touch PWNED"
    weird.mkdir()
    bot_log = weird / "bot $HOME log.jsonl"
    outcome, contract, log = await _play_exec(tmp_path, "--amount", "37", "--log", str(bot_log))
    assert outcome.status == "completed", outcome
    assert contract.bids["seat_0"] == 37
    assert not (tmp_path / "PWNED").exists() and not Path("PWNED").exists()
    seen = bot_log.read_bytes()  # argv went through untouched: no shell, no expansion
    deals = {e.seat: e.data["canary"] for e in log if e.kind == "private.valuation"}
    assert deals["seat_0"].encode() in seen
    assert deals["seat_1"].encode() not in seen
    assert TOKEN_RE.search(seen.decode()) is None  # the bridge never echoes its own key
    assert _leaks(tmp_path / "runs") == []


async def test_exec_seat_never_outlives_the_trial(tmp_path: Path) -> None:
    pidfile = tmp_path / "bot.pid"
    try:
        outcome, contract, _ = await _play_exec(tmp_path, "--amount", "5", "--hang",
                                                "--pidfile", str(pidfile))
        assert outcome.status == "completed", outcome
        assert contract.bids["seat_0"] == 5
        assert _wait_dead([int(pidfile.read_text())]) == []
    finally:
        if pidfile.exists():
            _kill_all([int(pidfile.read_text())])


async def _play_seat_spec(tmp_path: Path, spec: str) -> tuple[Any, Any]:
    from loop.core import random_seat, run_trial
    from loop.harbor import make_seat
    from loop.mcp import MCPBridge

    contract = _sealed_bid().SealedBidEnv()
    async with MCPBridge() as bridge:
        runner = make_seat(spec, bridge, trial_dir=_trial_dir(tmp_path))
        async with asyncio.timeout(120):
            outcome = await run_trial(contract, _trial("exec"),
                                      {"seat_0": runner, "seat_1": random_seat}, lambda e: None,
                                      trial_timeout_sec=60.0, connect_timeout_sec=60.0)
    return outcome, contract


async def test_exec_spec_splits_a_multi_arg_command(tmp_path: Path) -> None:
    cmd = shlex.join([sys.executable, str(FIXTURES / "mcp_bot.py"), "--amount", "41"])
    outcome, contract = await _play_seat_spec(tmp_path, f"exec:{cmd}")
    assert outcome.status == "completed", outcome
    assert contract.bids["seat_0"] == 41


async def test_exec_spec_keeps_an_unquoted_path_with_spaces_whole(tmp_path: Path) -> None:
    bots = tmp_path / "my bots"
    bots.mkdir()
    bot = _sh(bots / "bidder bot", sys.executable, str(FIXTURES / "mcp_bot.py"), "--amount", "9")
    outcome, contract = await _play_seat_spec(tmp_path, f"exec:{bot}")
    assert outcome.status == "completed", outcome
    assert contract.bids["seat_0"] == 9


@pytest.mark.parametrize("cmd,match", [("", "needs a command"), ("   ", "needs a command"),
                                       ('python3 "bot.py', "No closing quotation")])
async def test_exec_spec_rejects_empty_and_malformed_commands(tmp_path: Path, cmd: str,
                                                              match: str) -> None:
    from loop.harbor import make_seat
    from loop.mcp import MCPBridge

    async with MCPBridge() as bridge:
        with pytest.raises(ValueError, match=match):
            make_seat(f"exec:{cmd}", bridge, trial_dir=tmp_path)


async def test_exec_spec_handles_long_multi_arg_commands_without_enametoolong(
        tmp_path: Path) -> None:
    from loop.harbor import make_seat
    from loop.mcp import MCPBridge

    long_arg = "x" * 320  # >255 bytes without '/': Path.is_file() raised ENAMETOOLONG on Py 3.12
    cmd = f"{shlex.quote(sys.executable)} -c 'print({long_arg!r})'"
    async with MCPBridge() as bridge:
        runner = make_seat(f"exec:{cmd}", bridge, trial_dir=tmp_path)
    assert callable(runner)


# --------------------------------------------------------------------- doctor_harbor


async def test_doctor_l0_passes_against_working_harbor_and_docker(tmp_path: Path) -> None:
    harbor, _ = _fake_harbor(tmp_path)
    docker, _ = _fake_docker(tmp_path)
    async with asyncio.timeout(60):
        result = await _doctor(harbor_bin=str(harbor), docker_bin=str(docker), l1=False)
    checks = _checks(result)
    assert L0_CHECKS <= set(checks)
    assert result["ok"] is True and all(c["ok"] for c in checks.values())
    assert "0.21.0" in checks["harbor_version"]["detail"]
    assert not any(name.startswith("l1") for name in checks)


@pytest.mark.parametrize("fault", ["missing", "broken", "flag", "docker"])
async def test_doctor_l0_reports_structured_failures(tmp_path: Path, fault: str) -> None:
    harbor, _ = _fake_harbor(tmp_path, version_exit=1 if fault == "broken" else 0,
                             missing_flags=["--allow-environment-host"] if fault == "flag"
                             else [])
    docker, _ = _fake_docker(tmp_path, code=1 if fault == "docker" else 0)
    harbor_bin = str(tmp_path / "no" / "such" / "harbor") if fault == "missing" else str(harbor)
    async with asyncio.timeout(60):
        result = await _doctor(harbor_bin=harbor_bin, docker_bin=str(docker), l1=False)
    checks = _checks(result)
    failed = {"missing": "harbor_version", "broken": "harbor_version", "flag": "flags",
              "docker": "docker"}[fault]
    assert result["ok"] is False
    assert checks[failed]["ok"] is False and checks[failed]["detail"]
    assert checks["docker"]["ok"] is (fault != "docker")
    if fault == "flag":
        assert "--allow-environment-host" in checks["flags"]["detail"]


async def test_doctor_l1_oracle_trial_over_live_capability_url(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOOP_MCP_PUBLIC_URL", raising=False)
    harbor, hlog = _fake_harbor(tmp_path, mode="oracle")
    docker, _ = _fake_docker(tmp_path)
    async with asyncio.timeout(120):
        result = await _doctor(harbor_bin=str(harbor), docker_bin=str(docker), l1=True)
    checks = _checks(result)
    l1 = [c for name, c in checks.items() if name.startswith("l1")]
    assert result["ok"] is True, result
    assert L0_CHECKS <= set(checks) and l1 and all(c["ok"] for c in l1)
    assert _field(hlog, "statuses") == {"initialize": 200, "initialized": 202,
                                        "tools/list": 200}
    argv, url = _field(hlog, "argv"), _field(hlog, "url")
    assert _opt(argv, "--agent", "-a") == "oracle"
    token = url.rsplit("/mcp/", 1)[1]
    assert token not in json.dumps(result)  # the doctor's report leaks no capability
    assert not Path(_field(hlog, "task_dir")).exists()
    async with httpx.AsyncClient() as client:
        try:
            late = await client.post(url.replace("host.docker.internal", "127.0.0.1"),
                                     content=b"{}")
        except httpx.TransportError:
            late = None
    assert late is None or late.status_code == 404


async def test_harbor_exit_zero_with_result_exception_or_agent_rc_raises_infra(
        tmp_path: Path) -> None:
    """Harbor exits 0 when trial.run() records exception_info or oracle writes exit-code.txt."""
    import random

    from loop.core import InfraError
    from loop.harbor import make_harbor_seat
    from loop.mcp import MCPBridge

    class _Port:
        def action_specs(self, _seat_id: str) -> tuple:
            return ()

    for kind in ("exception_info", "exit_code"):
        script = tmp_path / f"harbor_{kind}.py"
        if kind == "exception_info":
            body = (
                "out.mkdir(parents=True, exist_ok=True)\n"
                "(out / 'result.json').write_text(json.dumps({'exception_info': "
                "{'exception_type': 'AgentSetupTimeoutError', "
                "'exception_message': f'boom at https://x.example/mcp/{tok}'}}))\n"
            )
        else:
            body = (
                "(out / 'agent').mkdir(parents=True, exist_ok=True)\n"
                "(out / 'agent' / 'exit-code.txt').write_text('7\\n')\n"
            )
        script.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "from pathlib import Path\n"
            "a = sys.argv[1:]\n"
            "name = a[a.index('--trial-name') + 1]\n"
            "tdir = Path(a[a.index('--trials-dir') + 1])\n"
            "tok = 'A' * 43\n"
            "out = tdir / name\n" + body
        )
        script.chmod(0o755)
        ddir = tmp_path / f"d_{kind}"
        ddir.mkdir()
        docker, _ = _fake_docker(ddir)
        async with MCPBridge(public_base_url="https://pub.example") as bridge:
            seat = make_harbor_seat(bridge, agent="oracle", env="daytona",
                                    trial_dir=tmp_path / f"tr_{kind}",
                                    harbor_bin=str(script), docker_bin=str(docker))
            with pytest.raises(InfraError) as exc_info:
                await seat("seat_0", _Port(), random.Random(0))
        assert "A" * 43 not in str(exc_info.value)
        if kind == "exception_info":
            assert "AgentSetupTimeoutError" in str(exc_info.value)
        else:
            assert "status 7" in str(exc_info.value)


# --- v0.2.5 hardening regressions -------------------------------------------------------


def test_safe_refuses_symlinks_and_escapes(tmp_path: Path) -> None:
    from loop.harbor import _safe

    out, outside = tmp_path / "out", tmp_path / "secret"
    (out / "agent").mkdir(parents=True)
    outside.mkdir()
    (outside / "trajectory.json").write_text("HOST-SECRET")
    (out / "agent" / "exit-code.txt").write_text("0")
    assert _safe(out, "agent", "exit-code.txt") == out / "agent" / "exit-code.txt"
    (out / "agent" / "trajectory.json").symlink_to(outside / "trajectory.json")
    assert _safe(out, "agent", "trajectory.json") is None  # file symlink
    (out / "result.json").symlink_to(outside / "trajectory.json")
    assert _safe(out, "result.json") is None
    shutil_rm = __import__("shutil").rmtree
    shutil_rm(out / "agent")
    (out / "agent").symlink_to(outside)  # directory symlink
    assert _safe(out, "agent", "trajectory.json") is None


def test_harbor_error_never_reads_or_leaks_through_symlinks(tmp_path: Path) -> None:
    from loop.harbor import _harbor_error

    secret = tmp_path / "host.json"
    secret.write_text(json.dumps({"exception_info": {"exception_type": "Leak",
                                                      "exception_message": "HOST-SECRET"}}))
    out = tmp_path / "out"
    out.mkdir()
    (out / "result.json").symlink_to(secret)
    assert _harbor_error(out, 0) == ""
    (out / "result.json").unlink()
    (out / "result.json").write_text(json.dumps({"exception_info": {
        "exception_type": "Boom", "exception_message": f"tok {TOKEN} and {TOKEN}"}}))
    err = _harbor_error(out, 0, TOKEN)
    assert "Boom" in err and TOKEN not in err and "<REDACTED>" in err


async def test_harbor_seat_does_not_copy_a_symlinked_trajectory(tmp_path: Path) -> None:
    import random

    from loop.mcp import MCPBridge

    secret = tmp_path / "host-secret.txt"
    secret.write_text("HOST-SECRET")
    script = tmp_path / "harbor_link.py"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\nfrom pathlib import Path\na = sys.argv[1:]\n"
        "out = Path(a[a.index('--trials-dir') + 1]) / a[a.index('--trial-name') + 1]\n"
        "(out / 'agent').mkdir(parents=True)\n"
        f"(out / 'agent' / 'trajectory.json').symlink_to({str(secret)!r})\n")
    script.chmod(0o755)
    docker, _ = _fake_docker(tmp_path)

    class _Port:
        def action_specs(self, _seat_id: str) -> tuple:
            return ()

    from loop.harbor import make_harbor_seat

    async with MCPBridge(public_base_url="https://pub.example") as bridge:
        seat = make_harbor_seat(bridge, agent="oracle", env="daytona", trial_dir=tmp_path / "tr",
                                harbor_bin=str(script), docker_bin=str(docker))
        await seat("seat_0", _Port(), random.Random(0))
    assert not list((tmp_path / "tr").rglob("trajectory.json"))
    assert "HOST-SECRET" not in "".join(p.read_text() for p in (tmp_path / "tr").rglob("*")
                                        if p.is_file())


@pytest.mark.parametrize("env", ["daytona", "modal", "e2b"])
def test_remote_env_with_the_docker_internal_host_demands_a_public_url(tmp_path: Path,
                                                                       env: str) -> None:
    from loop.core import InfraError

    with pytest.raises(InfraError, match="LOOP_MCP_PUBLIC_URL"):
        _cmd(tmp_path, env, f"http://host.docker.internal:9/mcp/{TOKEN}")
    assert "--allow-environment-host" in _cmd(tmp_path, env, f"https://pub.example/mcp/{TOKEN}")
    assert _cmd(tmp_path, "docker", f"http://host.docker.internal:9/mcp/{TOKEN}")


@pytest.mark.parametrize(("spec", "agent", "env", "model"), [
    ("harbor:acp:opencode@1.3.9@docker", "acp:opencode@1.3.9", "docker", None),
    ("harbor:claude-code@modal=opus", "claude-code", "modal", "opus"),
    ("harbor:oracle", "oracle", "docker", None),
])
def test_make_seat_parses_versioned_agents(spec: str, agent: str, env: str, model: str | None,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    from loop import harbor

    got: dict = {}
    monkeypatch.setattr(harbor, "make_harbor_seat", lambda _b, **kw: got.update(kw))
    harbor.make_seat(spec, None, trial_dir=Path("x"))  # type: ignore[arg-type]
    assert (got["agent"], got["env"], got["model"]) == (agent, env, model)


@pytest.mark.parametrize("spec", ["harbor:oracle@", "harbor:oracle=", "harbor:a@docker=",
                                  "harbor:@docker", "harbor:a@b@nope"])
def test_make_seat_rejects_empty_or_unknown_suffixes(spec: str) -> None:
    from loop.harbor import make_seat

    with pytest.raises(ValueError):
        make_seat(spec, None, trial_dir=Path("x"))  # type: ignore[arg-type]


async def test_supervise_teardown_is_bounded_when_an_escaped_grandchild_holds_stdio(
        tmp_path: Path) -> None:
    from loop.harbor import _supervise

    pidfile = tmp_path / "pid"
    prog = ("import signal,subprocess,time\n"
            "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
            "p = subprocess.Popen(['sleep','30'], start_new_session=True)\n"
            f"open({str(pidfile)!r},'w').write(str(p.pid))\n"
            "print('hi', flush=True)\n"
            "time.sleep(60)\n")
    start = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(1.5):
                await _supervise([sys.executable, "-c", prog], lambda _t: None, 0.3)
    finally:
        if pidfile.exists():
            _kill_all([int(pidfile.read_text())])
    assert time.monotonic() - start < 8  # SIGKILL pgid, 1s pump grace, 1s bounded wait
