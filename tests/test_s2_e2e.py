"""S2 red end-to-end tests: CLI wiring for `loop doctor harbor`, `@exec` seats and
`--unsafe-host-seats`.

- `loop doctor harbor [--no-l1] [--json]` finds `harbor` and `docker` on `PATH`; `--json`
  prints `doctor_harbor()`'s `{"ok", "checks": [{"name", "ok", "detail"}]}` and the exit
  code is 0 only when every check passed.
- `loop run <contract> -s 1@exec:<executable path> ...` binds a seat to a local process
  whose argv is exactly `[<path>]` (never shell-split, so paths may contain spaces); it
  reaches the trial's live `MCPBridge` through `LOOP_MCP_URL` / `LOOP_SEAT_ID`. Nothing the
  run leaves under `./runs/` may contain a raw capability URL.
- `loop run` keeps <= 12 options (spec §3.5) and gains `--unsafe-host-seats`.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
EXAMPLE = ROOT / "examples" / "sealed_bid.py"
LOOP = Path(sys.executable).parent / "loop"
TOKEN_RE = re.compile(r"/mcp/[A-Za-z0-9_-]{32,}")


def _sh(path: Path, *argv: str) -> Path:
    path.write_text("#!/bin/sh\nexec " + " ".join(shlex.quote(a) for a in argv) + ' "$@"\n')
    path.chmod(0o755)
    return path


def _tool_bin(tmp_path: Path, *, harbor: bool = True) -> Path:
    """A PATH directory with a fake `harbor` (unless `harbor=False`) and a working `docker`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    conf = tmp_path / "harbor.cfg.json"
    conf.write_text(json.dumps({"mode": "oracle", "log": str(tmp_path / "harbor.log")}))
    if harbor:
        _sh(bin_dir / "harbor", sys.executable, str(FIXTURES / "fake_harbor.py"), str(conf))
    _sh(bin_dir / "docker", sys.executable, "-c", "import sys; sys.exit(0)")
    return bin_dir


def _doctor(monkeypatch: pytest.MonkeyPatch, bin_dir: Path) -> tuple[int, dict]:
    from typer.testing import CliRunner

    from loop.cli import app

    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin")
    result = CliRunner().invoke(app, ["doctor", "harbor", "--no-l1", "--json"])
    return result.exit_code, json.loads(result.stdout)


def test_doctor_harbor_json_l0_green(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, report = _doctor(monkeypatch, _tool_bin(tmp_path))
    names = {c["name"] for c in report["checks"]}
    assert {"harbor_version", "flags", "docker"} <= names
    assert not any(n.startswith("l1") for n in names)  # --no-l1 means no live trial
    assert report["ok"] is True and code == 0


def test_doctor_harbor_json_reports_missing_harbor(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    code, report = _doctor(monkeypatch, _tool_bin(tmp_path, harbor=False))
    checks = {c["name"]: c for c in report["checks"]}
    assert report["ok"] is False and code != 0
    assert checks["harbor_version"]["ok"] is False and checks["docker"]["ok"] is True


def test_run_help_stays_within_twelve_options_and_offers_unsafe_host_seats() -> None:
    import typer

    from loop.cli import app

    run = typer.main.get_command(app).commands["run"]  # typer may vendor its own click
    options = [p for p in run.params if p.param_type_name == "option" and p.name != "help"
               and not getattr(p, "hidden", False)]  # the cloud-worker flags are hidden
    assert len(options) <= 12, [p.name for p in options]
    assert "unsafe_host_seats" in {p.name for p in options}
    assert any("exec:" in (p.help or "") for p in options)


def _loop(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "LOOP_MCP_PUBLIC_URL"}
    return subprocess.run([str(LOOP), *args], cwd=cwd, capture_output=True, text=True,
                          timeout=180, env=env)


def test_run_exec_seat_bot_against_policy_random(tmp_path: Path) -> None:
    bots = tmp_path / "my bots"  # a space: argv[0] must never be split
    bots.mkdir()
    bot_log = tmp_path / "bot.log"
    bot = _sh(bots / "bidder bot", sys.executable, str(FIXTURES / "mcp_bot.py"),
              "--amount", "37", "--log", str(bot_log))
    proc = _loop(tmp_path, "run", str(EXAMPLE), "-s", f"1@exec:{bot}", "-s", "1@policy:random",
                 "--seed", "42")
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    (job,) = [p for p in (tmp_path / "runs").iterdir() if p.is_dir()]
    (trial,) = [p.parent for p in job.glob("*/events.jsonl")]
    sealed = json.loads((trial / "result.json").read_text())
    assert sealed["status"] == "completed" and sealed["fault"] is None
    events = [json.loads(line) for line in (trial / "events.jsonl").read_text().splitlines()]
    (bid,) = [e for e in events if e["kind"] == "action" and e["seat"] == "seat_0"]
    assert bid["data"]["payload"] == {"amount": 37}
    deals = {e["seat"]: e["data"]["canary"] for e in events if e["kind"] == "private.valuation"}
    seen = bot_log.read_text()
    assert deals["seat_0"] in seen and deals["seat_1"] not in seen
    assert (job / "job.log").exists()
    leaked = [str(p) for p in (tmp_path / "runs").rglob("*")
              if p.is_file() and TOKEN_RE.search(p.read_text(errors="replace"))]
    assert leaked == []
    assert TOKEN_RE.search(proc.stdout + proc.stderr) is None
    missing = _loop(tmp_path, "run", str(EXAMPLE), "-s", f"1@exec:{bots / 'no such bot'}",
                    "-s", "1@policy:random", "--quiet")  # a bad binding fails up front
    assert missing.returncode != 0
    assert "Traceback" not in missing.stderr and "no such bot" in missing.stderr
    assert [p for p in (tmp_path / "runs").iterdir() if p.is_dir()] == [job]
