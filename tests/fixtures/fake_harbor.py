"""A fake `harbor` executable for S2 tests: real process, real signals, real HTTP MCP.

    python fake_harbor.py <config.json> <harbor argv...>

Config keys: `log` (JSONL of what happened), `mode` (`graceful` | `stubborn` | `oracle`),
`amount`, `version_exit` (exit code of `--version`), `missing_flags`.

- `--version` / `trial start --help` answer like Harbor 0.21 (minus `missing_flags`).
- `trial start ...` logs argv, pid and session id, reads the MCP URL from `<--path>/task.toml`,
  maps `host.docker.internal` to `127.0.0.1` (what Docker's host-gateway does), leaks the URL
  to stdout and stderr, and logs every SIGINT/SIGTERM it receives. SIGTERM is always ignored.
  `graceful`: bids, writes `<trials-dir>/<trial-name>/agent/trajectory.json` (holding the raw
  URL), then idles until SIGINT and exits 0. `stubborn`: spawns a grandchild sharing its
  session and process group, bids, ignores SIGINT forever. `oracle`: MCP handshake +
  `tools/list`, then exits 0.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcp_bot  # noqa: E402

FLAGS = ("--path", "--env", "--agent", "--model", "--trial-name", "--trials-dir", "--config",
         "--extra-docker-compose", "--allow-environment-host", "--allow-agent-host")


def record(cfg: dict, **fields: object) -> None:
    with open(cfg["log"], "a", encoding="utf-8") as f:
        f.write(json.dumps(fields) + "\n")


def opt(argv: list[str], *names: str) -> str | None:
    for i, arg in enumerate(argv[:-1]):
        if arg in names:
            return argv[i + 1]
    return None


def on_signal(cfg: dict, exit_on_int: bool):
    def handler(signum: int, frame: object) -> None:
        name = signal.Signals(signum).name.removeprefix("SIG")
        record(cfg, signal=name)
        if name == "INT" and exit_on_int:
            sys.exit(0)
    return handler


def trial_start(cfg: dict, argv: list[str]) -> None:
    mode = cfg["mode"]
    signal.signal(signal.SIGTERM, on_signal(cfg, False))
    signal.signal(signal.SIGINT, on_signal(cfg, mode == "graceful"))
    record(cfg, argv=argv, pid=os.getpid(), sid=os.getsid(0), pgid=os.getpgid(0))
    task = Path(opt(argv, "--path", "-p"))
    config = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
    url = config["environment"]["mcp_servers"][0]["url"]
    record(cfg, url=url, task_dir=str(task))
    print(f"harbor: agent will use {url}", flush=True)
    print(f"harbor: debug {url}", file=sys.stderr, flush=True)
    local = url.replace("host.docker.internal", "127.0.0.1")
    if mode == "stubborn":
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        record(cfg, grandchild=child.pid)
    if mode == "oracle":
        record(cfg, statuses=mcp_bot.handshake(local))
        return
    ack = mcp_bot.play(local, int(cfg.get("amount", 37)), drain=False)
    record(cfg, ack=ack)
    agent_dir = Path(opt(argv, "--trials-dir")) / opt(argv, "--trial-name") / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "trajectory.json").write_text(json.dumps(
        {"schema_version": "ATIF-v1.2", "mcp_servers": [{"url": url}],
         "steps": [{"tool": "bid", "ack": ack, "note": "/mcp/health"}]}), encoding="utf-8")
    while True:
        time.sleep(0.05)


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    argv = sys.argv[2:]
    if argv[:1] == ["--version"]:
        if cfg.get("version_exit", 0):
            print("Traceback (most recent call last): ImportError: broken", file=sys.stderr)
            sys.exit(cfg["version_exit"])
        print("0.21.0")
        return
    if argv[:2] == ["trial", "start"] and ("--help" in argv or "-h" in argv):
        missing = set(cfg.get("missing_flags", ()))
        print("\n".join(f"  {f}  <value>" for f in FLAGS if f not in missing))
        return
    if argv[:2] != ["trial", "start"]:
        print(f"fake harbor: unsupported {argv}", file=sys.stderr)
        sys.exit(2)
    trial_start(cfg, argv)


if __name__ == "__main__":
    main()
