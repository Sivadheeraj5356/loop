"""v0.2.6 DX: `--set`, `TickKit.phase_actions`, resumed-RNG salt, pipe-safe output, `py=` docs."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from loop.cli import _load_env_class
from loop.core import Event, Trial, make_rng, random_seat, run_trial

ROOT = Path(__file__).resolve().parents[1]
PHASED = ROOT / "tests" / "fixtures" / "phased"
LOOP = Path(sys.executable).parent / "loop"
RANDOM = ("-s", "2@policy:random")


def _loop(cwd: Path, *args: str, **kw: Any) -> subprocess.CompletedProcess:
    return subprocess.run([str(LOOP), *args], cwd=cwd, capture_output=True, text=True,
                          timeout=180, stdin=subprocess.DEVNULL, **kw)


def _plan(tmp_path: Path, *args: str) -> dict[str, Any]:
    proc = _loop(tmp_path, "run", str(PHASED), *RANDOM, "--plan-only", *args)
    assert proc.returncode == 0, proc.stderr
    assert not (tmp_path / "runs").exists()
    return json.loads(proc.stdout)


def _trial(params: dict[str, Any] | None = None, seed: int = 3, branch: str = "main") -> Trial:
    return Trial("t0", "phased", params or {"ticks": 6}, seed, branch,
                 (("a", "policy:random"), ("b", "policy:random")))


# ------------------------------------------------------------------ 1. --set


def test_set_overrides_params_and_keeps_declared_types(tmp_path: Path) -> None:
    plan = _plan(tmp_path, "--set", "ticks=4", "--set", "rate=2", "--set", "label=123",
                 "--set", "flag=false", "--set", "ticks=5")  # last wins
    assert plan["trials"][0]["params"] == {"ticks": 5, "rate": 2.0, "label": "123", "flag": False}
    assert isinstance(plan["trials"][0]["params"]["rate"], float)


@pytest.mark.parametrize("bad", ["nope=1", "ticks=abc", "flag=1", "ticks=1.5", "ticks", "=1",
                                 "rate=NaN"])
def test_set_rejects_unknown_keys_and_mistyped_values(tmp_path: Path, bad: str) -> None:
    proc = _loop(tmp_path, "run", str(PHASED), *RANDOM, "--set", bad)
    assert proc.returncode == 2 and "Traceback" not in proc.stderr, proc.stderr
    assert not (tmp_path / "runs").exists()
    if bad.startswith("nope"):
        assert "known:" in proc.stderr and "ticks" in proc.stderr


def test_set_without_declared_params_says_to_declare_them(tmp_path: Path) -> None:
    sealed = ROOT / "examples" / "sealed_bid.py"
    proc = _loop(tmp_path, "run", str(sealed), *RANDOM, "--set", "x=1")
    assert proc.returncode == 2 and "declare it in [params] first" in proc.stderr


def test_limit_is_a_hidden_alias_and_limit_keys_route_to_limits(tmp_path: Path) -> None:
    for flag in ("--limit", "--set"):
        plan = _plan(tmp_path, flag, "max_turns=3")
        assert plan["limits"] == {"max_turns": 3}
        assert plan["trials"][0]["params"]["ticks"] == 6
    assert "--limit" not in _loop(tmp_path, "run", "--help", env={**os.environ, "COLUMNS": "200"}
                                  ).stdout


def test_set_conflicts_with_from_but_limits_do_not(tmp_path: Path) -> None:
    ok = _loop(tmp_path, "run", str(PHASED), *RANDOM, "--stop-at", "tick=2", "--quiet")
    assert ok.returncode == 0, ok.stderr
    state = next((tmp_path / "runs").glob("*/trial-000/state.json"))
    bad = _loop(tmp_path, "run", str(PHASED), *RANDOM, "--from", str(state), "--set", "ticks=9")
    assert bad.returncode == 2 and "--from" in bad.stderr and "Traceback" not in bad.stderr
    good = _loop(tmp_path, "run", str(PHASED), *RANDOM, "--from", str(state), "--set",
                 "max_turns=3", "--quiet")
    assert good.returncode == 0, good.stderr


def test_set_reaches_every_swapped_trial(tmp_path: Path) -> None:
    plan = _plan(tmp_path, "-n", "3", "--swap", "a,b", "--set", "ticks=4")
    assert len(plan["trials"]) == 6
    assert {t["params"]["ticks"] for t in plan["trials"]} == {4}


def test_set_in_a_suite_errors_cleanly_for_a_contract_lacking_the_key(tmp_path: Path) -> None:
    (tmp_path / "suite.toml").write_text(
        f'contracts = ["{PHASED}", "{ROOT / "examples" / "sealed_bid.py"}"]\n')
    proc = _loop(tmp_path, "run", str(tmp_path / "suite.toml"), *RANDOM, "--set", "ticks=4",
                 "--quiet")
    assert proc.returncode == 2 and "Traceback" not in proc.stderr


def test_params_shadowing_a_run_limit_cannot_be_overridden(tmp_path: Path) -> None:
    contract = tmp_path / "c"
    contract.mkdir()
    (contract / "contract.py").write_text((PHASED / "contract.py").read_text())
    (contract / "contract.toml").write_text("[params]\nticks = 6\nmax_turns = 2\n")
    proc = _loop(tmp_path, "run", str(contract), *RANDOM, "--set", "ticks=4")
    assert proc.returncode == 2 and "shadow" in proc.stderr


# ------------------------------------------------------------------ 2. phase_actions


def _env() -> Any:
    return _load_env_class(PHASED)()


def test_action_specs_follow_the_phase_and_catalog_lists_the_hook() -> None:
    from loop.kit import kit_catalog
    env = _env()
    assert [s.name for s in env.action_specs("a")] == ["give", "take"]  # before start()
    env.state = env.State()
    assert [s.name for s in env.action_specs("a")] == ["give"]
    env.state.tick = 1
    assert [s.name for s in env.action_specs("a")] == ["take"]
    assert env.action_specs("b") == ()
    (entry,) = [e for e in kit_catalog() if e["name"] == "TurnContract"]
    assert "phase_actions" in entry["actions"]


@pytest.mark.asyncio
async def test_off_phase_act_is_rejected_as_unknown_action() -> None:
    env = _env()
    env.state, env._due, env._acted = env.State(), ("a",), {}
    ack = await env.act("a", "x", "take", {"amount": 1})
    assert (ack.status, ack.code) == ("rejected", "unknown_action")


@pytest.mark.asyncio
async def test_random_seats_never_play_off_phase_and_a_toolless_seat_never_deadlocks() -> None:
    events: list[Event] = []
    runners = {"a": random_seat, "b": random_seat}
    outcome = await asyncio.wait_for(run_trial(_env(), _trial({"ticks": 20}), runners,
                                               events.append), 30)
    assert outcome.status == "completed", outcome
    rejected = [e.data["code"] for e in events if e.kind == "action.rejected"]
    assert rejected == []
    ticks = [e.data for e in events if e.kind == "tick"]
    assert [t["awaiting"] for t in ticks[:3]] == [["a", "b"], ["a"], ["a", "b"]]


# ------------------------------------------------------------------ 3. resumed RNG


async def _first_draws(initial: dict[str, Any] | None) -> dict[str, float]:
    draws: dict[str, float] = {}

    async def seat(seat_id: str, port: Any, rng: Any) -> None:
        draws[seat_id] = rng.random()
        await random_seat(seat_id, port, rng)

    await run_trial(_env(), _trial(), {"a": seat, "b": seat}, initial_state=initial)
    return draws


async def _paused_state() -> dict[str, Any]:
    saved: list[dict[str, Any]] = []
    await run_trial(_env(), _trial(), dict.fromkeys("ab", random_seat),
                    stop_at=("tick", 2), on_pause=saved.append)
    return saved[0]


@pytest.mark.asyncio
async def test_resumed_seat_streams_differ_from_fresh_but_are_deterministic() -> None:
    fresh = await _first_draws(None)
    assert fresh == {s: make_rng(3, "main", "seat", s).random() for s in "ab"}  # golden
    state = await _paused_state()
    first, again = await _first_draws(state), await _first_draws(json.loads(json.dumps(state)))
    assert first == again and first != fresh


# ------------------------------------------------------------------ 4. BrokenPipe


def test_piping_run_into_a_closed_reader_still_seals_every_trial(tmp_path: Path) -> None:
    flags = (*RANDOM, "-n", "2", "--set", "ticks=1500")
    cmd = [sys.executable, "-c", "from loop.cli import main; main()", "run", str(PHASED), *flags]
    proc = subprocess.Popen(cmd, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            stdin=subprocess.DEVNULL, text=True)
    assert proc.stdout is not None and proc.stdout.readline().startswith("[trial-000]")
    proc.stdout.close()  # `| head -n 1`
    stderr = proc.stderr.read() if proc.stderr else ""
    assert proc.wait(timeout=180) == 0, stderr
    assert "Traceback" not in stderr
    results = [json.loads(p.read_text()) for p in (tmp_path / "runs").glob("*/trial-*/result.json")]
    assert len(results) == 2 and {r["status"] for r in results} == {"completed"}, results


# ------------------------------------------------------------------ 5. py= docs


def test_loop_kit_py_seat_snippet_runs_as_documented(tmp_path: Path) -> None:
    text = _loop(tmp_path, "kit").stdout
    head = text[text.index("py=<mod>:<fn>"):]
    assert "action_token" in head and "random_seat" in head and "observe" in head
    code = textwrap.dedent("\n".join(ln for ln in head.splitlines() if ln.startswith("    ")))
    (tmp_path / "myseats.py").write_text(code.replace("def random_seat", "def play"))
    proc = _loop(tmp_path, "run", str(PHASED), "-s", "2@py=myseats:play", "--set", "ticks=4")
    assert proc.returncode == 0, proc.stderr
    assert re.search(r"trial-000: completed", proc.stdout), proc.stdout


def test_py_seat_with_a_missing_function_is_a_clean_error(tmp_path: Path) -> None:
    (tmp_path / "myseats.py").write_text("")
    proc = _loop(tmp_path, "run", str(PHASED), "-s", "2@py=myseats:nope")
    assert proc.returncode == 2 and "unknown seat agent" in proc.stderr


# ------------------------------------------------------------------ 6. terminal & HTML viewer UX


@pytest.mark.asyncio
async def test_counterfactual_edit_at_same_tick_keeps_paired_random_draws() -> None:
    figgie_cls = _load_env_class(Path(__file__).resolve().parents[1] / "examples" / "figgie.py")
    seats = tuple((f"seat_{i}", "policy:random") for i in range(4))
    trial = Trial("t0", "figgie", {"ticks": 6}, 7, "main", seats)
    saved: list[dict[str, Any]] = []
    await run_trial(figgie_cls(), trial, {s: random_seat for s, _ in seats},
                    stop_at=("tick", 2), on_pause=saved.append)
    state = saved[0]
    edited = json.loads(json.dumps(state))
    edited["state"]["trades"] = 99

    async def draws(initial: dict[str, Any]) -> dict[str, float]:
        got: dict[str, float] = {}
        async def probe(seat_id: str, port: Any, rng: Any) -> None:
            got[seat_id] = rng.random()
            await random_seat(seat_id, port, rng)
        await run_trial(figgie_cls(), trial, {s: probe for s, _ in seats}, initial_state=initial)
        return got

    assert await draws(state) == await draws(edited)


def test_run_inspect_summary_raw_and_html_replay_studio(tmp_path: Path) -> None:
    figgie = Path(__file__).resolve().parents[1] / "examples" / "figgie.py"
    run = _loop(tmp_path, "run", str(figgie), "-s", "4@policy:random", "--seed", "42")
    assert run.returncode == 0, run.stderr
    assert "── tick 0" in run.stdout and "metrics:" in run.stdout
    assert "View: loop view " in run.stdout and "--open" in run.stdout

    # Attach synthetic model calls sidecar for seat_0 only, verify inspect & HTML seat lens
    trial_dir = next((tmp_path / "runs").glob("*/trial-000"))
    (trial_dir / "seats" / "seat_0" / "calls.jsonl").write_text(json.dumps({
        "model": "test-model", "prompt_tokens": 1000, "completion_tokens": 50,
        "cached_tokens": 800, "reasoning": "Secret chain of thought for seat_0",
    }) + "\n", encoding="utf-8")
    (trial_dir / "seats" / "seat_1" / "calls.jsonl").write_text(json.dumps({
        "model": "test-model", "reasoning": "SEAT-1-ONLY-THOUGHT",
    }) + "\n", encoding="utf-8")

    # Human inspect shows metrics + tick dividers + call digest on seat:seat_0 lens
    ins = _loop(tmp_path, "inspect", "latest", "--lens", "seat:seat_0")
    assert ins.returncode == 0, ins.stderr
    assert "metrics:" in ins.stdout and "── tick 0" in ins.stdout
    assert "80% cached" in ins.stdout and "Secret chain of thought" in ins.stdout
    assert "SEAT-1-ONLY-THOUGHT" not in ins.stdout

    # AI --summary --json returns compact digest with event_counts + calls summary
    summ = json.loads(_loop(tmp_path, "inspect", "latest", "--lens", "seat:seat_0",
                            "--summary", "--json").stdout)
    (t0,) = summ["trials"]
    assert "events" not in t0 and t0["ticks"] == 50  # default Figgie: 2 rounds x 25 ticks
    assert t0["calls"]["seat_0"]["cached_tokens"] == 800 and "seat_1" not in t0["calls"]

    # --raw keeps exact raw JSON event lines
    raw = _loop(tmp_path, "inspect", "latest", "--raw")
    assert raw.returncode == 0 and '{"awaiting":' in raw.stdout

    # HTML Replay Studio: public hides sidecars, seat:seat_0 embeds ONLY seat_0 sidecars, zero http
    pub_html = _loop(tmp_path, "view", "latest").stdout
    assert "http" not in pub_html.lower() and "Secret chain of thought" not in pub_html
    assert "tick-range" in pub_html and "copy-btn" in pub_html
    seat_html = _loop(tmp_path, "view", "latest", "--lens", "seat:seat_0").stdout
    assert "Secret chain of thought" in seat_html and "SEAT-1-ONLY-THOUGHT" not in seat_html


def test_view_open_writes_outside_runs_and_opens_browser(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import webbrowser

    from loop import export as ex

    run = _loop(tmp_path, "run", str(PHASED), *RANDOM, "--set", "ticks=2", "--quiet")
    assert run.returncode == 0, run.stderr
    job_dir = next((tmp_path / "runs").iterdir())
    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)
    out = tmp_path / "out.html"
    dest = ex.open_html_view(job_dir, "public", out, tmp_path / "runs", job_dir)
    assert dest == out and out.read_text(encoding="utf-8").startswith("<!doctype html>")
    assert opened == [out.resolve().as_uri()]


# ------------------------------------------------------------------ v0.2.6 DX batch 2
# 1. audit fixes  2. claude-code seat + doctor  3. stdout.log  4. exit grace  5. aggregate
# 6. ?thinking=&effort= and the seed on the status line

ESC = "\x1b]0;pwned\x07\x1b[2J\x85 "
FORGED = "ana\n[trial-000] tick 99 ── forged"


def _seal(job: Path, name: str, metrics: dict[str, Any] | None = None, status: str = "completed",
          events: list[Event] | None = None) -> Path:
    from loop.core import Outcome
    from loop.store import EventWriter, write_result

    trial = job / name
    trial.mkdir(parents=True)
    with EventWriter(trial / "events.jsonl") as writer:
        for event in events or [Event(0, "tick", {"tick": 0})]:
            writer.append(event)
    write_result(trial, Outcome(status, metrics=metrics or {}))  # type: ignore[arg-type]
    return trial


# ---- 1. audit fixes


def test_terminal_escapes_and_newlines_cannot_forge_or_drive_the_terminal() -> None:
    from loop.export import format_calls_lines, format_event_line, format_metrics_lines

    line = format_event_line(f"say{ESC}", {f"k{ESC}": f"{ESC}\n[t] forged\r", "n": [FORGED]},
                             seat=FORGED, seq=3, prefix=f"p{ESC}", color=False)
    calls = format_calls_lines({FORGED: [{"model": f"m{ESC}", "text": f"hi\n{ESC}"}]})
    rows = format_metrics_lines({f"m{ESC}": f"v\n{ESC}"}, color=False)
    for text in (line, *calls, *rows):
        assert not re.search(r"[\x00-\x09\x0b-\x1f\x7f-\x9f  ]", text), repr(text)
    assert "\n" not in line and "\\x1b" in line and "\\n" in line
    assert len(calls) == 2 and all(c.startswith("  ") for c in calls)


def test_inspect_text_is_escape_free_for_a_hostile_seat(tmp_path: Path) -> None:
    from loop.export import render_inspect_text
    from loop.store import trial_view

    hostile = Event(0, f"kind{ESC}", {"seat": "evil", "text": f"x\n{ESC}"}, seat=f"evil{ESC}")
    trial = _seal(tmp_path / "job", "trial-000", {f"m{ESC}": 1}, events=[hostile])
    view = trial_view(trial, "public")
    for kw in ({}, {"raw": True}, {"summary": True}):
        text = "\n".join(render_inspect_text([view], "public", color=False, **kw))
        assert not re.search(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]", text), repr(text)


def test_duplicate_seat_field_is_skipped_only_when_it_repeats_the_seat() -> None:
    from loop.export import format_event_line

    same = format_event_line("bid", {"seat": "ana", "amount": 3}, seat="ana", color=False)
    other = format_event_line("bid", {"seat": "bob", "amount": 3}, seat="ana", color=False)
    assert "seat=" not in same and "amount=3" in same
    assert "seat=bob" in other


def test_job_dir_named_like_a_placeholder_cannot_inject_data_into_the_page(tmp_path: Path) -> None:
    from loop.export import render_html

    job = tmp_path / "__LOOP_DATA__"
    _seal(job, "trial-000", {"score": 7})
    page = render_html(job)
    title = re.search(r"<title>(.*?)</title>", page).group(1)
    assert title == "loop view: __LOOP_DATA__" and "trials" not in title
    assert "<h1>" not in title and page.count('"trial_id": "trial-000"') + page.count(
        '"trial_id":"trial-000"') == 1


def test_viewer_has_no_http_and_no_spread_min_max() -> None:
    from loop.store import bundled_text

    page = bundled_text("viewer.html", "src/loop/viewer.html")
    assert "http" not in page
    assert not re.search(r"Math\.(min|max)\(\s*\.\.\.(arr|series)", page)
    assert "renderStdout" in page and "stream-json" in page


# ---- 2. claude-code seat

FAKE_CLAUDE = """#!{python}
import json, os, stat, sys
sys.path.insert(0, {fixtures!r})
import mcp_bot
argv = sys.argv[1:]
cfg = argv[argv.index("--mcp-config") + 1]
rec = {{"argv": argv, "cwd": os.getcwd(), "ls": sorted(os.listdir(".")),
        "mode": stat.S_IMODE(os.stat(cfg).st_mode), "config": json.load(open(cfg)),
        "env": {{k: v for k, v in os.environ.items()
                 if k == "CLAUDECODE" or k.startswith(("CLAUDE_CODE_", "ANTHROPIC_"))}}}}
open({log!r}, "w").write(json.dumps(rec))
url = rec["config"]["mcpServers"]["loop"]["url"]
print(json.dumps({{"type": "assistant", "message": {{"content": [
    {{"type": "thinking", "thinking": "hmm " + url}}, {{"type": "text", "text": "bidding"}}]}}}}),
      flush=True)
mcp_bot.play(url, 5)
print(json.dumps({{"type": "result", "subtype": "success", "num_turns": 2,
                  "total_cost_usd": 0.0123, "usage": {{"input_tokens": 9, "output_tokens": 4}}}}),
      flush=True)
"""


def _fake_claude(tmp_path: Path) -> tuple[Path, Path]:
    log = tmp_path / "claude-record.json"
    exe = tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    exe.write_text(FAKE_CLAUDE.format(python=sys.executable, log=str(log),
                                      fixtures=str(ROOT / "tests" / "fixtures")))
    exe.chmod(0o755)
    return exe, log


async def test_claude_seat_argv_env_config_and_cwd(tmp_path: Path, monkeypatch: Any) -> None:
    from loop.core import random_seat, run_trial
    from loop.harbor import make_claude_seat
    from loop.mcp import INSTRUCTIONS, MCPBridge

    for key in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SSE_PORT",
                "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(key, "leak-me")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "kept")  # only the key is stripped
    exe, log = _fake_claude(tmp_path)
    env_cls = _load_env_class(ROOT / "examples" / "sealed_bid.py")
    trial_dir = tmp_path / "runs" / "job" / "trial-000"
    trial = Trial("trial-000", "sealed_bid", {}, 1, "main",
                  (("seat_0", "claude-code"), ("seat_1", "policy:random")))
    async with MCPBridge() as bridge:
        runner = make_claude_seat(bridge, model="haiku", trial_dir=trial_dir,
                                  claude_bin=str(exe))
        outcome = await asyncio.wait_for(run_trial(
            env_cls(), trial, {"seat_0": runner, "seat_1": random_seat}, lambda e: None,
            trial_timeout_sec=60.0, connect_timeout_sec=60.0), 120)
    assert outcome.status == "completed", outcome
    rec = json.loads(log.read_text())
    argv = rec["argv"]
    assert argv[0] == "-p" and "`seat_0`" in argv[1] and "await_turn" in argv[1]

    def opt(name: str) -> str:
        return argv[argv.index(name) + 1]
    assert opt("--setting-sources") == "" and opt("--tools") == ""
    assert opt("--allowedTools") == "mcp__loop" and "--strict-mcp-config" in argv
    assert opt("--system-prompt") == INSTRUCTIONS
    assert json.loads(opt("--settings")) == {"showThinkingSummaries": True}
    assert opt("--output-format") == "stream-json" and "--verbose" in argv
    assert opt("--model") == "haiku"
    # the capability URL is only in the 0600 config file, never on argv
    url = rec["config"]["mcpServers"]["loop"]["url"]
    token = url.rsplit("/", 1)[1]
    assert rec["config"] == {"mcpServers": {"loop": {"type": "http", "url": url}}}
    assert token not in " ".join(argv) and "http" not in " ".join(argv)
    assert rec["mode"] == 0o600
    assert rec["ls"] == [] and rec["cwd"] != os.getcwd()  # empty temp cwd
    assert rec["env"].get("ANTHROPIC_BASE_URL") == "kept"  # only the key is stripped
    assert not {"CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SSE_PORT",
                "ANTHROPIC_API_KEY"} & rec["env"].keys()
    assert not Path(rec["cwd"]).exists()  # temp dir removed
    # stdout.log: scrubbed lines in the seat dir, nothing in job.log
    text = (trial_dir / "seats" / "seat_0" / "stdout.log").read_text()
    assert token not in text and "<REDACTED>" in text and '"type": "result"' in text
    assert not (trial_dir.parent / "job.log").exists()


def test_claude_env_strips_only_subscription_breakers() -> None:
    from loop.harbor import claude_env

    base = {"CLAUDECODE": "1", "CLAUDE_CODE_X": "1", "ANTHROPIC_API_KEY": "k", "PATH": "/bin",
            "CLAUDE_OTHER": "ok", "ANTHROPIC_MODEL": "m"}
    assert claude_env(base) == {"PATH": "/bin", "CLAUDE_OTHER": "ok", "ANTHROPIC_MODEL": "m"}


@pytest.mark.parametrize(("spec", "model"), [
    ("claude-code", "haiku"), ("claude-code:", "haiku"), ("claude-code:opus", "opus"),
    ("claude-code:claude-sonnet-4-5", "claude-sonnet-4-5")])
def test_make_seat_wires_claude_code_with_a_haiku_default(
        tmp_path: Path, monkeypatch: Any, spec: str, model: str) -> None:
    from loop import harbor

    seen: dict[str, Any] = {}
    monkeypatch.setattr(harbor, "make_claude_seat", lambda bridge, **kw: seen.update(kw))
    harbor.make_seat(spec, object(), trial_dir=tmp_path)  # type: ignore[arg-type]
    assert seen["model"] == model and seen["trial_dir"] == tmp_path


@pytest.mark.parametrize("spec", ["claude-codex", "claude-code:--x", "claude-code: sp ace"])
def test_bad_claude_code_specs_are_refused(tmp_path: Path, spec: str) -> None:
    from loop.harbor import make_seat

    with pytest.raises(ValueError):
        make_seat(spec, object(), trial_dir=tmp_path)  # type: ignore[arg-type]


def test_cli_routes_claude_code_through_the_mcp_bridge_without_unsafe_flag(
        tmp_path: Path, monkeypatch: Any) -> None:
    from loop import cli, harbor

    exe, _ = _fake_claude(tmp_path)
    monkeypatch.setenv("PATH", f"{exe.parent}{os.pathsep}{os.environ['PATH']}")
    assert "claude-code" in cli.MCP_SEATS
    opts = cli.RunOpts({})  # unsafe_host_seats stays False
    runner = cli._runner("claude-code:haiku", tmp_path, opts, _load_env_class(PHASED), object())
    assert callable(runner)
    assert harbor.make_seat  # same entry point as exec:/harbor:


def test_doctor_claude_reports_binary_flags_and_login(tmp_path: Path, monkeypatch: Any) -> None:
    from loop.harbor import doctor_claude

    flags = " ".join(("--setting-sources --strict-mcp-config --mcp-config --tools --allowedTools "
                      "--system-prompt --settings --output-format").split())

    def fake(auth: str, rc: int = 0) -> str:
        exe = tmp_path / "c" / "claude"
        exe.parent.mkdir(exist_ok=True)
        exe.write_text(f"#!{sys.executable}\nimport sys\na = sys.argv[1:]\n"
                       f"if a == ['--version']: print('2.1.0 (Claude Code)')\n"
                       f"elif a == ['--help']: print({flags!r})\n"
                       f"elif a == ['auth', 'status']:\n    print({auth!r}); sys.exit({rc})\n")
        exe.chmod(0o755)
        return str(exe)

    ok = doctor_claude(fake('{"loggedIn": true, "authMethod": "claude.ai"}'))
    assert ok["ok"] and [c["name"] for c in ok["checks"]] == [
        "claude_version", "claude_flags", "claude_auth"]
    assert "logged in via claude.ai" in ok["checks"][2]["detail"]
    out = doctor_claude(fake('{"loggedIn": false}'))
    assert not out["ok"] and "claude auth login" in out["checks"][2]["detail"]
    assert not doctor_claude(fake("boom", rc=1))["ok"]
    missing = doctor_claude(str(tmp_path / "nope"))
    assert not missing["ok"] and missing["checks"][-1]["detail"] == "skipped"
    json.dumps(missing)


def test_doctor_cli_accepts_claude_and_rejects_unknown(tmp_path: Path) -> None:
    assert _loop(tmp_path, "doctor", "nope").returncode == 2
    help_ = _loop(tmp_path, "doctor", "--help").stdout
    assert "claude" in help_


def test_cli_still_has_seven_commands_and_twelve_run_options() -> None:
    from typer.main import get_command

    from loop.cli import app

    cmd = get_command(app)
    assert sorted(cmd.commands) == ["doctor", "export", "init", "inspect", "kit", "run", "view"]
    visible = [p for p in cmd.commands["run"].params
               if p.param_type_name == "option" and not p.hidden and p.name != "help"]
    assert len(visible) == 12


# ---- 3. per-seat stdout.log


async def test_exec_seat_stdout_goes_to_the_seat_log_not_job_log(tmp_path: Path) -> None:
    from loop.harbor import make_exec_seat
    from loop.mcp import MCPBridge

    trial_dir = tmp_path / "runs" / "job" / "trial-000"
    trial = Trial("trial-000", "sealed_bid", {}, 1, "main",
                  (("seat_0", "exec:bot"), ("seat_1", "policy:random")))
    async with MCPBridge() as bridge:
        runner = make_exec_seat(bridge, [sys.executable, str(ROOT / "tests" / "fixtures" /
                                                           "mcp_bot.py")], trial_dir=trial_dir)
        outcome = await asyncio.wait_for(run_trial(
            _load_env_class(ROOT / "examples" / "sealed_bid.py")(), trial,
            {"seat_0": runner, "seat_1": random_seat}, lambda e: None,
            trial_timeout_sec=60.0, connect_timeout_sec=60.0), 120)
    assert outcome.status == "completed"
    log = (trial_dir / "seats" / "seat_0" / "stdout.log").read_text()
    assert "bot seat_0 connecting to" in log and "<REDACTED>" in log
    assert not re.search(r"/mcp/[A-Za-z0-9_-]{32,}", log)
    assert not (trial_dir.parent / "job.log").exists()


def test_job_level_failures_stay_in_job_log(tmp_path: Path) -> None:
    from loop.harbor import _compose_down, _job_logger

    trial_dir = tmp_path / "job" / "trial-000"
    _compose_down(str(tmp_path / "no-docker"), "p", _job_logger(trial_dir, "ana"))
    assert "trial-000/ana: docker compose down failed" in (tmp_path / "job" / "job.log").read_text()
    assert not (trial_dir / "seats").exists()


@pytest.mark.parametrize("fn", ["exec", "claude"])
def test_seat_exit_errors_point_to_the_seat_log(tmp_path: Path, fn: str) -> None:
    async def go() -> str:
        from loop.harbor import make_claude_seat, make_exec_seat
        from loop.mcp import MCPBridge

        exe = tmp_path / "bin" / "claude"
        exe.parent.mkdir()
        exe.write_text(f"#!{sys.executable}\nimport sys\nprint('bad news')\nsys.exit(3)\n")
        exe.chmod(0o755)
        async with MCPBridge() as bridge:
            runner = (make_exec_seat(bridge, [str(exe)], trial_dir=tmp_path / "t") if fn == "exec"
                      else make_claude_seat(bridge, model="haiku", trial_dir=tmp_path / "t",
                                            claude_bin=str(exe)))
            with pytest.raises(RuntimeError) as err:
                await runner("ana", _IdleSeatPort(), random.Random(0))
        assert "bad news" in (tmp_path / "t" / "seats" / "ana" / "stdout.log").read_text()
        return str(err.value)

    msg = asyncio.run(go())
    assert "status 3" in msg and "seats/ana/stdout.log" in msg and "job.log" not in msg


class _IdleSeatPort:
    def action_specs(self, _seat_id: str) -> tuple[()]:
        return ()


def test_stdout_log_sidecar_is_scrubbed_symlink_safe_and_seat_lens_only(tmp_path: Path) -> None:
    from loop.export import export_atif, render_html

    job = tmp_path / "job"
    trial = _seal(job, "trial-000")
    token = "T" * 43
    for seat, secret in (("ana", "ANA-SECRET"), ("bob", "BOB-SECRET")):
        seat_dir = trial / "seats" / seat
        seat_dir.mkdir(parents=True)
        (seat_dir / "stdout.log").write_text(
            f'{{"type":"result","note":"{secret}"}}\nhttp://127.0.0.1:1/mcp/{token}\nplain\n')
    public = render_html(job, "public")
    assert "ANA-SECRET" not in public and "BOB-SECRET" not in public
    ana = render_html(job, "seat:ana")
    assert "ANA-SECRET" in ana and "BOB-SECRET" not in ana and token not in ana
    assert "stdout.log" in json.dumps(export_atif(job, "seat:ana"))
    assert "ANA-SECRET" not in json.dumps(export_atif(job, "public"))
    (trial / "seats" / "ana" / "stdout.log").unlink()
    (trial / "seats" / "ana" / "stdout.log").symlink_to(trial / "events.jsonl")
    with pytest.raises(ValueError, match="symlink"):
        render_html(job, "seat:ana")


def test_viewer_renders_stream_json_and_falls_back_to_plain_lines() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    from loop.store import bundled_text

    page = bundled_text("viewer.html", "src/loop/viewer.html")
    start = page.index("function streamParts")
    end = page.index("function renderStdout")
    script = page[start:end] + """
const lines = [
 {type:"assistant",message:{content:[{type:"thinking",thinking:"hm"},{type:"text",text:"go"},
   {type:"tool_use",name:"mcp__loop__bid",input:{amount:3}}]}},
 {type:"result",subtype:"success",num_turns:2,total_cost_usd:0.5,usage:{input_tokens:7,output_tokens:2}},
 {type:"system"}];
console.log(JSON.stringify(lines.map(streamParts)));"""
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30)
    parts = json.loads(out.stdout)
    assert [k for k, _ in parts[0]] == ["thinking", "text", "tool_use"]
    assert "mcp__loop__bid" in parts[0][2][1]
    assert "success" in parts[1][0][1] and "$0.5000" in parts[1][0][1] and "7 in" in parts[1][0][1]
    assert parts[2] == []


# ---- 4. graceful exit wait


async def test_seats_get_a_grace_period_after_ended_before_cancellation() -> None:
    from loop import core

    assert core.SEAT_GRACE_SEC >= 3.0
    env_cls = _load_env_class(PHASED)
    flushed: list[str] = []

    async def slow_flush(seat_id: str, port: Any, rng: Any) -> None:
        await random_seat(seat_id, port, rng)  # returns on status "ended"
        await asyncio.sleep(1.2)  # past the old 0.5s grace: e.g. claude writing its last line
        flushed.append(seat_id)

    outcome = await run_trial(env_cls(), _trial(), {"a": slow_flush, "b": random_seat},
                              lambda e: None, trial_timeout_sec=30.0)
    assert outcome.status == "completed"
    assert flushed == ["a"]


async def test_fast_seats_add_no_exit_delay() -> None:
    import time

    started = time.monotonic()
    outcome = await run_trial(_env(), _trial(), {"a": random_seat, "b": random_seat},
                              lambda e: None, trial_timeout_sec=30.0)
    assert outcome.status == "completed" and time.monotonic() - started < 2.0


# ---- 5. cross-trial aggregate


def _job_with(tmp_path: Path, rows: list[tuple[str, dict[str, Any]]]) -> Path:
    job = tmp_path / "runs" / "20260101-000000-000000-demo"
    for i, (status, metrics) in enumerate(rows):
        _seal(job, f"trial-{i:03d}", metrics, status)
    return job


def test_aggregate_metrics_math_skips_non_completed_non_numeric_and_bools() -> None:
    from loop.export import aggregate_metrics

    rows = [{"result": {"status": s, "metrics": m}} for s, m in (
        ("completed", {"score": 2, "ok": True, "name": "x", "bad": float("inf")}),
        ("completed", {"score": 4}), ("completed", {"score": 6, "late": 1.5}),
        ("void", {"score": 1000}), ("error", {}))]
    agg = aggregate_metrics(rows)
    assert (agg["trials"], agg["completed"]) == (5, 3)
    assert set(agg["metrics"]) == {"score", "late"}
    assert agg["metrics"]["score"] == {"mean": 4.0, "std": 2.0, "min": 2.0, "max": 6.0, "n": 3}
    assert agg["metrics"]["late"] == {"mean": 1.5, "std": 0.0, "min": 1.5, "max": 1.5, "n": 1}


def test_inspect_summary_aggregates_across_trials(tmp_path: Path) -> None:
    _job_with(tmp_path, [("completed", {"score": 2}), ("completed", {"score": 4}),
                         ("void", {"score": 99})])
    as_json = json.loads(_loop(tmp_path, "inspect", "latest", "--summary", "--json").stdout)
    assert as_json["aggregate"]["metrics"]["score"]["mean"] == 3.0
    assert as_json["aggregate"]["completed"] == 2 and len(as_json["trials"]) == 3
    text = _loop(tmp_path, "inspect", "latest", "--summary").stdout
    assert "aggregate (3 trials, 2 completed):" in text
    assert "score: mean=3 std=1.414 min=2 max=4 n=2" in text


def test_single_trial_summary_has_no_aggregate(tmp_path: Path) -> None:
    _job_with(tmp_path, [("completed", {"score": 2})])
    assert "aggregate" not in json.loads(
        _loop(tmp_path, "inspect", "latest", "--summary", "--json").stdout)
    assert "aggregate" not in _loop(tmp_path, "inspect", "latest", "--summary").stdout
    assert "aggregate" not in json.loads(_loop(tmp_path, "inspect", "latest", "--json").stdout)


# ---- 6. ?thinking=&effort= and seed


def _seat_cfg(tmp_path: Path, model: str, **kw: Any) -> Any:
    from loop import llm

    seen: dict[str, Any] = {}
    real = llm._AnthropicChat

    class Spy(real):  # type: ignore[valid-type,misc]
        def __init__(self, name: str, client: Any, key: Any, thinking: Any, effort: Any) -> None:
            seen.update(name=name, thinking=thinking, effort=effort)
            super().__init__(name, client, key, thinking, effort)

    llm._AnthropicChat = Spy  # type: ignore[misc]
    try:
        runner = llm.make_llm_seat(model, trial_dir=tmp_path, api_key="k", **kw)
        asyncio.run(_one_pass(runner))
    finally:
        llm._AnthropicChat = real  # type: ignore[misc]
    return seen


async def _one_pass(runner: Any) -> None:
    class Ended:
        async def observe(self, seat: str, cursor: int, timeout: float) -> Any:
            from loop.core import ObsBatch
            return ObsBatch("ended", cursor, None, ())

    with contextlib.suppress(Exception):
        await runner("ana", Ended(), random.Random(0))


def test_llm_seat_query_params_reach_the_driver(tmp_path: Path) -> None:
    seen = _seat_cfg(tmp_path, "anthropic/claude-haiku-4-5?thinking=adaptive&effort=low")
    assert seen == {"name": "claude-haiku-4-5", "thinking": {"type": "adaptive"},
                    "effort": "low"}
    only_effort = _seat_cfg(tmp_path, "anthropic/claude-haiku-4-5?effort=high")
    assert only_effort["thinking"] is None and only_effort["effort"] == "high"
    plain = _seat_cfg(tmp_path, "anthropic/claude-haiku-4-5")
    assert plain["thinking"] is None and plain["effort"] is None


@pytest.mark.parametrize("model", [
    "anthropic/m?", "anthropic/m?foo=1", "anthropic/m?thinking=adaptive&thinking=adaptive",
    "anthropic/m?thinking", "anthropic/m?effort=", "anthropic/m?effort=LOW",
    "anthropic/m?thinking=fast", "anthropic/m?effort=low&x=1", "openai/m?thinking=adaptive",
    "nope/m?effort=low"])
def test_llm_seat_rejects_bad_query_params(tmp_path: Path, model: str) -> None:
    from loop.llm import make_llm_seat

    with pytest.raises(ValueError):
        make_llm_seat(model, trial_dir=tmp_path, api_key="k")


def test_cli_accepts_query_params_in_a_seat_flag(tmp_path: Path) -> None:
    proc = _loop(tmp_path, "run", str(PHASED), "-s", "anthropic/m?bogus=1", "-s",
                 "anthropic/m", "--quiet")
    assert proc.returncode == 2 and "bad seat options" in proc.stderr


def test_trial_status_line_prints_the_seed_with_the_old_prefix_intact(tmp_path: Path) -> None:
    proc = _loop(tmp_path, "run", str(PHASED), *RANDOM, "--seed", "7")
    assert proc.returncode == 0, proc.stderr
    assert re.search(r"^trial-000: completed \(seed=7\)", proc.stdout, re.M), proc.stdout
    quiet = _loop(tmp_path, "run", str(PHASED), *RANDOM, "--quiet")
    assert "seed=" not in quiet.stdout
