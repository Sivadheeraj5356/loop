"""v0.2.6 DX: `--set`, `TickKit.phase_actions`, resumed-RNG salt, pipe-safe output, `py=` docs."""

from __future__ import annotations

import asyncio
import json
import os
import re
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
    (entry,) = [e for e in kit_catalog() if e["name"] == "TickKit"]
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
    assert "events" not in t0 and t0["ticks"] == 20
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
