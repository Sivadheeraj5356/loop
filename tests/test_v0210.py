"""v0.2.10 "show, don't tell": the LiveContract `_settle` collision, the kernel lens's real fault
reason, visual standings in `loop inspect --summary`, and the HTML replay's stage boards."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from loop import kit
from loop.core import Event, SeatSpec, Trial, random_seat, run_trial

ROOT = Path(__file__).resolve().parents[1]
LOOP = Path(sys.executable).parent / "loop"
SGR = re.compile(r"\x1b\[[0-9;]*m")


def _loop(cwd: Path, *args: str, drop: tuple[str, ...] = ()) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in drop}
    return subprocess.run([str(LOOP), *args], cwd=cwd, capture_output=True, text=True,
                          timeout=180, env=env)


# ------------------------------------------------------------------ 1. LiveContract `_settle`


class Tap(kit.Action):
    """Tap the floor once."""
    note: int = 0


class Settler(kit.LiveContract):
    """An author's own `_settle` helper (a natural name for a market) must not hijack the floor."""
    actions, max_actions = (Tap,), 5
    settled = 0

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return (SeatSpec("a", "p", "env_managed"), SeatSpec("b", "p", "env_managed"))

    def _settle(self) -> None:  # the author's helper: a different signature, called by them only
        type(self).settled += 1

    def on_action(self, state: Any, seat_id: str, action: Any, rng: Any, emit: Any) -> None:
        emit("tapped", {"seat": seat_id, "n": state.tick})
        self._settle()


async def test_author_defined_settle_never_collides_with_live_contract_internals() -> None:
    log: list[Event] = []
    trial = Trial("t", "settler", {}, 3, "main", (("a", "x"), ("b", "x")))
    out = await run_trial(Settler(), trial, dict.fromkeys("ab", random_seat), log.append)
    assert (out.status, out.metrics) == ("completed", {"actions": 5}), out
    assert Settler.settled == 5 and sum(e.kind == "tapped" for e in log) == 5
    assert not hasattr(kit.LiveContract, "_settle") and hasattr(kit.LiveContract, "_kit_settle")


# ------------------------------------------------------------------ 2. kernel lens fault reason


@pytest.fixture(scope="module")
def infra_job(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real pit job whose Anthropic seat has no API key: an `infra` fault, sealed."""
    cwd = tmp_path_factory.mktemp("kernel")
    _loop(cwd, "run", str(ROOT / "examples" / "pit.py"), "-s", "3@policy:random",
          "-s", "anthropic/claude-opus-5-5", "--quiet", drop=("ANTHROPIC_API_KEY",))
    (job,) = (cwd / "runs").iterdir()
    return job


def test_kernel_lens_shows_the_real_fault_reason_and_public_masks_it(infra_job: Path) -> None:
    real = "missing ANTHROPIC_API_KEY"
    sealed = json.loads((infra_job / "trial-000" / "result.json").read_text())
    assert sealed["fault"] == "infra" and real in sealed["reason"]
    kernel = _loop(infra_job.parent.parent, "inspect", str(infra_job), "--lens", "kernel").stdout
    assert real in kernel.splitlines()[0]  # the status line
    end = kernel[kernel.index("trial.end"):]  # the event the trial logged through public()
    assert real in end and "infra error" not in end, end
    as_json = json.loads(_loop(infra_job.parent.parent, "inspect", str(infra_job), "--lens",
                               "kernel", "--json").stdout)["trials"][0]
    ends = [e for e in as_json["events"] if e["kind"] == "trial.end"]
    assert as_json["result"]["reason"] == sealed["reason"] == ends[0]["data"]["reason"]
    for lens in ("public", "seat:seat_0"):
        out = _loop(infra_job.parent.parent, "inspect", str(infra_job), "--lens", lens).stdout
        assert real not in out and "infra error" in out, (lens, out)


# ------------------------------------------------------------------ 3. terminal: show, don't tell


def test_summary_collapses_fifty_seats_and_draws_diverging_bars_on_a_tty() -> None:
    from loop.export import format_metrics_lines

    metrics = {f"score_seat_{i}": float(25 - i) for i in range(50)} | {"final_price": 0.43}
    plain = "\n".join(format_metrics_lines(metrics, color=False, width=100))
    assert "(+42 more)" in plain and plain.count("seat_") == 8  # top 5 + bottom 3, no wall
    assert plain.index("seat_0 +25") < plain.index("(+42 more)") < plain.index("seat_49 -24")
    full = "\n".join(format_metrics_lines(metrics, color=False, width=100, collapse=False))
    assert "more)" not in full and full.count("seat_") == 50  # `--raw`/default never collapse
    tty = format_metrics_lines(metrics, color=True, width=100)
    rows = {SGR.sub("", r).split()[0]: SGR.sub("", r) for r in tty if "seat_" in r}
    assert len(rows) == 8 and any("(+42 more)" in SGR.sub("", r) for r in tty)
    axis = {s: r.index("│") for s, r in rows.items()}
    assert len(set(axis.values())) == 1  # one shared zero axis
    left = {s: r[:axis[s]].count("█") for s, r in rows.items()}
    right = {s: r[axis[s]:].count("█") for s, r in rows.items()}
    assert right["seat_0"] == 15 and left["seat_0"] == 0 and right["seat_1"] < 15
    assert left["seat_49"] > 0 and right["seat_49"] == 0  # losses grow left of the axis
    assert "\x1b[32m" in next(r for r in tty if "seat_0 " in SGR.sub("", r))  # gains are green
    assert "\x1b[31m" in next(r for r in tty if "seat_49" in SGR.sub("", r))  # losses are red
    assert max(len(SGR.sub("", r)) for r in tty) <= 100


def _view(events: list[dict[str, Any]], metrics: dict[str, Any], reason: str = "") -> dict:
    evs = [{"seq": i, "kind": k, "seat": None, "data": d} for i, (k, d) in enumerate(events)]
    return {"trial_id": "t", "events": evs, "calls": {}, "result": {
        "status": "completed", "fault": None, "reason": reason, "metrics": metrics}}


def test_summary_headline_and_bounded_gauges_come_from_the_trial_itself() -> None:
    from loop.export import render_inspect_text

    view = _view([("pandemic.open", {"outbreak_limit": 6, "max_rounds": 12, "max_cures": 3}),
                  ("game.over", {"team_won": False, "reason": "outbreak limit reached"})],
                 {"cures_found": 2, "outbreaks": 7, "rounds_played": 4, "pnl_seat_0": 3.0})
    lines = render_inspect_text([view], "public", summary=True, color=False)
    assert lines[0] == "t: completed (public lens)"  # line 0's status contract is unchanged
    assert lines[1] == "  ▶ TEAM LOST · outbreak limit reached · leader seat_0 pnl +3"
    assert "  cures_found 2/3 ████████░░░░" in lines  # fixed 12-block gauges
    assert "  outbreaks 7/6 ████████████▶" in lines  # past its limit: an overflow marker
    assert "  rounds_played 4/12 ████░░░░░░░░" in lines


def test_gauges_match_whole_metric_names_only_and_never_booleans() -> None:
    from loop.export import render_inspect_text

    view = _view([("rules", {"max_energy_price": 20, "max_bid": 100, "flag_limit": True,
                             "max_energy_used": 10})],
                 {"energy_used": 4, "energy_price": 17, "bid_volume": 120, "flag": 1})
    text = "\n".join(render_inspect_text([view], "public", summary=True, color=False))
    assert "energy_used 4/10 " in text  # its own bound, not `max_energy_price`'s 20
    assert "energy_price 17/20" in text and "bid_volume 120/" not in text and "flag 1/" not in text


def test_headline_is_authoritative_and_never_a_bare_marker() -> None:
    from loop.export import render_inspect_text

    early = [("auction.end", {"winner": "alice"}), ("round.end", {"round": 2})]
    lines = render_inspect_text([_view(early, {"errors_seat_0": 5, "errors_seat_1": 2})],
                                "public", summary=True, color=False)
    assert not any("▶" in ln for ln in lines), lines  # no winner, no score: nothing to claim
    assert not any("ALICE" in ln for ln in lines)  # an intermediate `winner` names nobody
    named = render_inspect_text([_view([("game.over", {"winner": "red", "cause": "flag_taken"})],
                                       {})], "public", summary=True, color=False)
    assert named[1] == "  ▶ RED WON · Flag taken"  # snake_case reads as words


def test_standings_use_real_seat_ids_and_rank_scores_over_flags(tmp_path: Path) -> None:
    from loop.export import render_inspect_text

    start = ("trial.start", {"contract": "duel", "seats": ["alice", "bob", "bob_2"]})
    view = _view([start, ("game.over", {"winner": "town"})], {
        "survived_alice": 1, "survived_bob": 0, "survived_bob_2": 1,
        "score_alice": 0, "score_bob": 1, "score_bob_2": 1})
    text = "\n".join(render_inspect_text([view], "public", summary=True, color=False))
    assert "score: ✓ bob bob_2 ✗ alice" in text and "survived: ✓ alice bob_2 ✗ bob" in text
    assert text.index("score:") < text.index("survived:")  # a named score before a flag
    pnl = _view([start], {"pnl_alice": 4.5, "pnl_bob": -2, "pnl_bob_2": 4.5})
    assert "leader alice pnl +4.5 (tied)" in render_inspect_text(
        [pnl], "public", summary=True, color=False)[1]


@pytest.mark.parametrize(("kind", "data", "seen"), [
    ("votes", {"eliminated": "alice", "tally": {"alice": 3}}, ["eliminated=alice", "alice:3"]),
    ("trade", {"buyer": "a", "seller": "b", "suit": "hearts", "price": 5, "qty": 9},
     ["buyer=a", "seller=b", "suit=hearts", "price=5", "qty=9"]),
    ("trade", {"seats": ["a", "b"], "count": 2, "price": 100}, ["count=2", "price=100"]),
    ("action", {"kind": "bid", "at": "r1", "amount": 50, "qty": 3},
     ["kind=bid", "at=r1", "amount=50", "qty=3"]),
    ("game.over", {"winner": "red", "cause": "x", "day": 2, "score": 7},
     ["winner=red", "cause=x", "day=2", "score=7"]),
])
def test_live_lines_keep_every_field(kind: str, data: dict[str, Any], seen: list[str]) -> None:
    from loop.export import format_event_line

    line = format_event_line(kind, data, color=False)
    assert all(s in line for s in seen), line
    assert "nobody out" not in line and "?" not in line


def test_live_lines_show_every_scalar_and_never_raise() -> None:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from loop.export import format_event_line

    word = st.text("abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=10)
    scalar = st.none() | st.booleans() | st.integers(-10**6, 10**6) | word
    kinds = st.sampled_from(["trade", "action", "votes", "game.over", "shout", "bell", "x.y"])

    @settings(max_examples=300, deadline=None)
    @given(kinds, st.dictionaries(word.filter(lambda k: k != "action_id"), scalar, max_size=8))
    def check(kind: str, data: dict[str, Any]) -> None:
        line = format_event_line(kind, data, color=False)
        for v in data.values():
            shown = str(v).lower() if isinstance(v, bool) or v is None else str(v)
            assert shown in line, (shown, line)

    leaf = st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text()
    value = st.recursive(leaf, lambda c: st.lists(c, max_size=3) | st.dictionaries(
        st.text(max_size=5), c, max_size=3), max_leaves=6)

    @settings(max_examples=200, deadline=None)
    @given(kinds, st.dictionaries(st.text(max_size=6), value, max_size=8))
    def safe(kind: str, data: dict[str, Any]) -> None:
        line = format_event_line(kind, data, color=True)  # raising here would fault a live trial
        assert "\n" not in SGR.sub("", line) and not SGR.sub("", line).count("\x1b")

    check()
    safe()


def test_env_context_params_is_the_trials_params() -> None:
    from loop.core import EnvContext

    trial = Trial("t", "c", {"max_days": 4}, 0, "main", ())
    ctx = EnvContext(trial, emit=lambda *a, **k: None, rng=lambda *a: None)  # type: ignore[arg-type]
    assert ctx.params is trial.params and ctx.params == {"max_days": 4}


def test_llms_sections_end_at_headings_not_code_comments() -> None:
    from loop.cli import _llms_section

    py = _llms_section("### Python seats")
    assert py.strip() and "## " not in py and "async def" not in py.split("\n")[0]
    styles = _llms_section("## Three contract styles")
    assert "TurnContract" in styles and "LiveContract" in styles


# ------------------------------------------------------------------ 4. HTML Replay Studio


STARTERS = {"figgie": 4, "mafia": 6, "pandemic": 4, "pit": 4}


@pytest.fixture(scope="module")
def starter_jobs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """All four native starters, run for real with random seats."""
    cwd, jobs = tmp_path_factory.mktemp("starters"), {}
    for name, seats in STARTERS.items():
        out = _loop(cwd, "run", str(ROOT / "examples" / f"{name}.py"), "-s",
                    f"{seats}@policy:random", "--quiet")
        assert out.returncode == 0, out.stderr
        jobs[name] = next(p for p in (cwd / "runs").iterdir() if p.name.endswith(f"-{name}"))
    return jobs


def test_viewer_ships_stages_hero_and_playback_without_network_or_dynamic_code() -> None:
    from loop.store import bundled_text

    page = bundled_text("viewer.html", "src/loop/viewer.html")
    lower = page.lower()
    for banned in ("http", "<link", "src=", "innerhtml", "eval", "xmlns"):
        assert banned not in lower, banned
    for part in ("const FIGGIE", "const MAFIA", "const PANDEMIC", "const PIT",
                 "function renderStage", "function renderHero", "function standBars",
                 "function guard",
                 'id="play-btn"', 'id="speed-sel"',
                 ">1×<", ">2×<", ">4×<", "▶ Play", "⏸ Pause", 'id="stage"', 'id="hero"'):
        assert part in page, part


@pytest.mark.parametrize("name", sorted(STARTERS))
def test_viewer_renders_each_native_starter_through_every_lens(
        name: str, starter_jobs: dict[str, Path]) -> None:
    from loop.export import render_html

    for lens in ("public", "seat:seat_0"):
        page = render_html(starter_jobs[name], lens)
        assert "http" not in page.lower() and "<link" not in page.lower()
        data = json.loads(re.search(r'id="loop-data">(.*?)</script>', page, re.S).group(1))
        kinds = {e["kind"] for t in data["trials"] for e in t["events"]}
        assert {"trial.start", "trial.end"} <= kinds, kinds


NODE = pytest.mark.skipif(not __import__("shutil").which("node"), reason="node not installed")
HARNESS = ROOT / "tests" / "fixtures" / "viewer_harness.js"


def _page(tmp_path: Path, job: Path, lens: str = "public") -> dict[str, Any]:
    """Render `job`, then run the page's own script over a tiny fake DOM in node (every frame
    played): what its hero, stage, strip and lanes say."""
    from loop.export import render_html

    page = tmp_path / f"{job.name}-{lens.replace(':', '_')}.html"
    page.write_text(render_html(job, lens), encoding="utf-8")
    out = subprocess.run(["node", str(HARNESS), str(page)], capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def _job(root: Path, name: str, events: list[tuple[Any, ...]],
         metrics: dict[str, Any], seats: tuple[str, ...] = ("seat_0", "seat_1")) -> Path:
    """A sealed job of a contract no stage knows, written through the real store."""
    from loop import store
    from loop.core import Outcome

    trial = root / f"20261215-000000-000000-{name}" / "trial-000"
    trial.mkdir(parents=True)
    log = [("trial.start", {"contract": name, "seats": list(seats)}), *events, ("trial.end", {})]
    with store.EventWriter(trial / store.EVENTS_FILE) as w:
        for i, (kind, data, *seat) in enumerate(log):  # `(kind, data, seat)`: private to it
            vis, who = ((seat[0],), seat[0]) if seat else ("public", None)
            w.append(Event(i, kind, data, vis, who))
    store.write_result(trial, Outcome("completed", None, metrics), {})
    return trial.parent


@pytest.mark.parametrize("width", [80, 100, 120])
def test_summary_fits_the_terminal_and_never_orphans_a_value(
        width: int, starter_jobs: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from loop.export import render_inspect_text
    from loop.store import trial_view

    monkeypatch.setenv("COLUMNS", str(width))
    fifty = _view([], {f"score_seat_{i}": float(25 - i) for i in range(50)} | {
        f"a_rather_long_metric_name_{i}": i * 1000.5 for i in range(9)})
    views = [trial_view(job / "trial-000", "public") for job in starter_jobs.values()]
    for color in (False, True):
        text = render_inspect_text([*views, fifty], "public", summary=True, color=color)
        for line in map(SGR.sub, [""] * len(text), text):
            assert len(line) <= width, (width, line)
            assert not re.fullmatch(r"\s*[-+]?[\d.]+\s*", line), (width, line)  # an orphan value
    mafia = render_inspect_text([trial_view(starter_jobs["mafia"] / "trial-000", "public")],
                                "public", summary=True, color=False)
    assert "survived" not in mafia[1] and (" WON" in mafia[1] or "DRAW" in mafia[1])
    body = "\n".join(mafia)
    assert body.index("  score: ✓") < body.index("  survived: ✓")


@NODE
@pytest.mark.parametrize("name", sorted(STARTERS))
def test_each_starter_claims_its_stage_and_tells_the_result(
        name: str, starter_jobs: dict[str, Path], tmp_path: Path) -> None:
    for lens in ("public", "seat:seat_0"):
        got = _page(tmp_path, starter_jobs[name], lens)
        assert got["stage"] == name and not got["warnings"] and not got["stageHidden"], got
        assert got["title"] and got["title"] != "COMPLETED" and "▶" not in got["title"], got
    if name == "mafia":  # the winning faction ranks, never a surviving loser
        assert got["standKey"] == "score" and got["flags"] == 1, got
    if name == "pit":  # a live floor counts steps, not "0 ticks"
        assert "steps" in got["meta"] and "ticks" not in got["tickLabel"], got
        assert "winner" not in got["strip"], got  # the `-1` sentinel is hidden
    if name == "figgie":
        assert " ahead of " in got["sub"] and got["chartTitle"] == "Trade price by suit", got


@NODE
@pytest.mark.parametrize(("name", "events"), [
    ("auction", [("phase.next", {"phase": "auction", "day": 1}),
                 ("phase.next", {"phase": "bidding", "day": 2})]),
    ("commodities", [("table.open", {"pot": 10}), ("book", {"bids": {"oil": ["seat_0", 20]}}),
                     ("round.settled", {"majority_winners": "seat_0", "pnl": 3})]),
    ("epidemic", [("round.end", {"positions": {"seat_0": "x"}, "cubes": {"x": {"red": 1}}})]),
    ("floor", [("floor.open", {"commodities": ["oil", "gas"]}), ("trade", {"seats": "x"})]),
    ("cards", [("trade", {"buyer": "seat_0", "seller": "seat_1", "suit": "hearts", "price": 3})]),
])
def test_unrelated_contracts_never_select_a_starter_stage(
        name: str, events: list[tuple[str, dict[str, Any]]], tmp_path: Path) -> None:
    got = _page(tmp_path, _job(tmp_path, name, events, {"pnl_seat_0": 1, "pnl_seat_1": -1}))
    assert got["stage"] is None and got["stageHidden"] and not got["warnings"], got
    assert got["title"] == f"{name.upper()} · seat_0 +1", got


@NODE
def test_a_stage_that_throws_falls_back_to_the_generic_view(tmp_path: Path) -> None:
    """Named `figgie`, but a buyer no stage can key by: the dry run throws, the page stays
    generic (and the event still renders as data)."""
    events = [("table.open", {"pot": 5, "round": 1}),
              ("trade", {"buyer": {"toString": 1}, "seller": "seat_1", "suit": "hearts",
                         "price": 3})]
    got = _page(tmp_path, _job(tmp_path, "figgie", events, {"pnl_seat_0": 2}))
    assert got["stage"] is None and got["warnings"] and got["title"] == "FIGGIE · seat_0 +2", got


@NODE
def test_generic_hero_resolves_markets_ranks_ties_and_frames_the_lens_seat(
        tmp_path: Path) -> None:
    seats = tuple(f"seat_{i}" for i in range(20))
    scores = {f"score_seat_{i}": 10.0 - i for i in range(20)} | {"score_seat_3": 8.0}
    prices = [e for t, p in enumerate((0.55, 0.62, 0.7, 0.77))
              for e in (("tick", {"tick": t}), ("market.price", {"price_yes": p}))]
    events = [("market.open", {"price_yes": 0.5, "question": "YES?"}), *prices,
              ("receipt", {"pnl": 3.5, "final_cash": 103.5}, "seat_7")]
    job = _job(tmp_path, "market", events, scores | {"resolved_yes": 1, "final_price": 0.77},
               seats)
    got = _page(tmp_path, job)
    assert got["title"] == "RESOLVED YES · Final 77.0%", got
    assert "seat_0 leads on score +10 (+1 ahead of seat_1)" in got["sub"], got
    assert "🥉seat_2+8🥉seat_3+8" in got["stand"], got  # a tie shares its rank and medal
    assert got["refs"] == [1] and got["lanes"] == 4, got  # truth line; All · Top 5 · sys · picker
    assert got["hilite"] == ["seat_0", "seat_1", "seat_2", "seat_3", "seat_4"], got
    seat = _page(tmp_path, job, "seat:seat_7")
    assert "seat_7" in seat["you"] and "#8 of 20" in seat["you"] and "pnl+3.5" in seat["you"]


def test_llms_txt_has_the_pattern_tree_and_a_true_cheat_sheet() -> None:
    import inspect

    from loop import load_contract
    from loop.core import SeatSpec

    text = (ROOT / "llms.txt").read_text(encoding="utf-8")
    tree = text[text.index("## Which pattern?"):text.index("## Imports & signatures")]
    assert len([ln for ln in tree.splitlines() if ln.startswith("- ")]) == 6
    for fact in ("from loop import load_contract", 'on_no_action="void"', '-> None | "rejection',
                 "BOTH duration_s and max_actions", "vis=[seat_id]", "PYTHONPATH="):
        assert fact in text, fact
    assert inspect.signature(load_contract).return_annotation in (type, "type")  # a class
    assert SeatSpec("seat_0", "p").on_no_action == "void"
