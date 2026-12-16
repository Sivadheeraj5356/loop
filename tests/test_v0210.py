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


def test_summary_collapses_fifty_seats_and_draws_proportional_bars_on_a_tty() -> None:
    from loop.export import format_metrics_lines

    metrics = {f"score_seat_{i}": float(25 - i) for i in range(50)} | {"final_price": 0.43}
    plain = "\n".join(format_metrics_lines(metrics, color=False, width=100))
    assert "(+42 more)" in plain and plain.count("seat_") == 8  # top 5 + bottom 3, no wall
    assert plain.index("seat_0 +25") < plain.index("(+42 more)") < plain.index("seat_49 -24")
    tty = format_metrics_lines(metrics, color=True, width=100)
    rows = {SGR.sub("", r).split()[0]: SGR.sub("", r) for r in tty if "seat_" in r}
    assert len(rows) == 8 and any("(+42 more)" in SGR.sub("", r) for r in tty)
    bars = {s: r.count("█") for s, r in rows.items()}
    assert bars["seat_0"] == 30 and bars["seat_1"] < bars["seat_0"] and bars["seat_49"] > 0
    assert "\x1b[32m" in next(r for r in tty if "seat_0 " in SGR.sub("", r))  # gains are green
    assert "\x1b[31m" in next(r for r in tty if "seat_49" in SGR.sub("", r))  # losses are red
    assert max(len(SGR.sub("", r)) for r in tty) <= 100


def test_summary_headline_and_bounded_gauges_come_from_the_trial_itself() -> None:
    from loop.export import render_inspect_text

    events = [{"seq": 0, "kind": "pandemic.open", "seat": None,
               "data": {"outbreak_limit": 6, "max_rounds": 12, "max_cures": 3}},
              {"seq": 1, "kind": "game.over", "seat": None,
               "data": {"team_won": False, "reason": "outbreak limit reached"}}]
    view = {"trial_id": "t", "events": events, "calls": {}, "result": {
        "status": "completed", "fault": None, "reason": "", "metrics": {
            "cures_found": 2, "outbreaks": 6, "rounds_played": 4, "pnl_seat_0": 3.0}}}
    lines = render_inspect_text([view], "public", summary=True, color=False)
    assert lines[0] == "t: completed (public lens)"  # line 0's status contract is unchanged
    assert lines[1] == "  ▶ TEAM LOST · outbreak limit reached · leader seat_0 pnl +3"
    assert "  cures_found 2/3 ██░" in lines and "  outbreaks 6/6 ██████" in lines
    assert "  rounds_played 4/12 ████░░░░░░░░" in lines


@pytest.mark.parametrize(("kind", "data", "seen"), [
    ("trade", {"buyer": "seat_0", "seller": "seat_2", "suit": "spades", "price": 14},
     "seat_0 bought ♠ @ 14 from seat_2"),
    ("trade", {"seats": ["seat_0", "seat_2"], "count": 2}, "seat_0 ⇄ seat_2 ×2"),
    ("shout", {"seat": "seat_1", "count": 2}, 'seat_1   "2!"'),
    ("bell", {"seat": "seat_3", "commodity": "wheat"}, "★ cornered wheat"),
    ("votes", {"eliminated": None, "tally": {}, "votes": {}}, "nobody out"),
    ("outbreak", {"city": "paris", "strain": "blue", "total": 4},
     "OUTBREAK paris (blue) · total 4"),
    ("action", {"seat": "seat_1", "kind": "travel", "at": "atlanta", "city": "paris"},
     "travel atlanta → paris"),
])
def test_live_lines_say_what_happened(kind: str, data: dict[str, Any], seen: str) -> None:
    from loop.export import format_event_line

    assert seen in format_event_line(kind, data, color=False)


def test_live_line_templates_never_raise_on_any_data() -> None:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from loop.export import _SAY, format_event_line

    leaf = st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text()
    value = st.recursive(leaf, lambda c: st.lists(c, max_size=3) | st.dictionaries(
        st.text(max_size=5), c, max_size=3), max_leaves=6)
    keys = sorted({k for ts in _SAY.values() for t in ts for k in re.findall(r"{(\w+)}", t)})

    @settings(max_examples=300, deadline=None)
    @given(st.sampled_from(sorted(_SAY)), st.dictionaries(st.sampled_from(keys) | st.text(
        max_size=6), value, max_size=8))
    def check(kind: str, data: dict[str, Any]) -> None:
        line = format_event_line(kind, data, color=True)  # raising here would fault a live trial
        assert "\n" not in SGR.sub("", line) and not SGR.sub("", line).count("\x1b")

    check()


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
    for banned in ("http", "<link", "src=", "innerhtml", "eval(", "xmlns"):
        assert banned not in lower, banned
    for part in ("const FIGGIE", "const MAFIA", "const PANDEMIC", "const PIT",
                 "function renderStage", "function renderHero", "function standBars",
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


@pytest.mark.skipif(not __import__("shutil").which("node"), reason="node not installed")
@pytest.mark.parametrize("name", sorted(STARTERS))
def test_each_stage_folds_its_real_events_into_a_board(
        name: str, starter_jobs: dict[str, Path]) -> None:
    """Run the page's own stage code in node over the real trial: it must match, fold every
    event without throwing, and its banner must name the outcome."""
    from loop.export import render_html

    page = render_html(starter_jobs[name], "public")
    data = re.search(r'id="loop-data">(.*?)</script>', page, re.S).group(1)
    script = page[page.index("// ---" + "-" * 63 + " stages"):page.index("function svgEl")]
    stage_defs = page[page.index("const FIGGIE"):page.index("function stageState")]
    js = (
        "const isObj = v => v !== null && typeof v === 'object' && !Array.isArray(v);"
        "const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);"
        "const isPair = v => Array.isArray(v) && v.length === 2 && typeof v[1] === 'number';"
        "const document = {getElementById: () => ({namespaceURI: 'svg'})};"
        "let LENS_SEAT = null, D = {job_id: 'j'}, MM = {stand: new Map(), m: {}};"
        "const fmtNum = String, signed = v => (v > 0 ? '+' : '') + v;"
        + script.replace("let STAGE = null", "let STAGE_ = null") + stage_defs
        + f"const T = {data}.trials[0]; let SEATS = T.events[0].data.seats;"
        "const hit = STAGES.filter(s => s.test(T.events));"
        "const st = hit[0].init(); for (const e of T.events) hit[0].apply(st, e, dd(e));"
        "const b = hit[0].banner(st);"
        "console.log(JSON.stringify({n: hit.length, title: hit[0].title, banner: b && b.title}));")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout)
    assert got["n"] == 1, got  # exactly one stage claims each starter
    want = {"figgie": "FIGGIE · seat_", "mafia": " WON", "pandemic": "", "pit": "PIT · "}[name]
    if name == "pit":  # a random floor either corners or closes; the banner says which
        assert got["banner"] is None or "Cornered" in got["banner"], got
    else:
        assert got["banner"] is not None and want in got["banner"], got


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
