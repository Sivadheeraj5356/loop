"""v0.2.7 UX: contract metric order, Rich TUI safety, stdout.log digest, actor attribution,
burst folding, action tallies, and the offline/XSS invariants of the HTML Replay Studio."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from loop.core import Event, Outcome

ROOT = Path(__file__).resolve().parents[1]
PHASED = ROOT / "tests" / "fixtures" / "phased"
LOOP = Path(sys.executable).parent / "loop"
SGR = re.compile(r"\x1b\[[0-9;]*m")  # the only escape Rich may emit: our own colours
PWN = "[bold red]pwn[/]"
ORDER = {"zeta": 1, "alpha": 2.5, "mid": -3, "ledger_conserved": 1}


def _loop(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(LOOP), *args], cwd=cwd, capture_output=True, text=True,
                          timeout=180, stdin=subprocess.DEVNULL)


def _seal(job: Path, events: list[Event], metrics: dict[str, Any] | None = None) -> Path:
    from loop.store import EventWriter, write_result

    trial = job / "trial-000"
    trial.mkdir(parents=True)
    with EventWriter(trial / "events.jsonl") as writer:
        for event in events:
            writer.append(event)
    write_result(trial, Outcome("completed", metrics=metrics or {}))
    return trial


def _page_data(page: str) -> dict[str, Any]:
    (blob,) = re.findall(r'<script type="application/json" id="loop-data">(.*?)</script>',
                         page, re.S)
    return json.loads(blob)


# ------------------------------------------------------------------ 1. metric order


def test_contract_metric_order_survives_seal_inspect_html_and_tui(tmp_path: Path) -> None:
    from loop.export import format_metrics_lines, render_html
    from loop.store import read_result, trial_view

    trial = _seal(tmp_path / "job", [Event(0, "tick", {"tick": 0})], ORDER)
    assert list(read_result(trial).metrics) == list(ORDER)
    assert list(trial_view(trial, "public")["result"]["metrics"]) == list(ORDER)
    (entry,) = _page_data(render_html(tmp_path / "job"))["trials"]
    assert entry["metric_order"] == list(ORDER) and list(entry["outcome"]["metrics"]) == list(ORDER)
    grid = "\n".join(format_metrics_lines(ORDER, color=False, width=200))
    assert grid.index("zeta") < grid.index("alpha") < grid.index("mid")
    assert "✓ invariants 1/1 (ledger_conserved)" in grid


def test_metrics_grid_never_exceeds_the_terminal_width() -> None:
    from loop.export import format_metrics_lines

    metrics = {f"some_fairly_long_metric_name_{i}": i * 1.23456 for i in range(27)}
    metrics |= {"pnl_seat_0": -30.0, "pnl_seat_1": 110.0, "vault_solvent": 0}
    for width in (60, 80, 110):
        lines = format_metrics_lines(metrics, color=False, width=width)
        assert max(map(len, lines)) <= width, (width, lines)
    text = "\n".join(format_metrics_lines(metrics, color=False, width=100))
    assert "✗ invariants 0/1: vault_solvent=0" in text
    assert re.search(r"pnl: seat_1 \+110 seat_0 -30", text)


# ------------------------------------------------------------------ 2. Rich markup safety


def test_rich_markup_and_escapes_in_event_text_render_literally(tmp_path: Path) -> None:
    from loop.export import format_event_line, format_metrics_lines, render_inspect_text
    from loop.store import trial_view

    line = format_event_line(PWN, {PWN: PWN, "n": f"{PWN}\x1b[2J"}, seat=PWN, color=True)
    assert line.count(PWN) == 5 and "\\x1b[2J" in line
    assert not SGR.sub("", line).count("\x1b")
    rows = format_metrics_lines({PWN: PWN}, color=True)
    assert all(PWN in SGR.sub("", r) for r in rows[1:]) and not SGR.sub("", "".join(rows)).count(
        "\x1b")
    trial = _seal(tmp_path / "job", [Event(0, PWN, {"text": PWN}, seat="seat_0")], {PWN: 1})
    for kw in ({}, {"summary": True}, {"raw": True}):
        text = "\n".join(render_inspect_text([trial_view(trial, "public")], "public",
                                             color=True, **kw))
        assert PWN in SGR.sub("", text) and "\x1b" not in SGR.sub("", text)
        plain = "\n".join(render_inspect_text([trial_view(trial, "public")], "public",
                                              color=False, **kw))
        assert "\x1b" not in plain and PWN in plain


def test_kind_tone_matches_whole_words_only() -> None:
    from loop.export import _tone

    assert _tone("trial.end") == "green" and _tone("action.rejected") == "yellow"
    assert _tone("spend") == _tone("pending") == _tone("recommend") == "cyan"


# ------------------------------------------------------------------ 3. actor, folding, diffs


def test_actor_comes_from_data_seat_when_the_event_has_none() -> None:
    from loop.export import format_event_line

    line = format_event_line("quote", {"kind": "bid", "price": 15, "seat": "seat_1"}, seq=5,
                             color=False)
    assert re.match(r"\s+5 quote\s+seat_1\s+kind=bid price=15", line), line
    assert "seat=" not in line
    by = format_event_line("vote", {"by": "ana", "target": "bob"}, color=False)
    assert re.search(r"vote\s+ana\s+target=bob", by) and "by=" not in by


def test_inspect_folds_bursts_flattens_payloads_and_diffs_snapshots() -> None:
    from loop.export import format_events

    posts = [{"seq": i, "kind": "board.post", "seat": f"seat_{i}",
              "data": {"content": {"fields": {"p_yes_pct": p}, "template": "forecast"},
                       "seat": f"seat_{i}"}} for i, p in enumerate((60, 40, 95))]
    book = {"bids": {"hearts": ["seat_1", 15]}, "offers": {}, "tick_in_round": 0}
    books = [{"seq": 3, "kind": "tick", "seat": None, "data": {"tick": 1}},
             {"seq": 4, "kind": "book", "seat": None, "data": book},
             {"seq": 5, "kind": "tick", "seat": None, "data": {"tick": 2}},
             {"seq": 6, "kind": "book", "seat": None, "data": {**book, "tick_in_round": 1}}]
    text = "\n".join(format_events(posts + books, width=120))
    assert re.search(r"board\.post\s+×3\s+forecast p_yes_pct: seat_0 60 · seat_1 40 · "
                     r"seat_2 95", text), text
    assert "bids=hearts:seat_1@15" in text and '{"fields"' not in text
    assert re.search(r"6 book\s+tick_in_round=1 \(\+2 same\)", text), text


def test_summary_tallies_each_seats_actions() -> None:
    from loop.export import render_inspect_text, summarize_trial

    acts = [Event(i, "action", {"action_id": f"a{i}", "name": "order", "payload": {"kind": k}},
                  seat="seat_0").to_dict() for i, k in enumerate(("pass", "pass", "bid"))]
    view = {"trial_id": "t", "result": None, "events": acts, "calls": {}, "stdout": {}}
    text = "\n".join(render_inspect_text([view], "seat:seat_0", summary=True, color=False))
    assert "seat_0: order×3 (pass×2) (bid×1)" in text
    assert summarize_trial(view)["actions"] == {
        "seat_0": {"order": 3, "order:pass": 2, "order:bid": 1}}


# ------------------------------------------------------------------ 4. stdout.log digest

STREAM = [
    {"type": "system", "subtype": "init"},
    {"type": "assistant", "message": {"id": "m1", "content": [
        {"type": "tool_use", "id": "t1", "name": "mcp__loop__await_turn",
         "input": {"cursor": 0}}]}},
    {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "{\"status\": \"ready\"}"}]}},
    {"type": "assistant", "message": {"id": "m2", "content": [
        {"type": "thinking", "thinking": "hmm"}]}},
    {"type": "assistant", "message": {"id": "m2", "content": [
        {"type": "text", "text": f"bidding {PWN}"},
        {"type": "tool_use", "id": "t2", "name": "mcp__loop__give", "input": {"amount": 1}}]}},
    {"type": "result", "subtype": "success", "num_turns": 2, "total_cost_usd": 0.0123,
     "duration_ms": 4200, "stop_reason": "end_turn",
     "usage": {"input_tokens": 9, "cache_read_input_tokens": 38553, "output_tokens": 1399}},
]


def test_stream_digest_counts_real_turns_tools_tokens_and_cost() -> None:
    from loop.export import stream_digest

    d = stream_digest([json.dumps(o) for o in STREAM] + ["plain tail"])
    assert (d["turns"], d["tool_calls"], d["thoughts"], d["messages"]) == (2, 2, 1, 1)
    assert d["tools"] == {"await_turn": 1, "give": 1} and d["cost_usd"] == 0.0123
    assert (d["cache_read_tokens"], d["stop"], d["stop_reason"]) == (38553, "success", "end_turn")
    assert d["last"] == f"bidding {PWN}"
    assert stream_digest(["just", "a plain log"]) == {"lines": 2, "turns": 0, "tool_calls": 0,
                                                     "thoughts": 0, "messages": 0,
                                                     "last": "a plain log"}


def test_loop_inspect_digests_a_seats_stdout_log_only_through_its_lens(tmp_path: Path) -> None:
    run = _loop(tmp_path, "run", str(PHASED), "-s", "2@policy:random", "--set", "ticks=2",
                "--quiet")
    assert run.returncode == 0, run.stderr
    trial = next((tmp_path / "runs").glob("*/trial-000"))
    (trial / "seats" / "a" / "stdout.log").write_text(
        "\n".join(json.dumps(o) for o in STREAM) + "\n", encoding="utf-8")
    own = _loop(tmp_path, "inspect", "latest", "--lens", "seat:a").stdout
    assert "a agent: 2 turns · 2 tool calls (await_turn×1, give×1) · 1 thoughts" in own
    assert "9 input · 38.6k cache-read · 1.4k output · $0.0123 · 4.2s" in own
    assert "stop: success" in own and f"last: bidding {PWN}" in own
    assert "agent:" in _loop(tmp_path, "inspect", "latest", "--lens", "seat:a", "--summary").stdout
    for lens in ("public", "seat:b"):
        assert "agent:" not in _loop(tmp_path, "inspect", "latest", "--lens", lens).stdout
    summ = json.loads(_loop(tmp_path, "inspect", "latest", "--lens", "seat:a", "--summary",
                            "--json").stdout)
    (t0,) = summ["trials"]
    assert t0["agent"]["a"]["turns"] == 2 and t0["agent"]["a"]["cost_usd"] == 0.0123
    assert t0["calls"] == {} and set(t0["actions"]) == {"a"}
    pub = json.loads(_loop(tmp_path, "inspect", "latest", "--summary", "--json").stdout)
    assert pub["trials"][0]["agent"] == {}


# ------------------------------------------------------------------ 5. HTML invariants


def test_viewer_template_is_offline_and_never_parses_html() -> None:
    from loop.store import bundled_text

    page = bundled_text("viewer.html", "src/loop/viewer.html")
    for banned in ("http", "src=", "<link", "innerHTML", "outerHTML", "insertAdjacentHTML",
                   "document.write", "eval", "new Function", "<iframe"):
        assert banned not in page, banned
    assert page.count('<script type="application/json" id="loop-data">') == 1
    assert page.count("<script") == 2 and "__LOOP_DATA__" in page


def test_public_page_embeds_no_sidecars_and_seat_page_only_its_own(tmp_path: Path) -> None:
    from loop.export import render_html

    trial = _seal(tmp_path / "job", [Event(0, "tick", {"tick": 0})])
    for seat in ("a", "b"):
        (trial / "seats" / seat).mkdir(parents=True)
        (trial / "seats" / seat / "stdout.log").write_text(f"{seat.upper()}-LOG-CANARY\n")
    pub = render_html(tmp_path / "job")
    assert "sidecars" not in _page_data(pub)["trials"][0] and "LOG-CANARY" not in pub
    own = _page_data(render_html(tmp_path / "job", "seat:a"))["trials"][0]["sidecars"]
    assert own == {"stdout.log": ["A-LOG-CANARY"]}


VIEWER_JS = """
SEATS = ["seat_0", "seat_1"];
const out = {
  actors: [actorOf({seat: null, data: {seat: "seat_1"}}), actorOf({seat: null, data: {by: "x"}}),
           actorOf({seat: "seat_0", data: {seat: "seat_1"}}), actorOf({seat: null, data: {}})],
  brief: fmtVal({fields: {a: 1}, roles: {s0: "t", s1: "t", s2: "t"}}),
  uniform: fmtVal({s0: "t", s1: "t", s2: "t"}),
  pct: fmtVal(60, "p_yes_pct"),
  shapes: [shapeOf({hearts: ["seat_1", 15]}), shapeOf({seat_0: 1, seat_1: -2}),
           shapeOf({seat_0: {c: 1}, seat_1: {c: 2}}), shapeOf({x: 1})],
  same: sameState({bids: {a: 1}, tick_in_round: 0}, {bids: {a: 1}, tick_in_round: 3}),
};
console.log(JSON.stringify(out));
"""


def test_viewer_models_resolve_actors_shapes_and_snapshots_in_node() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    from loop.store import bundled_text

    page = bundled_text("viewer.html", "src/loop/viewer.html")
    start, end = page.index("const PALETTE"), page.index("// ---------------------------------"
                                                         "--------------------------------- small")
    pure = re.sub(r"const (trialSel|tl) = .*\n", "", page[start:end])  # DOM lookups only
    script = "const D = {lens: 'public'};\n" + pure + VIEWER_JS
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["actors"] == ["seat_1", "x", "seat_0", "system"]
    assert out["uniform"] == "3 × t" and out["pct"] == "60%"
    assert out["shapes"] == ["book", "seatmap", "matrix", None] and out["same"] is True
