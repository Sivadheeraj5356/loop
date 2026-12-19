"""Regression tests for v0.2.12 live multi-config playtest & log-audit fixes."""
from __future__ import annotations

import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from loop import load_contract
from loop.cli import _human_seat
from loop.core import ActionAck, ActionSpec, Event, ObsBatch, Trial, random_seat, redact, run_trial
from loop.llm import make_llm_seat

ROOT = Path(__file__).resolve().parents[1]
LOOP_BIN = Path(sys.executable).parent / "loop"


def _loop(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(LOOP_BIN), *args], cwd=cwd, text=True, capture_output=True,
                          check=False)


# ---------------------------------------------------------- 1. Mafia: privacy + rules + SeatId


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [6, 9])
async def test_mafia_night_tick_never_leaks_power_roles_to_public_or_seat_lenses(n: int) -> None:
    """TurnContract seals partial-awaiting ticks as vis='kernel' so Mafia night roles never leak."""
    Mafia = load_contract(ROOT / "examples" / "mafia.py")
    events: list[Event] = []
    trial = Trial(f"m{n}", "mafia", {"seats": n, "max_days": 2, "max_debate_rounds": 2,
                                     "max_vote_rounds": 2}, seed=7, branch="main",
                  seats=tuple((f"seat_{i}", "policy:random") for i in range(n)))
    out = await run_trial(Mafia(), trial, {f"seat_{i}": random_seat for i in range(n)},
                          events.append)
    assert out.status == "completed"
    # Raw kernel log still records night ticks, with vis == "kernel"
    raw_ticks = [e for e in events if e.kind == "tick"]
    assert raw_ticks and raw_ticks[0].vis == "kernel"
    assert len(raw_ticks[0].data["awaiting"]) == 4  # 2 mafia + doctor + detective
    # Public lens and EVERY seat lens NEVER see a night tick revealing non-villagers
    for lens in ("public", *(f"seat:seat_{i}" for i in range(n))):
        seen_ticks = [e for e in redact(events, lens) if e.kind == "tick"]
        for tk in seen_ticks:
            assert tk.vis == "public"
            # Public ticks are only debate/vote where ALL living seats are awaited (never night 0)
            assert tk.data["tick"] != 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("seats", "days", "debate", "vote", "villagers", "maj"),
    [(6, 3, 2, 2, 2, "4 of 6"), (9, 2, 5, 1, 5, "5 of 9")],
)
async def test_mafia_dynamic_rules_and_trial_static_seat_enum(
    seats: int, days: int, debate: int, vote: int, villagers: int, maj: str,
) -> None:
    Mafia = load_contract(ROOT / "examples" / "mafia.py")
    env = Mafia()
    events: list[Event] = []
    trial = Trial("m-dyn", "mafia", {"seats": seats, "max_days": days,
                                     "max_debate_rounds": debate, "max_vote_rounds": vote},
                  seed=3, branch="main",
                  seats=tuple((f"seat_{i}", "policy:random") for i in range(seats)))
    out = await run_trial(env, trial, {f"seat_{i}": random_seat for i in range(seats)},
                          events.append)
    assert out.status == "completed"
    rules = next(e.data["rules"] for e in events if e.kind == "table.open")
    assert f"{seats} players" in rules and f"{villagers} Villagers" in rules
    assert maj in rules and f"{debate} round(s)" in rules
    assert f"{vote} ballot(s)" in rules and f"{days} day(s)" in rules
    if seats != 7:
        assert "7 players" not in rules and "3 Villagers" not in rules and "4 of 7" not in rules
    # Trial-static catalog/action_specs never advertise nonexistent seats
    expected_seats = [f"seat_{i}" for i in range(seats)]
    for spec in env.catalog():
        props = spec.json_schema["properties"]
        if "target" in props:
            enum = props["target"]["enum"]
            if spec.name == "vote":
                assert enum == [*expected_seats, "abstain"]
            else:
                assert enum == expected_seats


# ---------------------------------------------------------- 2. Pandemic: cities, rules, legal, CLI


@pytest.mark.asyncio
async def test_pandemic_emits_cities_dynamic_rules_and_clear_legal_errors() -> None:
    Pandemic = load_contract(ROOT / "examples" / "pandemic.py")
    spec = importlib.util.spec_from_file_location("pan_v0212", ROOT / "examples" / "pandemic.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    events: list[Event] = []
    trial = Trial("p-hard", "pandemic", {
        "difficulty": "hard", "cube_supply": 10, "max_rounds": 3,
        "outbreak_limit": 4, "actions_per_round": 1,
    }, seed=5, branch="main", seats=tuple((s, "policy:random") for s in mod.SEATS))
    out = await run_trial(Pandemic(), trial, dict.fromkeys(mod.SEATS, random_seat), events.append)
    assert out.status == "completed"
    opened = next(e.data for e in events if e.kind == "pandemic.open")
    assert opened["cities"] == mod.CITIES
    assert opened["cities"]["seoul"] == "red" and opened["cities"]["atlanta"] == "blue"
    rules = opened["rules"]
    for fact in ("hard", "4 epidemics", "10-cube", "3 rounds", "4 outbreaks", "1 ticks",
                 "4 copies per city", "no card flights", "must match current city"):
        assert fact in rules, fact

    # Exact diagnostic legal() messages
    env = mod.Pandemic()
    st = mod.PandemicState(
        cubes={c: dict.fromkeys(mod.STRAINS, 0) for c in mod.CITIES},
        supply=dict.fromkeys(mod.STRAINS, 10),
        hands={"seat_0": ["paris"], "seat_1": ["atlanta", "new_york"], "seat_2": [], "seat_3": []},
        pos={"seat_0": "atlanta", "seat_1": "atlanta", "seat_2": "london", "seat_3": "atlanta"},
        cured=["blue"],
    )
    assert "already has a lab" in (env.legal(st, "seat_0", mod.Turn(kind="build_station")) or "")
    assert "already cured" in (env.legal(st, "seat_1", mod.Turn(kind="cure", strain="blue")) or "")
    assert "only researcher" in (env.legal(st, "seat_0", mod.Turn(
        kind="share", card="paris", to_seat="seat_1")) or "")
    assert "not in atlanta" in (env.legal(st, "seat_0", mod.Turn(
        kind="share", card="paris", to_seat="seat_2")) or "")
    assert "neighbors:" in (env.legal(st, "seat_0", mod.Turn(kind="travel", city="tokyo")) or "")


def test_pandemic_cli_template_accepts_all_five_params(tmp_path: Path) -> None:
    assert _loop(tmp_path, "init", "pan", "-t", "pandemic").returncode == 0
    proc = _loop(tmp_path, "run", "pan", "-s", "4@policy:random",
                 "--set", "max_rounds=3", "--set", "outbreak_limit=4",
                 "--set", "actions_per_round=1", "--set", "cube_supply=10",
                 "--set", "difficulty=hard", "--seed", "1", "--quiet")
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------- 3. Figgie: 5-seat rules + pass+say


@pytest.mark.asyncio
async def test_figgie_five_seat_rules_ticks_left_and_pass_with_say() -> None:
    Figgie = load_contract(ROOT / "examples" / "figgie.py")
    events: list[Event] = []

    async def talker(seat_id: str, port: Any, _rng: Any) -> None:
        cursor = 0
        while (obs := await port.observe(seat_id, cursor, 1.0)).status != "ended":
            cursor = obs.cursor
            if obs.action_token:
                msg = "Anyone selling spades?" if seat_id == "seat_0" else ""
                await port.act(seat_id, obs.action_token, "order", {"kind": "pass", "say": msg})

    seats = tuple((f"seat_{i}", "py:talker") for i in range(5))
    trial = Trial("f5", "figgie", {"seats": 5, "rounds": 1, "ticks": 4}, seed=9, branch="main",
                  seats=seats)
    out = await run_trial(Figgie(), trial, {s: talker for s, _ in seats}, events.append)
    assert out.status == "completed"
    opened = next(e.data for e in events if e.kind == "table.open")
    assert opened["cards_each"] == 8
    for fact in ("5 seats", "8 cards each", "$40 ante", "$310 starting cash", "1 round(s) of 4",
                 "8 cards in 4/12 decks"):
        assert fact in opened["rules"], fact
    books = [e.data for e in events if e.kind == "book"]
    assert [b["ticks_left"] for b in books] == [3, 2, 1, 0]
    assert all(b["ticks"] == 4 for b in books)
    talks = [e for e in events if e.kind == "talk"]
    assert len(talks) == 4 and all(
        t.vis == "public" and t.seat == "seat_0" and t.data["say"] == "Anyone selling spades?"
        for t in talks)


# ---------------------------------------------------------- 4. Pit: rules + stale counters cleared


@pytest.mark.asyncio
async def test_pit_dynamic_rules_and_stale_counters_cleared_on_cancel_and_reshout() -> None:
    Pit = load_contract(ROOT / "examples" / "pit.py")
    env = Pit()
    events: list[Event] = []
    trial = Trial("pit3", "pit", {"seats": 3, "max_actions": 10, "duration_s": 45.0},
                  seed=4, branch="main",
                  seats=tuple((f"seat_{i}", "policy:random") for i in range(3)))
    out = await run_trial(env, trial, {f"seat_{i}": random_seat for i in range(3)}, events.append)
    assert out.status == "completed"
    opened = next(e.data for e in events if e.kind == "floor.open")
    assert opened["seats"] == 3 and opened["commodities"] == ["wheat", "corn", "oats"]
    for fact in ("3 traders", "wheat, corn, oats", "10 actions", "45s"):
        assert fact in opened["rules"], fact
    assert "barley" not in opened["rules"] and "rye" not in opened["rules"]

    # Stale incoming counters must clear when the target cancels OR replaces their shout
    st = env.State(hands={"seat_0": {"wheat": 5, "corn": 4, "oats": 0},
                          "seat_1": {"wheat": 2, "corn": 3, "oats": 4},
                          "seat_2": {"wheat": 2, "corn": 2, "oats": 5}})
    def noop(*_a: Any, **_kw: Any) -> None:
        return None
    _, Shout = env._tools["shout"]
    _, Counter = env._tools["counter"]
    _, Cancel = env._tools["cancel"]
    env.on_action(st, "seat_0", Shout(count=4, commodity="wheat"), random.Random(0), noop)
    env.on_action(st, "seat_1", Counter(target_seat="seat_0", count=3, commodity="oats"),
                  random.Random(0), noop)
    assert "seat_1" in st.counters
    # Re-shouting clears incoming counters targeting seat_0
    env.on_action(st, "seat_0", Shout(count=2, commodity="corn"), random.Random(0), noop)
    assert "seat_1" not in st.counters
    # Cancelling also clears incoming counters targeting seat_0
    env.on_action(st, "seat_1", Counter(target_seat="seat_0", count=1, commodity="oats"),
                  random.Random(0), noop)
    assert "seat_1" in st.counters
    env.on_action(st, "seat_0", Cancel(), random.Random(0), noop)
    assert "seat_1" not in st.counters


# ---------------------------------------------------------- 5. _human_seat + llm.py live drain


@pytest.mark.asyncio
async def test_human_seat_refreshes_specs_across_phases(monkeypatch: pytest.MonkeyPatch) -> None:
    """A human seat starting with 0 tools on Night 1 receives Speak on Day 1."""
    speak_spec = ActionSpec("speak", "Speak publicly.", {
        "type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]})
    acted: list[tuple[str, dict[str, Any]]] = []

    class PhasedPort:
        phase = 0

        def action_specs(self, _seat_id: str) -> tuple[ActionSpec, ...]:
            return () if self.phase == 0 else (speak_spec,)

        async def observe(self, _seat_id: str, cursor: int, _t: float = 0.0) -> ObsBatch:
            if self.phase == 0:
                self.phase = 1
                return ObsBatch("waiting", 1, None, (Event(0, "night", {}),))
            if self.phase == 1:
                return ObsBatch("ready", 2, "tok:1", (Event(1, "dawn", {}),))
            return ObsBatch("ended", 2, None, ())

        async def act(self, _s: str, _t: str, name: str, payload: dict[str, Any]) -> ActionAck:
            acted.append((name, payload))
            self.phase = 2
            return ActionAck("accepted")

    async def fake_readline() -> str:
        return '{"msg": "hi"}'

    monkeypatch.setattr("loop.cli._readline", fake_readline)
    await _human_seat("seat_0", PhasedPort(), random.Random(0))
    assert acted == [("speak", {"msg": "hi"})]


@pytest.mark.asyncio
async def test_llm_seat_drains_live_events_and_new_tools_after_rejection(tmp_path: Path) -> None:
    """On a LiveContract, a rejected action drains concurrent floor events + offers new tools."""
    shout_spec = ActionSpec("shout", "Shout cards.", {
        "type": "object", "properties": {"c": {"type": "string"}}, "required": ["c"]})
    corner_spec = ActionSpec("corner", "Ring bell.", {
        "type": "object", "properties": {"c": {"type": "string"}}, "required": ["c"]})

    class LivePort:
        def __init__(self) -> None:
            self.events = [Event(0, "hand", {"oats": 7, "wheat": 2}, vis=("seat_0",))]
            self.corner_ready = False
            self.done = False
            self.acts: list[tuple[str, dict[str, Any]]] = []

        def action_specs(self, _seat_id: str) -> tuple[ActionSpec, ...]:
            return (shout_spec, corner_spec) if self.corner_ready else (shout_spec,)

        async def observe(self, _seat_id: str, cursor: int, _t: float = 0.0) -> ObsBatch:
            if self.done:
                return ObsBatch("ended", len(self.events), None, ())
            return ObsBatch("ready", len(self.events), "seat_0:1",
                            tuple(self.events[cursor:]), 30.0)

        async def act(self, _s: str, _t: str, name: str, payload: dict[str, Any]) -> ActionAck:
            self.acts.append((name, payload))
            if name == "shout":
                # Floor traded while model was thinking: seat_0 now holds 9 oats!
                self.corner_ready = True
                self.events.append(Event(1, "hand.update", {"oats": 9, "wheat": 0},
                                         vis=("seat_0",)))
                return ActionAck("rejected", "illegal_action", "you hold 0 wheat")
            self.done = True
            return ActionAck("accepted")

    sent: list[dict[str, Any]] = []
    replies = [
        {"content": [{"type": "tool_use", "id": "u1", "name": "shout", "input": {"c": "wheat"}}],
         "stop_reason": "tool_use"},
        {"content": [{"type": "tool_use", "id": "u2", "name": "corner", "input": {"c": "oats"}}],
         "stop_reason": "tool_use"},
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(json.loads(req.content))
        return httpx.Response(200, json=replies[len(sent) - 1])

    port = LivePort()
    runner = make_llm_seat("anthropic/claude-test", trial_dir=tmp_path,
                           transport=httpx.MockTransport(handler), api_key="k")
    await runner("seat_0", port, random.Random(0))
    assert port.acts == [("shout", {"c": "wheat"}), ("corner", {"c": "oats"})]
    # Second request received the drained hand.update event AND the newly unlocked corner tool!
    assert {t["name"] for t in sent[1]["tools"]} == {"shout", "corner"}
    assert "hand.update" in json.dumps(sent[1]["messages"])
