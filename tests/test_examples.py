"""Tests for starter contracts `sabotage` (Many vs Many) and `outpost` (Many vs World) + init -t."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from loop.core import Trial, random_seat, redact, run_trial

ROOT = Path(__file__).resolve().parents[1]
SABOTAGE = ROOT / "examples" / "sabotage.py"
OUTPOST = ROOT / "examples" / "outpost.py"
LOOP = Path(sys.executable).parent / "loop"


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


async def test_sabotage_many_vs_many_privacy_lenses_dms_and_pause_resume() -> None:
    mod = _load(SABOTAGE, "sabotage_test")
    events: list[Any] = []
    saved: list[dict[str, Any]] = []
    trial = Trial(
        "s1", "sabotage", {}, 7, "main",
        tuple((f"seat_{i}", "policy:random") for i in range(5)),
    )
    paused = await run_trial(
        mod.Sabotage(), trial, {f"seat_{i}": random_seat for i in range(5)},
        events.append, stop_at=("tick", 3), on_pause=saved.append,
    )
    assert paused.status == "paused" and saved
    sabs = set(saved[0]["state"]["saboteurs"])
    assert len(sabs) == 2

    # Strict lens check: public never sees secret team assignments, Saboteur DMs, or kernel audits
    pub = redact(events, "public")
    assert not any(e.kind in ("private.team", "dm", "nature.teams", "mission.audit") for e in pub)
    loyalist = next(s for s in mod.SEATS if s not in sabs)
    loy_view = redact(events, f"seat:{loyalist}")
    assert not any(e.kind in ("dm", "nature.teams", "mission.audit") for e in loy_view)
    assert [e.data["team"] for e in loy_view if e.kind == "private.team"] == ["loyalist"]

    sab_seat = next(iter(sabs))
    sab_view = redact(events, f"seat:{sab_seat}")
    team_ev = next(e.data for e in sab_view if e.kind == "private.team")
    assert team_ev["team"] == "saboteur" and team_ev["ally"] in (sabs - {sab_seat})

    # Resume to completion
    resumed_events: list[Any] = []
    done = await run_trial(
        mod.Sabotage(), trial, {f"seat_{i}": random_seat for i in range(5)},
        resumed_events.append, initial_state=saved[0],
    )
    assert done.status == "completed"
    assert done.metrics["loyalists_won"] + done.metrics["saboteurs_won"] == 1.0
    assert sum(done.metrics[f"won_{s}"] for s in mod.SEATS) in (2.0, 3.0)


def test_sabotage_loyalists_cannot_play_sabotage_and_5_rejects_hands_win_to_saboteurs() -> None:
    mod = _load(SABOTAGE, "sabotage_rules_test")
    env = mod.Sabotage()
    env.board = mod.PublicBoard("free")
    env.dms = mod.PrivateDMs({"seat_0": ["seat_1"], "seat_1": ["seat_0"]})
    st = mod.SabotageState(
        saboteurs=["seat_0", "seat_1"], phase="execute", proposed_team=["seat_0", "seat_2"],
    )
    assert env.legal(st, "seat_2", mod.Execute(sabotage=True)) is not None  # loyalist blocked
    assert env.legal(st, "seat_0", mod.Execute(sabotage=True)) is None  # saboteur allowed

    # 5th consecutive rejection hands victory to saboteurs
    st2 = mod.SabotageState(
        saboteurs=["seat_0", "seat_1"], phase="vote", proposed_team=["seat_0", "seat_2"],
        reject_streak=4,
    )
    votes = {s: mod.Vote(approve=False, message="", ally_whisper="") for s in mod.SEATS}
    out = env.step(st2, votes, None, lambda *a, **k: None)
    assert out is not None and out.metrics["saboteurs_won"] == 1.0


async def _coordinated_crew_seat(seat_id: str, port: Any, _rng: Any) -> None:
    """Cooperating officer: shares sensor intel on PublicBoard, then coordinates repairs."""
    cursor = 0
    my_sensor: dict[str, Any] = {}
    cycle_intel: dict[str, dict[str, Any]] = {}
    phase = "brief"
    depot = 8
    while True:
        obs = await port.observe(seat_id, cursor, 5.0)
        cursor = obs.cursor
        for ev in obs.events:
            if ev.kind == "private.sensor":
                my_sensor = ev.data
                cycle_intel = {my_sensor["sensor"]: my_sensor}
                phase = "brief"
            elif ev.kind == "board.post":
                parsed = json.loads(ev.data["content"])
                cycle_intel[parsed["sensor"]] = parsed
            elif ev.kind == "phase.act":
                phase = "act"
                depot = ev.data["depot_parts"]
        if obs.status == "ended":
            return
        if not obs.action_token:
            continue
        if phase == "brief":
            await port.act(seat_id, obs.action_token, "brief", {"message": json.dumps(my_sensor)})
        else:
            cascade = cycle_intel.get("ops", {}).get("cascade_system", "hull")
            sys_task = {"hull": "repair_hull", "oxygen": "fix_o2", "power": "boost_power"}
            if seat_id in ("seat_0", "seat_1"):
                task = sys_task[cascade]
            elif seat_id == "seat_3" and depot <= 4:
                task = "scavenge"
            else:
                others = [s for s in ("hull", "oxygen", "power") if s != cascade]
                worst = max(
                    others, key=lambda s: cycle_intel.get(s, {}).get(f"incoming_{s}_damage", 0)
                )
                task = sys_task[worst]
            await port.act(seat_id, obs.action_token, "crew_action", {"task": task})


async def test_outpost_many_vs_world_coordinated_crew_survives_and_sensors_stay_private() -> None:
    mod = _load(OUTPOST, "outpost_test")
    events: list[Any] = []
    trial = Trial(
        "o1", "outpost", {"cycles": 6, "difficulty": "normal"}, 42, "main",
        tuple((f"seat_{i}", "py:coord") for i in range(4)),
    )
    out = await run_trial(
        mod.Outpost(), trial, {s: _coordinated_crew_seat for s in mod.SEATS}, events.append,
    )
    assert out.status == "completed"
    assert out.metrics["survived"] == 1.0 and out.metrics["cascades_contained"] == 6
    assert out.metrics["ledger_conserved"] == 1.0

    # Private sensors stay isolated per officer and never leak to public lens
    pub = redact(events, "public")
    assert not any(e.kind in ("private.sensor", "world.audit") for e in pub)
    s0 = redact(events, "seat:seat_0")
    assert all(e.seat == "seat_0" for e in s0 if e.kind == "private.sensor")
    assert all(e.data["sensor"] == "hull" for e in s0 if e.kind == "private.sensor")


async def test_outpost_pause_resume_and_random_runs_cleanly() -> None:
    mod = _load(OUTPOST, "outpost_resume_test")
    saved: list[dict[str, Any]] = []
    trial = Trial(
        "o2", "outpost", {"cycles": 4}, 5, "main",
        tuple((f"seat_{i}", "policy:random") for i in range(4)),
    )
    paused = await run_trial(
        mod.Outpost(), trial, {s: random_seat for s in mod.SEATS},
        stop_at=("tick", 2), on_pause=saved.append,
    )
    assert paused.status == "paused" and saved
    resumed = await run_trial(
        mod.Outpost(), trial, {s: random_seat for s in mod.SEATS}, initial_state=saved[0],
    )
    assert resumed.status == "completed" and resumed.metrics["ledger_conserved"] == 1.0


def test_cli_init_scaffolds_and_runs_all_three_templates(tmp_path: Path) -> None:
    for tpl, seats in (("figgie", 4), ("sabotage", 5), ("outpost", 4)):
        proc = subprocess.run(
            [str(LOOP), "init", "-t", tpl],
            cwd=tmp_path, capture_output=True, text=True, check=True,
        )
        assert f"-s {seats}@policy:random" in proc.stdout
        assert (tmp_path / tpl / "contract.py").is_file()
        assert (tmp_path / tpl / "contract.toml").is_file()
        run = subprocess.run(
            [str(LOOP), "run", str(tmp_path / tpl), "-s", f"{seats}@policy:random",
             "--seed", "1", "--quiet"],
            cwd=tmp_path, capture_output=True, text=True, check=True,
        )
        assert run.returncode == 0
    bad = subprocess.run([str(LOOP), "init", "-t", "unknown"], cwd=tmp_path, capture_output=True)
    assert bad.returncode == 2
