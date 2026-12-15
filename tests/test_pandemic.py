"""Tests for the `pandemic` starter contract: rules, powers, privacy, pause/resume, and lint."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from loop.core import Trial, random_seat, redact, run_trial
from loop.kit import PublicBoard

LOOP_ROOT = Path(__file__).resolve().parents[1]
CONTRACT = LOOP_ROOT / "examples" / "pandemic.py"
BIN = Path(sys.executable).parent
METRICS = {"team_won", "cures_found", "outbreaks", "total_cubes", "epidemics_triggered",
           "stations_built", "cards_shared", "rounds_played", "actions_taken", "cubes_treated"}


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("pandemic_contract", CONTRACT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cg = _load()


def _trial(seed: int = 7, branch: str = "main", **params: Any) -> Trial:
    return Trial("c1", "pandemic", params, seed, branch,
                 tuple((s, "policy:random") for s in cg.SEATS))


def _blank(**kw: Any) -> Any:
    """An empty world: no cubes, empty hands, everyone at the atlanta lab."""
    return cg.PandemicState(
        cubes={c: dict.fromkeys(cg.STRAINS, 0) for c in cg.CITIES},
        supply=dict.fromkeys(cg.STRAINS, 12), hands={s: [] for s in cg.SEATS}, **kw)


class Log:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, kind: str, data: dict[str, Any], **_: Any) -> None:
        self.events.append((kind, data))

    def kinds(self, kind: str) -> list[dict[str, Any]]:
        return [d for k, d in self.events if k == kind]


def _env() -> Any:
    env = cg.Pandemic()
    env.board = PublicBoard("free")
    return env


def T(**kw: Any) -> Any:  # short constructor for readable test moves
    return cg.Turn(**kw)


async def _play(env: Any, trial: Trial, runner: Any = random_seat, **kw: Any) -> Any:
    events: list[Any] = []
    out = await asyncio.wait_for(run_trial(env, trial, dict.fromkeys(cg.SEATS, runner),
                                           events.append, **kw), 60)
    return out, events


# ---------------------------------------------------------------- full random play
@pytest.mark.asyncio
@pytest.mark.parametrize("difficulty", ["normal", "hard"])
async def test_full_random_play_completes_with_consistent_metrics(difficulty: str) -> None:
    for seed in range(8):
        env = cg.Pandemic()
        out, events = await _play(env, _trial(seed, difficulty=difficulty))
        assert out.status == "completed", out.reason
        assert set(out.metrics) == METRICS
        assert out.metrics["team_won"] in (0.0, 1.0) and 0 <= out.metrics["cures_found"] <= 3
        assert out.metrics["outbreaks"] == env.state.stats["outbreaks"]
        board = sum(sum(s.values()) for s in env.state.cubes.values())
        assert out.metrics["total_cubes"] == board
        assert board + sum(env.state.supply.values()) == 3 * 12  # cubes are conserved
        assert all(0 <= n <= 3 for s in env.state.cubes.values() for n in s.values())
        assert events[-1].kind == "game.over" or any(e.kind == "game.over" for e in events)


def test_setup_deals_two_cards_each_seeds_nine_cities_and_shuffles_in_epidemics() -> None:
    class Ctx:
        trial = _trial(3, difficulty="hard")

        def rng(self, *key: Any) -> random.Random:
            return random.Random(str(key))
    state = cg.Pandemic().setup(Ctx())
    assert all(len(h) == 2 for h in state.hands.values())
    assert state.decks["player"].count(cg.EPIDEMIC) == 4
    assert len(state.decks["player"]) == 48 - 8 + 4
    seeded = sorted(n for s in state.cubes.values() for n in s.values() if n)
    assert seeded == [1] * 3 + [2] * 3 + [3] * 3
    assert len(state.decks["discard"]) == 9 and len(state.decks["infect"]) == 3


def test_bad_params_are_refused() -> None:
    class Ctx:
        def __init__(self, **p: Any) -> None:
            self.trial = _trial(**p)

        def rng(self, *key: Any) -> random.Random:
            return random.Random(0)
    for bad in ({"max_rounds": 0}, {"cube_supply": True}, {"difficulty": "brutal"}):
        with pytest.raises(ValueError):
            cg.Pandemic().setup(Ctx(**bad))


# ---------------------------------------------------------------- outbreaks
def test_chain_reaction_spreads_once_per_city_and_never_bounces_back() -> None:
    state, log = _blank(), Log()
    state.cubes["miami"]["yellow"] = state.cubes["mexico_city"]["yellow"] = 3  # linked pair
    cg.infect(state, "miami", "yellow", 1, log)
    assert [e["city"] for e in log.kinds("outbreak")] == ["miami", "mexico_city"]
    assert state.stats["outbreaks"] == 2
    assert state.cubes["miami"]["yellow"] == 3  # mexico_city's spill back into miami is ignored
    assert state.cubes["lima"]["yellow"] == 1  # miami's other neighbour
    for nb in ("sao_paulo", "atlanta", "new_york"):  # mexico_city's other neighbours
        assert state.cubes[nb]["yellow"] == 1
    assert state.supply["yellow"] == 12 - 4  # only the 4 spilled cubes came from the supply


def test_full_board_chain_terminates_with_one_outbreak_per_city() -> None:
    state, log = _blank(), Log()
    for c in cg.CITIES:
        state.cubes[c]["red"] = 3
    cg.infect(state, "london", "red", 1, log)  # the map is full of cycles
    assert state.stats["outbreaks"] == len(cg.CITIES)
    assert sorted(e["city"] for e in log.kinds("outbreak")) == sorted(cg.CITIES)


def test_epidemic_infects_bottom_card_with_three_and_restacks_discards_on_top() -> None:
    state, log, env = _blank(), Log(), _env()
    state.decks = {"player": [cg.EPIDEMIC], "infect": ["miami", "tokyo", "new_york"],
                   "discard": ["london", "paris"]}
    env._draw(state, "seat_0", random.Random(1), log)
    assert state.cubes["new_york"]["blue"] == 3 and state.stats["epidemics_triggered"] == 1
    assert state.rate == 2 and state.decks["discard"] == []
    assert sorted(state.decks["infect"][:3]) == ["london", "new_york", "paris"]
    assert state.decks["infect"][3:] == ["miami", "tokyo"]
    state.stats["epidemics_triggered"] = 2
    assert state.rate == 3


# ---------------------------------------------------------------- specialist powers
def test_sanitizer_treat_clears_all_cubes_while_others_remove_one() -> None:
    env, log = _env(), Log()
    state = _blank()
    state.cubes["atlanta"]["blue"] = 3
    env.apply(state, "seat_1", T(kind="treat", strain="blue"), log)
    assert state.cubes["atlanta"]["blue"] == 2
    env.apply(state, "seat_0", T(kind="treat", strain="blue"), log)
    assert state.cubes["atlanta"]["blue"] == 0
    assert state.stats["cubes_treated"] == 3 and state.supply["blue"] == 15


def test_cured_strain_is_cleared_fully_and_sanitizer_auto_clears_on_arrival() -> None:
    env, log = _env(), Log()
    state = _blank(cured=["yellow"])
    state.cubes["atlanta"]["yellow"] = 3
    env.apply(state, "seat_2", T(kind="treat", strain="yellow"), log)  # cured: anyone clears all
    assert state.cubes["atlanta"]["yellow"] == 0
    state.cubes["mexico_city"]["yellow"] = 2
    env.apply(state, "seat_0", T(kind="travel", city="mexico_city"), log)
    assert state.cubes["mexico_city"]["yellow"] == 0 and log.kinds("auto.clear")


def test_virologist_cures_with_three_cards_others_need_four() -> None:
    env, log = _env(), Log()
    state = _blank()
    three = ["miami", "mexico_city", "lima"]
    state.hands["seat_1"] = [*three, "new_york"]
    state.hands["seat_2"] = list(three)
    assert env.legal(state, "seat_1", T(kind="cure", strain="yellow")) is None
    assert env.legal(state, "seat_2", T(kind="cure", strain="yellow"))
    state.hands["seat_2"].append("sao_paulo")
    assert env.legal(state, "seat_2", T(kind="cure", strain="yellow")) is None
    env.apply(state, "seat_1", T(kind="cure", strain="yellow"), log)
    assert state.cured == ["yellow"] and state.hands["seat_1"] == ["new_york"]
    assert env.legal(state, "seat_2", T(kind="cure", strain="yellow"))  # already cured
    state.pos["seat_2"] = "mexico_city"  # no lab in mexico_city
    assert env.legal(state, "seat_2", T(kind="cure", strain="blue"))


def test_courier_shares_any_card_others_only_the_current_city() -> None:
    env, log = _env(), Log()
    state = _blank()
    state.hands["seat_2"] = ["tokyo"]
    state.hands["seat_0"] = ["tokyo", "atlanta"]
    assert env.legal(state, "seat_2", T(kind="share", card="tokyo", to_seat="seat_3")) is None
    assert env.legal(state, "seat_0", T(kind="share", card="tokyo", to_seat="seat_3"))
    assert env.legal(state, "seat_0", T(kind="share", card="atlanta", to_seat="seat_3")) is None
    assert env.legal(state, "seat_0", T(kind="share", card="atlanta", to_seat="seat_0"))
    state.pos["seat_3"] = "mexico_city"
    assert env.legal(state, "seat_2", T(kind="share", card="tokyo", to_seat="seat_3"))
    env.apply(state, "seat_2", T(kind="share", card="tokyo", to_seat="seat_1"), log)
    assert state.hands["seat_1"] == ["tokyo"] and state.stats["cards_shared"] == 1


def test_pilot_flies_to_any_teammate_others_follow_links_and_labs() -> None:
    env = _env()
    state = _blank()
    state.pos["seat_0"] = "sydney"  # not linked to atlanta, no lab there
    move = T(kind="travel", city="sydney")
    assert env.legal(state, "seat_3", move) is None
    assert env.legal(state, "seat_1", move)
    assert env.legal(state, "seat_1", T(kind="travel", city="london")) is None  # linked
    state.labs.append("bangkok")
    assert env.legal(state, "seat_1", T(kind="travel", city="bangkok")) is None  # lab shuttle


def test_build_station_spends_the_matching_city_card() -> None:
    env, log = _env(), Log()
    state = _blank()
    state.pos["seat_1"] = "tokyo"
    assert env.legal(state, "seat_1", T(kind="build_station"))
    state.hands["seat_1"] = ["tokyo"]
    env.apply(state, "seat_1", T(kind="build_station"), log)
    assert "tokyo" in state.labs and state.hands["seat_1"] == []
    assert state.stats["stations_built"] == 1


def test_hand_limit_discards_the_oldest_card() -> None:
    env, log = _env(), Log()
    state = _blank()
    state.hands["seat_1"] = list(cg.CITIES)[:7]
    state.hands["seat_2"] = ["atlanta"]
    env.apply(state, "seat_2", T(kind="share", card="atlanta", to_seat="seat_1"), log)
    assert len(state.hands["seat_1"]) == 7 and state.hands["seat_1"][-1] == "atlanta"
    assert log.kinds("discard") == [{"seat": "seat_1", "card": "miami"}]


# ---------------------------------------------------------------- privacy
@pytest.mark.asyncio
async def test_redact_keeps_hands_private_and_deck_audit_out_of_every_lens() -> None:
    env = cg.Pandemic()
    out, events = await _play(env, _trial(11))
    assert out.status == "completed"
    secret = {"private.hand", "world.audit"}
    pub = redact(events, "public")
    assert pub and not any(e.kind in secret for e in pub)
    assert "\"hand\"" not in json.dumps([e.data for e in pub])
    for seat in cg.SEATS:
        lens = redact(events, f"seat:{seat}")
        hands = [e for e in lens if e.kind == "private.hand"]
        assert hands and all(e.vis == (seat,) for e in hands)
        assert not any(e.kind == "world.audit" for e in lens)
    raw_hands = {e.vis for e in events if e.kind == "private.hand"}
    assert raw_hands == {(s,) for s in cg.SEATS}


# ---------------------------------------------------------------- win / loss
def test_team_wins_the_moment_the_last_strain_is_cured() -> None:
    env, log = _env(), Log()
    state = _blank(cured=["yellow", "blue"])
    state.hands["seat_1"] = ["tokyo", "seoul", "sydney"]
    moves = {s: T() for s in cg.SEATS} | {"seat_1": T(kind="cure", strain="red")}
    out = env.step(state, moves, random.Random(0), log)
    assert out is not None and out.metrics["team_won"] == 1.0 and out.metrics["cures_found"] == 3
    assert log.kinds("game.over")[0]["reason"] == "all strains cured"


def test_outbreak_limit_loses_at_round_end() -> None:
    env, log = _env(), Log()
    state = _blank(tick=1)  # last tick of round 1 (actions_per_round = 2)
    state.stats["outbreaks"] = 5
    state.cubes["miami"]["yellow"] = 3
    state.decks = {"player": ["new_york"] * 4, "infect": ["miami", "tokyo"], "discard": []}
    out = env.step(state, {s: T() for s in cg.SEATS}, random.Random(0), log)
    assert out is not None and out.metrics["team_won"] == 0.0 and out.metrics["outbreaks"] >= 6
    assert log.kinds("game.over")[0]["reason"] == "outbreak limit reached"


def test_cube_shortage_empty_deck_and_round_limit_each_lose() -> None:
    env = _env()
    state = _blank(tick=1)
    state.supply["red"] = 0
    state.decks = {"player": ["new_york"] * 4, "infect": ["tokyo", "miami"], "discard": []}
    out = env.step(state, {s: T() for s in cg.SEATS}, random.Random(0), Log())
    assert out and out.metrics["team_won"] == 0.0 and state.lost == "a strain ran out of cubes"
    state = _blank(tick=1)
    state.decks = {"player": ["new_york"] * 3, "infect": ["tokyo", "miami"], "discard": []}
    assert env.step(state, {s: T() for s in cg.SEATS}, random.Random(0), Log())
    assert state.lost == "player deck exhausted"
    state = _blank(tick=1, cfg={**cg.DEFAULTS, "max_rounds": 1})
    state.decks = {"player": ["new_york"] * 4, "infect": ["tokyo", "miami"], "discard": []}
    assert env.step(state, {s: T() for s in cg.SEATS}, random.Random(0), Log())
    assert state.lost == "round limit reached"
    state = _blank(tick=0)  # mid-round: nothing ends
    assert env.step(state, {s: T() for s in cg.SEATS}, random.Random(0), Log()) is None


# ---------------------------------------------------------------- pause / resume
async def _greedy(seat_id: str, port: Any, _rng: Any) -> None:
    """Deterministic bot: cure > treat > first reachable city > pass."""
    tries = ([{"kind": "cure", "strain": s} for s in cg.STRAINS]
             + [{"kind": "treat", "strain": s} for s in cg.STRAINS]
             + [{"kind": "travel", "city": c} for c in cg.CITIES] + [{"kind": "pass"}])
    cursor = 0
    while True:
        obs = await port.observe(seat_id, cursor, 5.0)
        cursor = obs.cursor
        if obs.status == "ended":
            return
        if obs.action_token:
            for move in tries:
                if (await port.act(seat_id, obs.action_token, "turn", move)).status == "accepted":
                    break


@pytest.mark.asyncio
async def test_stop_at_and_from_resume_match_an_uninterrupted_game() -> None:
    whole, _ = await _play(cg.Pandemic(), _trial(5), _greedy)
    assert whole.status == "completed"
    saved: list[dict[str, Any]] = []
    paused, _ = await _play(cg.Pandemic(), _trial(5), _greedy, stop_at=("tick", 3),
                            on_pause=saved.append)
    assert paused.status == "paused" and saved
    assert saved[0]["state"]["tick"] == 3 and "board" in saved[0]["helpers"]
    resumed, events = await _play(cg.Pandemic(), _trial(5), _greedy, initial_state=saved[0])
    assert resumed.status == "completed" and resumed.metrics == whole.metrics
    opened = next(e.data for e in events if e.kind == "pandemic.open")
    assert opened["round"] == 2 and opened["tick_in_round"] == 1


def test_cli_stop_at_and_from(tmp_path: Path) -> None:
    def loop(cwd: Path, *args: str) -> dict[str, Any]:
        cwd.mkdir()
        subprocess.run([str(BIN / "loop"), "run", str(CONTRACT), "-s", "4@policy:random",
                        "--quiet", *args], cwd=cwd, check=True, capture_output=True, text=True)
        (job,) = list((cwd / "runs").iterdir())
        return {"dir": job / "trial-000",
                **json.loads((job / "trial-000" / "result.json").read_text())}
    paused = loop(tmp_path / "a", "--seed", "4", "--stop-at", "tick=2")
    assert paused["status"] == "paused" and (paused["dir"] / "state.json").exists()
    resumed = loop(tmp_path / "b", "--from", str(paused["dir"]))
    assert resumed["status"] == "completed" and set(resumed["metrics"]) == METRICS


# ---------------------------------------------------------------- hygiene
def test_no_banned_words_and_size_budget() -> None:
    banned = "s" + "im"
    for path in (CONTRACT, Path(__file__)):
        assert banned not in path.read_text().lower(), path
    assert len(CONTRACT.read_text().splitlines()) <= 260


def test_ruff_clean_with_complexity_cap() -> None:
    config = (LOOP_ROOT / "pyproject.toml").read_text()
    assert "C90" in config and "max-complexity = 12" in config
    proc = subprocess.run(
        [str(BIN / "ruff"), "check", "--config", str(LOOP_ROOT / "pyproject.toml"),
         str(CONTRACT), str(Path(__file__))], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
