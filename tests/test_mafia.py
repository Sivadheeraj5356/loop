"""Tests for the `mafia` starter contract: rules, privacy lenses, pause/resume, and lint."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from loop.core import OBSERVE_SEC, Event, Trial, random_seat, redact, run_trial

LOOP_ROOT = Path(__file__).resolve().parents[1]
CONTRACT = LOOP_ROOT / "examples" / "mafia.py"
BIN = Path(sys.executable).parent
SECRET_KINDS = {"private.role", "investigation", "dm", "mafia.target", "night.audit",
                "nature.roles"}


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("mafia_contract", CONTRACT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mafia = _load()


def _trial(n: int = 7, seed: int = 7, branch: str = "main", **params: Any) -> Trial:
    return Trial("m1", "mafia", {"seats": n, **params}, seed, branch,
                 tuple((f"seat_{i}", "policy:random") for i in range(n)))


def _runners(n: int, seat: Any = random_seat) -> dict[str, Any]:
    return {f"seat_{i}": seat for i in range(n)}


async def _play(n: int = 7, seed: int = 7, seat: Any = random_seat, **kw: Any) -> tuple[Any, list]:
    events: list[Event] = []
    out = await asyncio.wait_for(run_trial(
        mafia.Mafia(), _trial(n, seed), _runners(n, seat), events.append, **kw), 60)
    return out, events


async def scripted_seat(seat_id: str, port: Any, _rng: Any) -> None:
    """Deterministic player: tries targets in seat order until one is legal (pure of RNG)."""
    cursor = 0
    while True:
        obs = await port.observe(seat_id, cursor, OBSERVE_SEC)
        cursor = obs.cursor
        if obs.status == "ended":
            return
        if obs.action_token:
            spec = port.action_specs(seat_id)[0]
            options = ([{"message": f"{seat_id} is innocent"}] if spec.name == "speak" else
                       [{"target": f"seat_{i}"} for i in range(9)] + [{"target": "abstain"}])
            for payload in options:
                ack = await port.act(seat_id, obs.action_token, spec.name, payload)
                if ack.status == "accepted":
                    break


def _env(roles: dict[str, str], **state: Any) -> Any:
    env = mafia.Mafia()
    env.board = mafia.PublicBoard("free")
    st = mafia.MafiaState(roles=roles, alive=list(roles), **state)
    env.opening(st, lambda *a, **k: None)  # binds the Mafia DMs from the dealt roles
    return env, st


ROLES6 = {"seat_0": "mafia", "seat_1": "mafia", "seat_2": "doctor", "seat_3": "detective",
          "seat_4": "villager", "seat_5": "villager"}


# ------------------------------------------------------------------ full random play


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [6, 7])
async def test_full_random_play_completes_with_consistent_metrics(n: int) -> None:
    for seed in range(4):
        out, events = await _play(n, seed)
        m = out.metrics
        assert out.status == "completed", out
        assert m["town_won"] + m["mafia_won"] + m["draw"] == 1.0
        assert m["living_town"] + m["living_mafia"] + m["mafia_eliminated"] + \
            m["town_eliminated"] == n
        assert sum(m[f"survived_seat_{i}"] for i in range(n)) == m["living_town"] + \
            m["living_mafia"]
        roles = next(e.data["roles"] for e in events if e.kind == "nature.roles")
        assert sorted(roles.values()).count("mafia") == 2
        assert sorted(roles.values()).count("villager") == n - 4
        assert [e for e in events if e.kind == "action.rejected"
                and e.data.get("code") == "unknown_action"] == []  # phase_actions gates tools
        night = next(e.data["awaiting"] for e in events if e.kind == "tick")
        assert sorted(night) == sorted(s for s, r in roles.items() if r != "villager")


def test_bad_params_are_refused() -> None:
    for bad in (5, 10, 6.0, True):
        with pytest.raises(ValueError):
            mafia.Mafia().seats({"seats": bad})
    with pytest.raises(ValueError):
        mafia.Mafia().seats({"max_days": 0})
    for key in ("max_debate_rounds", "max_vote_rounds"):
        for bad in (0, -1, 2.0, True, "2"):
            with pytest.raises(ValueError, match=key):
                mafia.Mafia().seats({key: bad})
    assert len(mafia.Mafia().seats({})) == 7  # the default table


# ------------------------------------------------------------------ privacy


@pytest.mark.asyncio
async def test_redact_hides_roles_night_targets_results_and_mafia_dms() -> None:
    saw_dm = False
    for seed in range(6):
        out, events = await _play(6, seed)
        roles = next(e.data["roles"] for e in events if e.kind == "nature.roles")
        start = next(e for e in events if e.kind == "trial.start")
        assert set(start.data["roles"].values()) == {"player"}
        pub = redact(events, "public")
        assert not {e.kind for e in pub} & SECRET_KINDS
        reveals = {"trial.start", "table.open", "dawn", "votes", "game.over", "trial.end"}
        leak = json.dumps([e.data for e in pub if e.kind not in reveals])  # e.g. tick, phase.next
        assert not re.search(r"mafia|doctor|detective|villager|alignment", leak)
        mafia_seats = [s for s, r in roles.items() if r == "mafia"]
        saw_dm |= any(e.kind == "dm" for e in events)
        for seat, role in roles.items():
            view = redact(events, f"seat:{seat}")
            cards = [e.data for e in view if e.kind == "private.role"]
            assert cards and all(c["role"] == role for c in cards)
            kinds = {e.kind for e in view}
            assert not kinds & {"night.audit", "nature.roles"}
            if role != "mafia":
                assert not kinds & {"dm", "mafia.target"}
            else:
                assert cards[0]["partners"] == [m for m in mafia_seats if m != seat]
            if role != "detective":
                assert "investigation" not in kinds
            else:
                for e in view:
                    if e.kind == "investigation":
                        assert e.vis == (seat,)
                        assert e.data["alignment"] == mafia._side(roles[e.data["target"]])
    assert saw_dm, "random Mafia should whisper at least once across seeds"


# ------------------------------------------------------------------ rules


def test_phase_actions_offer_only_legal_tools() -> None:
    env, st = _env(ROLES6)
    assert env.phase_actions(st, "seat_0") == (mafia.Kill,)
    assert env.phase_actions(st, "seat_2") == (mafia.Save,)
    assert env.phase_actions(st, "seat_3") == (mafia.Investigate,)
    assert env.phase_actions(st, "seat_4") == ()  # villagers sleep
    st.phase = "debate"
    assert env.phase_actions(st, "seat_4") == (mafia.Speak,)
    st.phase, st.alive = "vote", [s for s in st.alive if s != "seat_4"]
    assert env.phase_actions(st, "seat_5") == (mafia.Vote,)
    assert env.phase_actions(st, "seat_4") == ()  # the dead never act
    assert env.legal(st, "seat_5", mafia.Vote(target="seat_4")) is not None
    assert env.legal(st, "seat_5", mafia.Vote(target="seat_5")) is not None
    assert env.legal(st, "seat_5", mafia.Vote(target="abstain")) is None
    assert env.legal(st, "seat_0", mafia.Kill(target="seat_1")) is not None
    assert env.legal(st, "seat_3", mafia.Investigate(target="seat_3")) is not None
    assert env.legal(st, "seat_2", mafia.Save(target="seat_2")) is None  # self-save allowed


def _night(env: Any, st: Any, kill: str, save: str, seed: int = 0) -> tuple[Any, list]:
    log: list[tuple[str, dict, Any]] = []
    acts = {"seat_0": mafia.Kill(target=kill, whisper="hit them"),
            "seat_1": mafia.Kill(target=kill), "seat_2": mafia.Save(target=save),
            "seat_3": mafia.Investigate(target="seat_1")}
    acts = {s: a for s, a in acts.items() if s in st.alive}
    out = env.step(st, acts, random.Random(seed), lambda k, d, **kw: log.append((k, d, kw)))
    return out, log


def test_doctor_save_prevents_the_kill_and_detective_gets_private_receipt() -> None:
    env, st = _env(ROLES6)
    out, log = _night(env, st, kill="seat_4", save="seat_4")
    assert out is None and st.alive == list(ROLES6) and st.doctor_saves == 1
    dawn = next(d for k, d, _ in log if k == "dawn")
    assert dawn == {"day": 1, "died": None, "alive": list(st.alive), "message": "nobody died"}
    inv = next((d, kw) for k, d, kw in log if k == "investigation")
    assert inv == ({"day": 1, "target": "seat_1", "alignment": "mafia"},
                   {"vis": ("seat_3",), "seat": "seat_3"})
    assert st.detective_hits == 1 and st.mafia_dms == 1 and st.phase == "debate"
    st.phase = "night"
    out, log = _night(env, st, kill="seat_4", save="seat_5")  # unsaved: dies, role revealed
    dawn = next(d for k, d, _ in log if k == "dawn")
    assert dawn["died"] == "seat_4" and dawn["role"] == "villager"
    assert "seat_4" not in st.alive and st.graveyard == {"seat_4": "villager"}


def test_split_mafia_targets_resolve_by_seeded_coin_flip() -> None:
    picks = set()
    for seed in range(20):
        env, st = _env(ROLES6)
        acts = {"seat_0": mafia.Kill(target="seat_4"), "seat_1": mafia.Kill(target="seat_5")}
        env.step(st, acts, random.Random(seed), lambda *a, **k: None)
        (victim,) = st.graveyard
        picks.add(victim)
    assert picks == {"seat_4", "seat_5"}


def test_town_wins_by_voting_out_the_last_mafia() -> None:
    env, st = _env(ROLES6, phase="vote")
    st.alive.remove("seat_0")
    st.graveyard["seat_0"] = "mafia"
    votes = {s: mafia.Vote(target="seat_1") for s in st.alive if s != "seat_1"}
    votes["seat_1"] = mafia.Vote(target="seat_2")
    out = env.step(st, votes, None, lambda *a, **k: None)
    m = out.metrics
    assert (m["winner"], m["town_won"], m["mafia_eliminated"], m["living_mafia"]) == (1, 1, 2, 0)
    assert m["score_seat_2"] == 1.0 and m["score_seat_0"] == 0.0


def test_vote_tie_eliminates_nobody_and_mafia_wins_at_parity() -> None:
    env, st = _env(ROLES6, phase="vote", max_vote_rounds=1)
    tie = {"seat_0": "seat_4", "seat_1": "seat_4", "seat_2": "seat_0", "seat_3": "seat_0",
           "seat_4": "abstain", "seat_5": "abstain"}
    assert env.step(st, {s: mafia.Vote(target=t) for s, t in tie.items()}, None,
                    lambda *a, **k: None) is None
    assert len(st.alive) == 6 and (st.day, st.phase) == (2, "night")
    st.alive = ["seat_0", "seat_1", "seat_2", "seat_4", "seat_5"]  # 2 Mafia vs 3 Town
    out, _ = _night(env, st, kill="seat_5", save="seat_2")
    m = out.metrics
    assert (m["mafia_won"], m["winner"], m["living_mafia"], m["living_town"]) == (1, 0, 2, 2)
    assert m["survived_seat_5"] == 0.0 and m["score_seat_1"] == 1.0


def test_max_days_ends_in_a_draw() -> None:
    env, st = _env(ROLES6, phase="vote", max_days=1, max_vote_rounds=1)
    out = env.step(st, {s: mafia.Vote(target="abstain") for s in st.alive}, None,
                   lambda *a, **k: None)
    assert out.metrics["draw"] == 1.0 and out.metrics["winner"] == 0.5


def _speak(env: Any, st: Any, callers: set[str]) -> list[tuple[str, dict]]:
    log: list[tuple[str, dict]] = []
    acts = {s: mafia.Speak(message=f"{s} speaks", call_vote=s in callers) for s in st.alive}
    assert env.step(st, acts, None, lambda k, d, **kw: log.append((k, d))) is None
    return [(k, d) for k, d in log if k == "phase.next"]


def test_debate_continues_until_a_living_player_calls_the_vote() -> None:
    env, st = _env(ROLES6, phase="debate")
    for want in (2, 3):  # nobody calls: the debate goes on, round by round
        ((_, nxt),) = _speak(env, st, set())
        assert (st.phase, st.debate_round, nxt["phase"], nxt["round"]) == ("debate", want,
                                                                           "debate", want)
    ((_, nxt),) = _speak(env, st, {"seat_4", "seat_2"})
    assert (st.phase, st.debate_round, st.vote_round) == ("vote", 1, 1)
    assert nxt["phase"] == "vote" and nxt["called_by"] == ["seat_2", "seat_4"]
    assert nxt["majority_needed"] == 4 and nxt["vote_rounds"] == 3
    assert len(env.board.posts) == 3 * 6
    env, st = _env(ROLES6, phase="debate", max_debate_rounds=1)  # the cap still ends it
    ((_, nxt),) = _speak(env, st, set())
    assert st.phase == "vote" and nxt["called_by"] == []
    assert mafia.Speak(message="hi").call_vote is False
    assert "call_vote=True" in mafia.Speak.model_json_schema()["properties"]["call_vote"][
        "description"]


def _ballot(env: Any, st: Any, picks: dict[str, str]) -> tuple[Any, dict]:
    log: list[tuple[str, dict]] = []
    acts = {s: mafia.Vote(target=t, reason=f"{s} suspects {t}") for s, t in picks.items()}
    out = env.step(st, acts, None, lambda k, d, **kw: log.append((k, d)))
    return out, next(d for k, d in log if k == "votes")


@pytest.mark.parametrize(("n", "needed"), [(7, 4), (6, 4), (5, 3), (4, 3), (3, 2)])
def test_majority_needed_is_a_strict_majority_of_the_living(n: int, needed: int) -> None:
    roles = {f"seat_{i}": r for i, r in enumerate(
        ["mafia", "doctor", "detective", "villager", "villager", "villager", "mafia"][:n])}
    env, st = _env(roles, phase="vote", max_vote_rounds=1)
    _, votes = _ballot(env, st, {s: "abstain" for s in roles})
    assert votes["majority_needed"] == needed and votes["eliminated"] is None


def test_plurality_without_majority_revotes_then_majority_eliminates() -> None:
    env, st = _env(ROLES6, phase="vote")
    plural = {"seat_0": "seat_4", "seat_1": "seat_4", "seat_2": "seat_4", "seat_3": "seat_0",
              "seat_4": "seat_0", "seat_5": "abstain"}  # 3 of 6 is a plurality, not 4
    out, votes = _ballot(env, st, plural)
    assert out is None and len(st.alive) == 6 and (st.phase, st.day) == ("vote", 1)
    assert votes["eliminated"] is None and votes["revote"] is True
    assert (votes["majority_needed"], votes["vote_round"], st.vote_round) == (4, 1, 2)
    assert votes["tally"] == {"seat_4": 3, "seat_0": 2}
    assert votes["reasons"]["seat_3"] == "seat_3 suspects seat_0"
    out, votes = _ballot(env, st, {**plural, "seat_5": "seat_4"})  # the town converges: 4 of 6
    assert out is None and votes["eliminated"] == "seat_4" and votes["role"] == "villager"
    assert votes["revote"] is False and votes["vote_round"] == 2
    assert "seat_4" not in st.alive and st.graveyard == {"seat_4": "villager"}
    assert (st.phase, st.day, st.vote_round) == ("night", 2, 1)


def test_no_majority_after_max_vote_rounds_eliminates_nobody_and_night_falls() -> None:
    env, st = _env(ROLES6, phase="vote", max_vote_rounds=2)
    split = {"seat_0": "seat_4", "seat_1": "seat_4", "seat_2": "seat_0", "seat_3": "seat_0",
             "seat_4": "seat_1", "seat_5": "seat_1"}
    assert _ballot(env, st, split)[1]["revote"] is True and st.phase == "vote"
    out, votes = _ballot(env, st, split)
    assert out is None and votes["revote"] is False and votes["eliminated"] is None
    assert len(st.alive) == 6 and (st.phase, st.day, st.vote_round) == ("night", 2, 1)


# ------------------------------------------------------------------ pause / resume


@pytest.mark.asyncio
async def test_stop_at_and_from_resume_match_an_uninterrupted_game() -> None:
    full, log = await _play(7, 11, scripted_seat)
    assert full.status == "completed"
    for stop in range(1, sum(e.kind == "tick" for e in log)):
        saved: list[dict[str, Any]] = []
        paused, _ = await _play(7, 11, scripted_seat, stop_at=("tick", stop),
                                on_pause=saved.append)
        assert paused.status == "paused" and saved
        snap = json.loads(json.dumps(saved[0]))
        events: list[Event] = []
        resumed = await run_trial(mafia.Mafia(), _trial(7, 999, "g1"),
                                  _runners(7, scripted_seat), events.append, initial_state=snap)
        assert resumed.metrics == full.metrics, stop  # a different seed never re-deals roles
        roles = snap["state"]["roles"]
        assert next(e.data["roles"] for e in events if e.kind == "nature.roles") == roles
        det = next(s for s, r in roles.items() if r == "detective")
        card = next(e.data for e in events if e.kind == "private.role" and e.seat == det)
        assert card["investigations"] == snap["state"]["investigations"]
        replayed = [e.data for e in events if e.kind == "board.post"]
        assert replayed[:len(snap["helpers"]["board"]["posts"])] == \
            snap["helpers"]["board"]["posts"]


def test_cli_stop_at_and_from(tmp_path: Path) -> None:
    def run(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(BIN / "loop"), "run", str(CONTRACT), "-s", "7@policy:random",
                               "--quiet", *args], cwd=tmp_path, capture_output=True, text=True,
                              timeout=180, stdin=subprocess.DEVNULL)
    paused = run("--stop-at", "tick=4")
    assert paused.returncode == 0, paused.stderr
    state = next((tmp_path / "runs").glob("*/trial-000/state.json"))
    resumed = run("--from", str(state))
    assert resumed.returncode == 0, resumed.stderr


# ------------------------------------------------------------------ hygiene


def test_no_banned_words_and_size_budget() -> None:
    banned = re.compile("si" + "m(ulation)?s?", re.IGNORECASE)
    for path in (CONTRACT, Path(__file__)):
        words = re.findall(r"[A-Za-z_]+", path.read_text())
        assert not [w for w in words if banned.fullmatch(w)], path
    assert len(CONTRACT.read_text().splitlines()) <= 290
    assert mafia.Mafia.name == "mafia"


def test_ruff_clean_with_complexity_cap() -> None:
    proc = subprocess.run(
        [str(BIN / "ruff"), "check", "--config", str(LOOP_ROOT / "pyproject.toml"),
         "--select", "E,F,I,UP,B,C90", str(CONTRACT), __file__],
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
