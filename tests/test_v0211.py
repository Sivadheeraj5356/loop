"""v0.2.11: playtest feedback on the native starter contracts, checked on real events.

Mafia seats 7 and debates until someone calls a strict-majority vote; Pit has floor talk and
partial counter-offers; Figgie quotes and trades carry table talk; Pandemic re-sends a private
hand the moment it changes.
"""

from __future__ import annotations

import asyncio
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from loop import load_contract
from loop.core import OBSERVE_SEC, Event, Trial, random_seat, redact, run_trial
from loop.kit import PublicBoard

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


# ---- contracts


def _contract(name: str) -> type:
    return load_contract(EXAMPLES / f"{name}.py")


def _trial(name: str, seats: tuple[str, ...], seed: int = 1, **params: Any) -> Trial:
    return Trial("t", name, params, seed, "main", tuple((s, "policy:random") for s in seats))


async def _run(env: Any, trial: Trial, runners: dict[str, Any], **kw: Any) -> tuple[Any, list]:
    log: list[Event] = []
    out = await asyncio.wait_for(run_trial(env, trial, runners, log.append, **kw), 60)
    return out, log


class _Emit:
    """Records what a contract emits: (kind, data as JSON bytes round-trip, vis)."""

    def __init__(self) -> None:
        self.log: list[tuple[str, dict[str, Any], Any]] = []

    def __call__(self, kind: str, data: dict[str, Any], *, vis: Any = "public",
                 seat: str | None = None) -> None:
        self.log.append((kind, json.loads(json.dumps(data)), vis))

    def public(self) -> list[tuple[str, dict[str, Any]]]:
        return [(k, d) for k, d, vis in self.log if vis == "public"]


# ------------------------------------------------------------------ Mafia


def _mafia_seats(n: int) -> tuple[str, ...]:
    return tuple(f"seat_{i}" for i in range(n))


async def _talker(seat_id: str, port: Any, _rng: Any) -> None:
    """Speaks, then tries targets in seat order until one is legal (pure of any RNG)."""
    cursor = 0
    while True:
        obs = await port.observe(seat_id, cursor, OBSERVE_SEC)
        cursor = obs.cursor
        if obs.status == "ended":
            return
        if obs.action_token:
            spec = port.action_specs(seat_id)[0]
            options = ([{"message": f"{seat_id} says hi"}] if spec.name == "speak" else
                       [{"target": f"seat_{i}"} for i in range(9)] + [{"target": "abstain"}])
            for payload in options:
                if (await port.act(seat_id, obs.action_token, spec.name, payload)).status \
                        == "accepted":
                    break


def _debates(log: list[Event]) -> list[tuple[int, list[int], int]]:
    """Per day that reached a vote: (day, round numbers announced, board posts before votes)."""
    days, posts, rounds = [], 0, []
    for e in log:
        if e.kind == "dawn":
            posts, rounds = 0, []
        elif e.kind == "board.post":
            posts += 1
        elif e.kind == "phase.next" and e.data["phase"] == "debate":
            rounds.append(e.data["round"])
        elif e.kind == "votes":
            days.append((e.data["day"], rounds, posts))
    return days


def test_mafia_defaults_to_seven_seats_and_plain_rules_naming_every_role() -> None:
    Mafia = _contract("mafia")
    mod = sys.modules[Mafia.__module__]
    assert [s.seat_id for s in Mafia().seats({})] == list(_mafia_seats(7))
    assert {s.role for s in Mafia().seats({})} == {"player"}  # roles stay secret
    rules = mod.RULES
    assert "`" not in rules and "*" not in rules and "#" not in rules
    for fact in ("2 Mafia", "1 Doctor", "1 Detective", "3 Villagers", "calls a vote",
                 "strict majority", "revotes", "Town wins", "Mafia wins", "draw"):
        assert fact in rules, fact
    for n in (6, 8, 9):
        assert len(Mafia().seats({"seats": n})) == n


def test_mafia_round_limits_are_validated() -> None:
    Mafia = _contract("mafia")
    for key in ("max_debate_rounds", "max_vote_rounds"):
        for bad in (0, -2, 1.5, True, "2", None):
            with pytest.raises(ValueError, match=key):
                Mafia().seats({key: bad})
        assert len(Mafia().seats({key: 1})) == 7


async def test_mafia_seven_seat_table_deals_two_mafia_doctor_detective_three_villagers() -> None:
    Mafia, seats = _contract("mafia"), _mafia_seats(7)
    for seed in range(3):
        out, log = await _run(Mafia(), _trial("mafia", seats, seed),
                              dict.fromkeys(seats, random_seat))
        assert out.status == "completed", out
        roles = next(e.data["roles"] for e in log if e.kind == "nature.roles")
        assert Counter(roles.values()) == {"mafia": 2, "doctor": 1, "detective": 1,
                                           "villager": 3}
        cards = {e.vis[0]: e.data["role"] for e in log if e.kind == "private.role"}
        assert cards == roles  # each seat learns only its own card, privately
        table = next(e.data for e in log if e.kind == "table.open")
        assert table["seats"] == 7 and table["max_debate_rounds"] == 4
        assert (table["max_days"], table["max_vote_rounds"]) == (8, 3)


async def test_mafia_debate_runs_to_the_round_cap_when_nobody_calls_the_vote() -> None:
    Mafia, seats = _contract("mafia"), _mafia_seats(7)
    out, log = await _run(Mafia(), _trial("mafia", seats, 5), dict.fromkeys(seats, _talker))
    assert out.status == "completed", out
    days = _debates(log)
    assert days, "the game reached at least one vote"
    alive_at_vote = [len(e.data["alive"]) for e in log
                     if e.kind == "phase.next" and e.data["phase"] == "vote"]
    for (_day, rounds, posts), alive in zip(days, alive_at_vote, strict=True):
        assert rounds == [2, 3, 4] and posts == 4 * alive  # everyone speaks every round
    debate = next(e for e in log if e.kind == "phase.next" and e.data["phase"] == "debate")
    assert debate.vis == "public" and set(debate.data) == {"day", "phase", "round", "rounds",
                                                            "alive"}
    assert debate.data["rounds"] == 4
    kinds = [e.data["phase"] for e in log if e.kind == "phase.next"]
    assert kinds[:4] == ["debate", "debate", "debate", "vote"]  # rounds 2..4, then the vote
    vote = next(e.data for e in log if e.kind == "phase.next" and e.data["phase"] == "vote")
    assert vote["called_by"] == [] and vote["majority_needed"] == 4  # the cap, not a caller


@pytest.mark.parametrize("rounds", [1, 3])
async def test_mafia_max_debate_rounds_param_caps_the_rounds_per_day(rounds: int) -> None:
    Mafia, seats = _contract("mafia"), _mafia_seats(7)
    out, log = await _run(Mafia(), _trial("mafia", seats, 5, max_debate_rounds=rounds),
                          dict.fromkeys(seats, _talker))
    assert out.status == "completed", out
    alive_at_vote = [len(e.data["alive"]) for e in log
                     if e.kind == "phase.next" and e.data["phase"] == "vote"]
    for (_day, announced, posts), alive in zip(_debates(log), alive_at_vote, strict=True):
        assert announced == list(range(2, rounds + 1)) and posts == rounds * alive


async def test_mafia_pauses_mid_debate_and_resumes_on_the_same_round() -> None:
    Mafia, seats = _contract("mafia"), _mafia_seats(7)
    full, _ = await _run(Mafia(), _trial("mafia", seats, 5), dict.fromkeys(seats, _talker))
    saved: list[dict[str, Any]] = []
    paused, _ = await _run(Mafia(), _trial("mafia", seats, 5), dict.fromkeys(seats, _talker),
                           stop_at=("tick", 2), on_pause=saved.append)
    assert paused.status == "paused"
    snap = json.loads(json.dumps(saved[0]))
    assert snap["state"]["phase"] == "debate" and snap["state"]["debate_round"] == 2
    resumed, _ = await _run(Mafia(), _trial("mafia", seats, 99), dict.fromkeys(seats, _talker),
                            initial_state=snap)
    assert resumed.metrics == full.metrics


# ------------------------------------------------------------------ Pit


PIT_KINDS = ("shout", "counter", "trade", "cancel", "bell")


def _pit_table(hands: dict[str, dict[str, int]]) -> tuple[Any, Any]:
    env = _contract("pit")()
    env.seat_ids = tuple(hands)
    return env, env.State(hands={s: dict(h) for s, h in hands.items()})


def _pit_act(env: Any, state: Any, seat: str, name: str, emit: _Emit, **payload: Any) -> Any:
    action = env._tools[name][1].model_validate(payload)
    if reason := env.legal(state, seat, action):
        return reason
    out = env.on_action(state, seat, action, None, emit)
    state.tick += 1
    return out


def _conserved(hands: dict[str, dict[str, int]]) -> bool:
    suits = next(iter(hands.values()))
    return (all(sum(h[c] for h in hands.values()) == 9 for c in suits)
            and all(sum(h.values()) == 9 and min(h.values()) >= 0 for h in hands.values()))


def _no_public_suits(public: list[tuple[str, dict[str, Any]]]) -> None:
    for kind, data in public:
        if kind in ("shout", "counter", "trade", "cancel"):
            assert "commodity" not in data, (kind, data)
            assert not set(data) & {"wheat", "corn", "oats", "barley", "rye"}, (kind, data)


HANDS = {"seat_0": {"wheat": 5, "corn": 2, "oats": 2},
         "seat_1": {"wheat": 1, "corn": 6, "oats": 2},
         "seat_2": {"wheat": 3, "corn": 1, "oats": 5}}


def test_pit_partial_counter_then_accept_swaps_only_the_countered_cards() -> None:
    env, state = _pit_table(HANDS)
    emit = _Emit()
    assert env.free_text is True
    assert _pit_act(env, state, "seat_0", "shout", emit, count=4, commodity="wheat",
                    say="Four! Four!") is None
    assert _pit_act(env, state, "seat_1", "counter", emit, target_seat="seat_0", count=3,
                    commodity="corn", say="three for you") is None
    assert state.counters == {"seat_1": ["seat_0", 3, "corn"]} and state.trades == 0
    assert _pit_act(env, state, "seat_0", "accept", emit, target_seat="seat_1",
                    commodity="wheat", say="done!") is None
    # gave 3 wheat (not the shouted 4): the 4th wheat stays home
    assert state.hands["seat_0"] == {"wheat": 2, "corn": 5, "oats": 2}
    assert state.hands["seat_1"] == {"wheat": 4, "corn": 3, "oats": 2}
    assert state.hands["seat_2"] == HANDS["seat_2"]
    assert _conserved(state.hands)
    assert state.shouts == {} and state.counters == {} and state.trades == 1
    assert emit.public() == [
        ("shout", {"seat": "seat_0", "count": 4, "say": "Four! Four!"}),
        ("counter", {"seat": "seat_1", "target": "seat_0", "count": 3, "say": "three for you"}),
        ("trade", {"seats": ["seat_0", "seat_1"], "count": 3, "say": "done!"})]
    private = [(vis, d) for k, d, vis in emit.log if k == "hand.update"]
    assert private == [
        (("seat_0",), {"hand": state.hands["seat_0"], "gave": "wheat", "got": "corn",
                       "count": 3, "with": "seat_1"}),
        (("seat_1",), {"hand": state.hands["seat_1"], "gave": "corn", "got": "wheat",
                       "count": 3, "with": "seat_0"})]
    _no_public_suits(emit.public())


def test_pit_accepting_an_open_shout_and_the_offer_rules() -> None:
    env, state = _pit_table(HANDS)
    emit = _Emit()
    _pit_act(env, state, "seat_0", "shout", emit, count=2, commodity="oats")
    assert "no open shout" in _pit_act(env, state, "seat_1", "counter", emit,
                                       target_seat="seat_2", count=1, commodity="corn")
    assert "no open shout" in _pit_act(env, state, "seat_0", "counter", emit,
                                       target_seat="seat_0", count=1, commodity="wheat")
    assert "at most their 2" in _pit_act(env, state, "seat_1", "counter", emit,
                                         target_seat="seat_0", count=3, commodity="corn")
    assert "hold 1 wheat" in _pit_act(env, state, "seat_1", "counter", emit,
                                      target_seat="seat_0", count=2, commodity="wheat")
    assert "no open offer" in _pit_act(env, state, "seat_0", "accept", emit,
                                       target_seat="seat_0", commodity="wheat")
    assert "no open offer" in _pit_act(env, state, "seat_1", "accept", emit,
                                       target_seat="seat_2", commodity="corn")
    assert "hold 1 corn" in _pit_act(env, state, "seat_2", "accept", emit,
                                     target_seat="seat_0", commodity="corn")
    assert "no open shout or counter" in _pit_act(env, state, "seat_2", "cancel", emit)
    assert "corner needs all 9" in _pit_act(env, state, "seat_2", "corner", emit,
                                            commodity="oats")
    _pit_act(env, state, "seat_1", "counter", emit, target_seat="seat_0", count=1,
             commodity="corn")
    # seat_2 takes seat_0's whole open shout (no counter is addressed to seat_2)
    assert _pit_act(env, state, "seat_2", "accept", emit, target_seat="seat_0",
                    commodity="wheat") is None
    assert state.hands["seat_2"] == {"wheat": 1, "corn": 1, "oats": 7}
    assert state.hands["seat_0"] == {"wheat": 7, "corn": 2, "oats": 0}
    assert state.counters == {}  # seat_1's counter targeted a trader: it is stale and cleared
    assert _conserved(state.hands)
    _pit_act(env, state, "seat_1", "shout", emit, count=1, commodity="oats", say="one!")
    assert _pit_act(env, state, "seat_1", "cancel", emit, say="never mind") is None
    assert state.shouts == {} and emit.public()[-1] == (
        "cancel", {"seat": "seat_1", "say": "never mind"})
    _no_public_suits(emit.public())


def test_pit_phase_actions_offer_only_moves_that_can_land() -> None:
    env, state = _pit_table(HANDS)

    def names(seat: str) -> set[str]:
        return {m.__name__ for m in env.phase_actions(state, seat)}

    assert names("seat_0") == {"Shout"}
    _pit_act(env, state, "seat_0", "shout", _Emit(), count=2, commodity="oats")
    assert names("seat_0") == {"Shout", "Cancel"}
    assert names("seat_1") == {"Shout", "Counter", "Accept"}
    state.shouts.clear()
    state.counters["seat_1"] = ["seat_0", 1, "corn"]
    assert names("seat_0") == {"Shout", "Accept"}  # a counter addressed to me
    assert names("seat_2") == {"Shout"}  # not addressed to seat_2
    state.hands["seat_2"] = {"wheat": 0, "corn": 0, "oats": 9}
    assert "Corner" in names("seat_2")
    out = _pit_act(env, state, "seat_2", "corner", emit := _Emit(), commodity="oats", say="Corner!")
    assert out.metrics["winner"] == 2 and out.metrics["cornered"] == 1
    assert emit.public() == [("bell", {"seat": "seat_2", "commodity": "oats", "say": "Corner!"})]


def test_pit_tool_schemas_narrow_to_the_seats_hand_and_the_open_offers() -> None:
    from loop.core import random_payload, schema_error

    env, state = _pit_table({"seat_0": {"wheat": 6, "corn": 3, "oats": 0},
                             "seat_1": {"wheat": 2, "corn": 2, "oats": 5},
                             "seat_2": {"wheat": 1, "corn": 4, "oats": 4}})
    env.state = state
    _pit_act(env, state, "seat_1", "shout", _Emit(), count=2, commodity="corn")
    _pit_act(env, state, "seat_2", "counter", _Emit(), target_seat="seat_1", count=1,
             commodity="wheat")

    def props(seat: str) -> dict[str, dict[str, Any]]:
        return {spec.name: spec.json_schema["properties"] for spec in env.action_specs(seat)}

    mine = props("seat_0")
    assert set(mine) == {"shout", "counter", "accept"}
    assert mine["shout"]["commodity"]["enum"] == ["wheat", "corn"]  # never a suit you lack
    assert mine["shout"]["count"]["maximum"] == 4
    assert mine["counter"]["target_seat"]["enum"] == ["seat_1"]
    assert mine["counter"]["count"]["maximum"] == 2  # at most their shouted count
    assert mine["accept"]["target_seat"]["enum"] == ["seat_1"]
    assert props("seat_1")["accept"]["target_seat"]["enum"] == ["seat_2"]  # its counter to me
    assert props("seat_2")["shout"]["commodity"]["enum"] == ["wheat", "corn", "oats"]
    rng = random.Random(0)
    for _ in range(200):  # every schema-valid roll names a real target and a held suit
        for spec in env.action_specs("seat_0"):
            payload = random_payload(spec.json_schema, rng)
            assert schema_error(payload, spec.json_schema) is None
            reason = env.legal(state, "seat_0", env._tools[spec.name][1].model_validate(payload))
            assert reason is None or "you hold" in reason, (spec.name, payload, reason)
    assert env._tools["shout"][0].json_schema["properties"]["commodity"]["enum"] == [
        "wheat", "corn", "oats", "barley", "rye"]  # the class catalog stays whole


def test_pit_state_round_trips_open_counters_through_json() -> None:
    env, state = _pit_table(HANDS)
    _pit_act(env, state, "seat_0", "shout", _Emit(), count=4, commodity="wheat")
    _pit_act(env, state, "seat_1", "counter", _Emit(), target_seat="seat_0", count=2,
             commodity="corn")
    back = env.State.model_validate(json.loads(json.dumps(state.model_dump(mode="json"))))
    assert back == state and back.counters == {"seat_1": ["seat_0", 2, "corn"]}


MOVE = st.tuples(st.integers(0, 3), st.sampled_from(["shout", "counter", "accept", "cancel"]),
                 st.integers(1, 4), st.integers(0, 3), st.integers(0, 3))


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 10_000), moves=st.lists(MOVE, max_size=120))
def test_pit_conserves_every_commodity_and_hand_under_any_move_order(
        seed: int, moves: list[tuple[int, str, int, int, int]]) -> None:
    suits = ("wheat", "corn", "oats", "barley")
    deck = [c for c in suits for _ in range(9)]
    random.Random(seed).shuffle(deck)
    hands = {f"seat_{i}": dict.fromkeys(suits, 0) for i in range(4)}
    for i, card in enumerate(deck):
        hands[f"seat_{i // 9}"][card] += 1
    env, state = _pit_table(hands)
    emit = _Emit()
    for seat_i, name, count, suit_i, target_i in moves:
        seat, target, suit = f"seat_{seat_i}", f"seat_{target_i}", suits[suit_i]
        payload = {"shout": {"count": count, "commodity": suit},
                   "counter": {"target_seat": target, "count": count, "commodity": suit},
                   "accept": {"target_seat": target, "commodity": suit}, "cancel": {}}[name]
        _pit_act(env, state, seat, name, emit, **payload)
        assert _conserved(state.hands), (name, state.hands)
        for s, (k, c) in state.shouts.items():  # every open offer is still backed by cards
            assert state.hands[s][c] >= k
        for s, (t, k, c) in state.counters.items():
            assert state.hands[s][c] >= k and t != s
    _no_public_suits(emit.public())
    assert sum(k == "trade" for k, _ in emit.public()) == state.trades


def _accepted(log: list[Event]) -> list[Event]:
    """The kernel's `action` events the contract accepted, in order. A rejected attempt (which
    may retry the same token) is logged under the act lock, right after its `action` event."""
    return [e for e, nxt in zip(log, [*log[1:], None], strict=True) if e.kind == "action" and not (
        nxt and nxt.kind == "action.rejected" and nxt.data["action_id"] == e.data["action_id"])]


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
async def test_pit_random_floor_lets_every_seat_act_early_and_conserves_cards(seed: int) -> None:
    Pit, seats = _contract("pit"), tuple(f"seat_{i}" for i in range(4))
    out, log = await _run(Pit(), _trial("pit", seats, seed, max_actions=60),
                          dict.fromkeys(seats, random_seat))
    assert out.status == "completed" and out.metrics["actions"] == 60, out
    accepted = _accepted(log)
    assert len(accepted) == 60
    assert {e.seat for e in accepted[:15]} == set(seats), [e.seat for e in accepted[:15]]
    last = {e.vis[0]: e.data["hand"] for e in log if e.kind == "hand"}
    for e in log:
        if e.kind == "hand.update":
            last[e.vis[0]] = e.data["hand"]
    assert _conserved(last)
    names = Counter(e.data["name"] for e in accepted)
    assert names["shout"] and out.metrics["counters"] == sum(e.kind == "counter" for e in log)
    assert out.metrics["trades"] == sum(e.kind == "trade" for e in log)
    public = redact(log, "public")
    assert not any(e.kind in ("hand", "hand.update", "action") for e in public)
    _no_public_suits([(e.kind, e.data) for e in public])
    for e in public:
        if e.kind in PIT_KINDS:
            assert isinstance(e.data["say"], str)
    floor = next(e.data for e in public if e.kind == "floor.open")
    assert "counter" in floor["rules"] and "`" not in floor["rules"]


async def test_pit_pauses_with_open_counters_and_resumes_to_the_cap() -> None:
    Pit, seats = _contract("pit"), tuple(f"seat_{i}" for i in range(4))
    saved: list[dict[str, Any]] = []
    paused, _ = await _run(Pit(), _trial("pit", seats, 3, max_actions=40),
                           dict.fromkeys(seats, random_seat), stop_at=("action", 20),
                           on_pause=saved.append)
    assert paused.status == "paused" and "counters" in saved[0]["state"]
    snap = json.loads(json.dumps(saved[0]))
    done, log = await _run(Pit(), _trial("pit", seats, 3, max_actions=40),
                           dict.fromkeys(seats, random_seat), initial_state=snap)
    assert done.status == "completed" and done.metrics["actions"] == 40, done
    reopened = {e.vis[0]: e.data for e in log if e.kind == "hand"}
    assert {s: d["hand"] for s, d in reopened.items()} == snap["state"]["hands"]
    assert {s: d["open_counter"] for s, d in reopened.items() if d["open_counter"]} == \
        snap["state"]["counters"]


# ------------------------------------------------------------------ Figgie


def _figgie_bot(moves: dict[int, dict[str, Any]]) -> Any:
    """Plays `moves[tick]` (a callable of the private hand, or a dict), else passes."""
    async def play(seat_id: str, port: Any, _rng: Any) -> None:
        cursor, hand, tick = 0, {}, 0
        while True:
            obs = await port.observe(seat_id, cursor, OBSERVE_SEC)
            cursor = obs.cursor
            for e in obs.events:
                if e.kind in ("private.hand", "hand.update"):
                    hand = e.data["hand"]
            if obs.status == "ended":
                return
            if obs.action_token:
                move = moves.get(tick, {"kind": "pass"})
                move = move(hand) if callable(move) else move
                tick += 1
                ack = await port.act(seat_id, obs.action_token, "order", move)
                assert ack.status == "accepted", ack
    return play


async def test_figgie_orders_carry_public_table_talk_on_quotes_and_trades() -> None:
    Figgie = _contract("figgie")
    assert Figgie.free_text is True
    schema = Figgie()._tools["order"][0].json_schema["properties"]["say"]
    assert schema["maxLength"] == 160 and schema["default"] == ""
    sold: list[str] = []

    def offer(hand: dict[str, int]) -> dict[str, Any]:
        sold.append(next(s for s, c in hand.items() if c > 0))
        return {"kind": "offer", "suit": sold[0], "price": 12, "say": "cheap, going fast"}

    def buy(_hand: dict[str, int]) -> dict[str, Any]:
        return {"kind": "buy", "suit": sold[0], "say": " mine! "}

    seats = tuple(f"seat_{i}" for i in range(4))
    runners = {"seat_0": _figgie_bot({0: offer}), "seat_1": _figgie_bot({1: buy}),
               "seat_2": _figgie_bot({0: {"kind": "bid", "suit": "spades", "price": 1}}),
               "seat_3": _figgie_bot({})}
    out, log = await _run(Figgie(), _trial("figgie", seats, 4, rounds=1, ticks=3), runners)
    assert out.status == "completed", out
    public = redact(log, "public")
    quotes = [e.data for e in public if e.kind == "quote"]
    assert {"kind": "offer", "seat": "seat_0", "suit": sold[0], "price": 12,
            "say": "cheap, going fast"} in quotes
    assert all("say" not in q for q in quotes if q["seat"] == "seat_2")  # silent: no key
    (trade,) = [e.data for e in public if e.kind == "trade"]
    assert trade == {"buyer": "seat_1", "seller": "seat_0", "suit": sold[0], "price": 12,
                     "say": "mine!"}
    updates = [e for e in log if e.kind == "hand.update"]
    assert sorted(e.vis for e in updates) == [("seat_0",), ("seat_1",)]  # private, both sides
    dealt = [e for e in log if e.kind == "private.hand"]
    assert sorted(e.vis for e in dealt) == [(s,) for s in seats]
    assert not any(e.kind in ("private.hand", "hand.update") for e in public)


# ------------------------------------------------------------------ Pandemic


def _pandemic() -> tuple[Any, Any]:
    Pandemic = _contract("pandemic")
    mod = sys.modules[Pandemic.__module__]
    env = Pandemic()
    env.board = PublicBoard("free")
    return env, mod


def _blank_world(mod: Any) -> Any:
    return mod.PandemicState(cubes={c: dict.fromkeys(mod.STRAINS, 0) for c in mod.CITIES},
                             supply=dict.fromkeys(mod.STRAINS, 12),
                             hands={s: [] for s in mod.SEATS})


def test_pandemic_resends_each_changed_hand_right_after_share_cure_and_station() -> None:
    env, mod = _pandemic()
    state, emit = _blank_world(mod), _Emit()
    state.hands["seat_2"] = ["tokyo", "atlanta"]  # researcher: shares any card
    state.hands["seat_1"] = ["miami", "lima", "sao_paulo"]  # scientist: cures with 3
    state.hands["seat_3"] = ["atlanta"]
    env.apply(state, "seat_2", mod.Turn(kind="share", card="tokyo", to_seat="seat_0"), emit)
    kinds = [(k, vis) for k, _, vis in emit.log]
    assert kinds == [("action", "public"), ("private.hand", ("seat_2",)),
                     ("private.hand", ("seat_0",))]
    assert [d["hand"] for k, d, _ in emit.log[1:]] == [["atlanta"], ["tokyo"]]
    emit.log.clear()
    env.apply(state, "seat_1", mod.Turn(kind="cure", strain="yellow"), emit)
    assert [(k, vis, d.get("hand")) for k, d, vis in emit.log] == [
        ("action", "public", None), ("private.hand", ("seat_1",), [])]
    emit.log.clear()
    state.pos["seat_3"] = "new_york"
    state.hands["seat_3"] = ["new_york", "atlanta"]
    env.apply(state, "seat_3", mod.Turn(kind="build_station"), emit)
    assert [(k, vis, d.get("hand")) for k, d, vis in emit.log] == [
        ("action", "public", None), ("private.hand", ("seat_3",), ["atlanta"])]
    emit.log.clear()
    env.apply(state, "seat_3", mod.Turn(kind="travel", city="atlanta"), emit)
    assert [k for k, _, _ in emit.log] == ["action"]  # no hand changed: nothing re-sent


async def test_pandemic_every_draw_is_followed_by_the_drawers_private_hand() -> None:
    Pandemic, seats = _contract("pandemic"), ("seat_0", "seat_1", "seat_2", "seat_3")
    for seed in range(3):
        out, log = await _run(Pandemic(), _trial("pandemic", seats, seed),
                              dict.fromkeys(seats, random_seat))
        assert out.status == "completed"
        draws = [i for i, e in enumerate(log) if e.kind == "draw" and not e.data["epidemic"]]
        assert draws
        for i in draws:
            seat = log[i].data["seat"]
            nxt = next(e for e in log[i + 1:] if e.kind not in ("discard",))
            assert nxt.kind == "private.hand" and nxt.vis == (seat,), (seed, nxt)
        assert all(len(e.data["hand"]) <= 7 for e in log if e.kind == "private.hand")
        public = redact(log, "public")
        assert not any(e.kind == "private.hand" for e in public)


# ---- spectator lens (`--lens all`) and the light-first Replay Studio

import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

BIN = Path(sys.executable).parent / "loop"
HARNESS = ROOT / "tests" / "fixtures" / "viewer_harness.js"
NODE = pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
TOKEN = "/mcp/" + "Q" * 40  # a capability URL: must never survive into a page
STUDIO = {"figgie": 4, "mafia": 7, "pandemic": 4, "pit": 4}


def _seal(root: Path, name: str, rows: list[tuple[Any, ...]], metrics: dict[str, Any],
          seats: tuple[str, ...] = ("seat_0", "seat_1")) -> Path:
    """A sealed job through the real store: `(kind, data[, vis[, seat]])` rows."""
    from loop import store
    from loop.core import Outcome

    trial = root / f"20261216-000000-000000-{name}" / "trial-000"
    trial.mkdir(parents=True)
    log = [("trial.start", {"contract": name, "seats": list(seats)}), *rows, ("trial.end", {})]
    with store.EventWriter(trial / store.EVENTS_FILE) as w:
        for i, (kind, data, *rest) in enumerate(log):
            vis = rest[0] if rest else "public"
            w.append(Event(i, kind, data, vis, rest[1] if len(rest) > 1 else None))
    store.write_result(trial, Outcome("completed", None, metrics), {})
    return trial.parent


def _thinking_call(thought: str, tool: str = "bid") -> dict[str, Any]:
    """One `calls.jsonl` row as the native Anthropic route writes it."""
    return {"request": {"model": "m"}, "response": {"content": [
        {"type": "thinking", "thinking": thought, "signature": "s"},
        {"type": "tool_use", "id": "t1", "name": tool, "input": {"amount": 3}}]}}


def _page_data(page: str) -> dict[str, Any]:
    return json.loads(re.search(r'id="loop-data">(.*?)</script>', page, re.S).group(1))


@pytest.fixture
def secret_job(tmp_path: Path) -> Path:
    job = _seal(tmp_path, "duel", [
        ("hand", {"hand": {"ace": 1}}, ("seat_0",)),
        ("action", {"action_id": "seat_0:1", "name": "bid", "payload": {"amount": 3}},
         ("seat_0",), "seat_0"),
        ("hand", {"hand": {"king": 2}}, ("seat_1",)),
        ("dm", {"from": "seat_0", "to": "seat_1", "text": "psst"}, ("seat_0", "seat_1"),
         "seat_0"),
        ("bid", {"seat": "seat_0", "amount": 3, "say": "three!"}),
        ("nature.audit", {"secret": "KERNEL-CANARY"}, "kernel"),
    ], {"pnl_seat_0": 1, "pnl_seat_1": -1})
    seats = job / "trial-000" / "seats"
    (seats / "seat_0").mkdir(parents=True)
    (seats / "seat_0" / "calls.jsonl").write_text(json.dumps(_thinking_call(
        f"I hold the ace; bid low via {TOKEN}")) + "\n")
    (seats / "seat_1").mkdir()
    (seats / "seat_1" / "stdout.log").write_text(json.dumps({"type": "assistant", "message": {
        "id": "m1", "content": [{"type": "thinking", "thinking": "seat_0 is bluffing"}]}}) + "\n")
    return job


def test_all_lens_embeds_every_hand_and_thought_stream_but_never_a_kernel_event(
        secret_job: Path) -> None:
    from loop.export import render_html

    page = render_html(secret_job, "all")
    (trial,) = _page_data(page)["trials"]
    kinds = [e["kind"] for e in trial["events"]]
    assert "nature.audit" not in kinds and "KERNEL-CANARY" not in page
    assert [e["seq"] for e in trial["events"]] == list(range(len(kinds)))  # renumbered 0..N-1
    owners = {e["kind"] + str(e["data"].get("hand", "")): e.get("owners")
              for e in trial["events"] if e["private"]}
    assert owners["hand{'ace': 1}"] == ["seat_0"] and owners["hand{'king': 2}"] == ["seat_1"]
    assert owners["dm"] == ["seat_0", "seat_1"]
    assert all("owners" not in e for e in trial["events"] if not e["private"])
    side = trial["all_sidecars"]
    assert sorted(side) == ["seat_0", "seat_1"] and "sidecars" not in trial
    thought = side["seat_0"]["calls"][0]["response"]["content"][0]["thinking"]
    assert thought.endswith("/mcp/<REDACTED>") and TOKEN not in page  # token-scrubbed
    assert "seat_0 is bluffing" in side["seat_1"]["stdout"][0]
    public = _page_data(render_html(secret_job, "public"))["trials"][0]
    assert "all_sidecars" not in public and not any(e["private"] for e in public["events"])
    assert "bluffing" not in render_html(secret_job, "public")


def test_atif_and_redact_still_refuse_all_and_kernel(secret_job: Path) -> None:
    from loop.export import export_atif, export_trial_atif, render_html

    for lens in ("all", "kernel"):
        with pytest.raises(ValueError):
            export_atif(secret_job, lens)
        with pytest.raises(ValueError):
            export_trial_atif(secret_job / "trial-000", lens)
        with pytest.raises(ValueError):
            redact([Event(0, "x", {}, "public", None)], lens)
    for lens in ("kernel", "everyone", "ALL", "seat:"):
        with pytest.raises(ValueError):
            render_html(secret_job, lens)


def test_view_help_and_docs_name_the_all_lens(tmp_path: Path) -> None:
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    out = subprocess.run([str(BIN), "view", "--help"], capture_output=True, text=True,
                         cwd=tmp_path, env={**__import__("os").environ, "COLUMNS": "200"})
    assert "public | all | seat:<id>" in ansi.sub("", out.stdout), out.stdout
    exp = subprocess.run([str(BIN), "export", "--help"], capture_output=True, text=True,
                         cwd=tmp_path, env={**__import__("os").environ, "COLUMNS": "200"})
    exp_plain = ansi.sub("", exp.stdout)
    assert "all" not in re.sub(r"\ball\b(?= kinds)", "", exp_plain.split("--lens")[1][:60])
    for doc in ("README.md", "llms.txt"):
        assert "--lens all" in (ROOT / doc).read_text() or "| all |" in (ROOT / doc).read_text()


def test_starter_templates_and_version_follow_the_playtest() -> None:
    import tomllib

    from loop import __version__
    from loop.cli import TEMPLATES

    assert __version__ == "0.2.11" == tomllib.loads(
        (ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert TEMPLATES["mafia"][0] == 7 and "seats = 7" in TEMPLATES["mafia"][1]
    assert "v0.2.11" in (ROOT / "README.md").read_text()


def test_studio_page_is_light_first_calm_and_offline() -> None:
    from loop.store import bundled_text

    page = bundled_text("viewer.html", "src/loop/viewer.html")
    root = re.search(r":root\{([^}]*)\}", page).group(1)
    for token in ("--bg:#f8f7f4", "--s1:#fff", "--line:#e7e5e4", "--t1:#1c1917", "--t2:#57534e"):
        assert token in root, token
    assert '[data-theme="dark"]' in page and 'id="theme-btn"' in page and ">Dark</button>" in page
    assert '<html lang="en">' in page and "data-theme=" not in page.split("<style>")[0]
    for tab in (">Story<", ">Charts &amp; Metrics<", ">Raw Log<", ">Agent<", 'id="persp"',
                'id="blurb"', 'id="story"', 'id="thoughts"', 'id="think-btn"'):
        assert tab in page, tab
    lower = page.lower()
    for banned in ("http", "<link", "src=", "innerhtml", "eval(", "xmlns"):
        assert banned not in lower, banned
    assert len(page.splitlines()) <= 1800


def _studio(tmp_path: Path, job: Path, lens: str = "all") -> dict[str, Any]:
    from loop.export import render_html

    page = tmp_path / f"{job.name}-{lens.replace(':', '_')}.html"
    page.write_text(render_html(job, lens), encoding="utf-8")
    out = subprocess.run(["node", str(HARNESS), str(page)], capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def studio_jobs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    cwd, jobs = tmp_path_factory.mktemp("studio"), {}
    for name, seats in STUDIO.items():
        out = subprocess.run([str(BIN), "run", str(EXAMPLES / f"{name}.py"), "-s",
                              f"{seats}@policy:random", "--seed", "3", "--quiet"], cwd=cwd,
                             capture_output=True, text=True, timeout=300)
        assert out.returncode == 0, out.stderr
        jobs[name] = next(p for p in (cwd / "runs").iterdir() if p.name.endswith(f"-{name}"))
    return jobs


@NODE
@pytest.mark.parametrize("name", sorted(STUDIO))
def test_all_hands_play_shows_live_hands_rules_and_a_story_for_each_starter(
        name: str, studio_jobs: dict[str, Path], tmp_path: Path) -> None:
    got = _studio(tmp_path, studio_jobs[name])
    seats = [f"seat_{i}" for i in range(STUDIO[name])]
    assert got["stage"] == name and not got["warnings"] and got["theme"] is None, got["warnings"]
    assert got["title"] and "COMPLETED" not in got["title"]
    blurb = got["blurb"]
    assert blurb and "`" not in blurb and "**" not in blurb, blurb
    assert ("Full rules" in blurb) == (name != "pit")  # Pit's rules are exactly two sentences
    assert len(set(got["frames"])) >= 4  # the table changes as Play steps through the trial
    assert "{\"" not in got["story"] and "Action rejected" not in got["story"], got["story"][:300]
    labels = [p["label"] for p in got["persp"]]
    assert labels == ["All hands", "Public", *seats], labels
    every, public, own = got["persp"][0]["stage"], got["persp"][1]["stage"], got["persp"][2]
    assert "all hands" in every and "public:" in public and "what seat_0 could see" in own["stage"]
    if name == "mafia":  # every secret role is on the table from the first frame
        first = got["frames"][0]
        assert all(r in first for r in ("mafia", "doctor", "detective", "villager")), first
        assert "doctor" not in _studio(tmp_path, studio_jobs[name], "public")["frames"][0]
        assert any("🤫" in f for f in got["frames"])  # the Mafia's night whispers
        assert any("votes for majority — revoting" in f and "needed for majority" in f
                   for f in got["frames"])  # a split ballot shows the tally, then revotes
        assert not any("🤫" in f for f in _studio(tmp_path, studio_jobs[name], "public")["frames"])
    else:  # every hand, on every frame; the public (and one seat's) view hides them again
        assert not any("hand hidden" in f for f in got["frames"][1:])
        dealt = [_studio(tmp_path, studio_jobs[name], lens)["frames"][1]
                 for lens in ("public", "seat:seat_0")]  # Figgie shows all hands once settled
        assert [f.count("hand hidden") for f in dealt] == [len(seats), len(seats) - 1], dealt
        hands = {"figgie": "♠︎", "pit": " · ", "pandemic": "Atlanta"}[name]
        assert hands in got["frames"][-1]


@NODE
def test_live_thought_stream_follows_the_scrubber_and_the_perspective(
        studio_jobs: dict[str, Path], tmp_path: Path) -> None:
    job = tmp_path / studio_jobs["figgie"].name
    shutil.copytree(studio_jobs["figgie"], job)
    seat = job / "trial-000" / "seats" / "seat_0"
    seat.mkdir(parents=True, exist_ok=True)
    seat.joinpath("calls.jsonl").write_text("".join(json.dumps(_thinking_call(
        f"thought {k}: spades look long, bluff the bid", "order")) + "\n" for k in range(80)))
    got = _studio(tmp_path, job)
    assert "💭" in got["thoughts"] and "spades look long" in got["thoughts"]
    early = next(i for i, f in enumerate(got["frames"]) if "💭 thought 0:" in f)
    later = [f for f in got["frames"][early:] if "💭 thought " in f]
    assert len({re.search(r"💭 thought (\d+):", f).group(1) for f in later}) > 1  # it moves on
    assert not any("💭" in f for f in got["frames"][:max(early, 1)][:1])  # nothing before move 1
    by = {p["label"]: p for p in got["persp"]}
    assert "spades look long" in by["seat_0"]["thoughts"]
    assert by["Public"]["thoughts"] == "" and by["seat_1"]["thoughts"] == ""
    seat_page = _studio(tmp_path, job, "seat:seat_0")
    assert "spades look long" in seat_page["thoughts"] and seat_page["persp"] == []


@NODE
@pytest.mark.parametrize(("name", "rows"), [
    ("auction", [("phase.next", {"phase": "auction", "day": 1}),
                 ("phase.next", {"phase": "bidding", "day": 2})]),
    ("commodities", [("table.open", {"pot": 10}), ("book", {"bids": {"oil": ["seat_0", 20]}}),
                     ("round.settled", {"majority_winners": "seat_0", "pnl": 3})]),
    ("epidemic", [("round.end", {"positions": {"seat_0": "x"}, "cubes": {"x": {"red": 1}}})]),
    ("floor", [("floor.open", {"commodities": ["oil", "gas"]}), ("trade", {"seats": "x"}),
               ("hand", {"hand": {"oil": 2}}, ("seat_0",))]),
    ("cards", [("trade", {"buyer": "seat_0", "seller": "seat_1", "suit": "hearts", "price": 3}),
               ("chat", {"seat": "seat_1", "say": "nice try"})]),
])
def test_unrelated_contracts_stay_generic_with_a_story_under_every_lens(
        name: str, rows: list[tuple[Any, ...]], tmp_path: Path) -> None:
    job = _seal(tmp_path, name, rows, {"pnl_seat_0": 1, "pnl_seat_1": -1})
    for lens in ("all", "public"):
        got = _studio(tmp_path, job, lens)
        assert got["stage"] is None and got["stageHidden"] and not got["warnings"], got
        assert got["title"] == f"{name.upper()} · seat_0 +1" and got["story"], got
        assert "{\"" not in got["story"] and "\":" not in got["story"]
    if name == "cards":
        assert "“nice try”" in got["story"]


async def test_mcp_register_exposes_full_phase_action_catalog_for_mafia_and_pit() -> None:
    """MCP freezes tools/list once at connect time, so phase_actions contracts must expose all
    tools up front while await_turn's hint names the tools currently legal in this phase."""
    from loop.core import MediatedPort, seat_port
    from loop.mcp import MCPBridge, _dispatch

    for name, n_seats, expected in (
        ("mafia", 7, {"await_turn", "kill", "save", "investigate", "speak", "vote"}),
        ("pit", 4, {"await_turn", "shout", "counter", "accept", "cancel", "corner"}),
    ):
        env = _contract(name)()
        seats = tuple(f"seat_{i}" for i in range(n_seats))
        port = MediatedPort(env, _trial(name, seats, seed=42))
        await env.start(port.ctx)
        async with MCPBridge() as bridge:
            for sid in seats:
                bridge.register(sid, seat_port(port, sid))
                tok = bridge._tokens[sid]
                listed = await _dispatch(bridge._seats[tok], "tools/list", {})
                assert {t["name"] for t in listed["tools"]} == expected
        await env.close(port.ctx)
