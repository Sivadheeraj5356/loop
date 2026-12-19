"""Pit — the Chicago Board of Trade trading-floor card game (Parker Brothers, 1904), played live.

A `LiveContract`: there are no turns. Every seat shouts at once and each action lands the moment
it arrives, exactly like the real pit. `[params]`: `seats = 3..5` (default 4), `duration_s = 90.0`
(wall-clock floor), `max_actions = 120` (an action cap so `policy:random` runs end in about 1s).
- One commodity per seat (`wheat`, `corn`, `oats`, `barley`, `rye`), 9 cards each, shuffled and
  dealt 9 to every seat in secret (`vis=(seat,)`).
- Every move may carry a short public `say` (floor talk, `free_text = True`).
- `shout(count, commodity)`: offer `count` (1..4) cards of ONE commodity; only the count is
  public, the suit stays secret. It replaces your old shout and fills at once, blind, against any
  other open shout of the same count.
- `counter(target_seat, count, commodity)`: a targeted, possibly partial, counter-offer to an
  open shout (3 against their 4). `accept(target_seat, commodity)` takes that seat's counter
  addressed to you (or else its open shout): both swap the offered count, and every open offer of
  both traders is cleared (public `trade` with both seats and the count, private `hand.update`).
- `cancel()` withdraws your shout and counter. `corner()` rings the bell once you hold all 9
  cards of one commodity: the first corner wins. No corner by the bell (`duration_s` /
  `max_actions`): no winner.

    loop run pit -s 4@policy:random --seed 7
    loop run pit -s 4@policy:random --stop-at action=20   # pause: writes state.json
    loop run pit -s 4@policy:random --from runs/<job>/trial-000
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from loop.core import ActionSpec, Outcome, SeatSpec
from loop.kit import Action, ContractState, LiveContract

COMMODITIES = ("wheat", "corn", "oats", "barley", "rye")
CARDS = 9  # per commodity, and per hand
Commodity = Literal["wheat", "corn", "oats", "barley", "rye"]
SeatId = Literal["seat_0", "seat_1", "seat_2", "seat_3", "seat_4"]
def _rules(commodities: tuple[str, ...] | list[str], duration_s: float, max_actions: int) -> str:
    n = len(commodities)
    return (
        f"Pit ({n} traders, commodities {', '.join(commodities)}, {CARDS} cards each; floor "
        f"closes after {max_actions} actions or {duration_s:g}s): shout a count (1 to 4) of one "
        "commodity to trade blind on matching counts, counter another shout with a smaller or "
        "equal count while keeping your own shout active, accept an offer, or cancel yours. First "
        f"trader with all {CARDS} cards of one commodity calls a corner, rings the bell and wins.")


RULES = _rules(COMMODITIES[:4], 90.0, 120)


def _say() -> Any:
    return Field("", max_length=160, description="Optional public floor talk with this move")


class Shout(Action):
    """Shout an open offer of `count` cards of one commodity from your hand (the suit stays
    secret). It replaces your old shout and fills at once against any other shout of that count."""
    count: int = Field(ge=1, le=4, description="How many cards to trade (all one commodity)")
    commodity: Commodity = Field(description="Which of your commodities to give away")
    say: str = _say()


class Counter(Action):
    """Counter another seat's open shout with `count` cards (up to their count) of one of your
    commodities; they may accept it. Replaces your previous counter."""
    target_seat: SeatId = Field(description="The seat whose open shout you counter")
    count: int = Field(ge=1, le=4, description="Cards offered, at most their shouted count")
    commodity: Commodity = Field(description="Which of your commodities to give away")
    say: str = _say()


class Accept(Action):
    """Accept `target_seat`'s counter-offer to you (or else its open shout): you give its count of
    `commodity` and get its offered cards."""
    target_seat: SeatId = Field(description="The seat whose counter or shout you accept")
    commodity: Commodity = Field(description="Which of your commodities to give in return")
    say: str = _say()


class Cancel(Action):
    """Withdraw your open shout and counter-offer."""
    say: str = _say()


class Corner(Action):
    """Ring the bell: you hold all 9 cards of one commodity. The first corner wins the game."""
    commodity: Commodity = Field(description="The commodity you hold all 9 cards of")
    say: str = _say()


class PitState(ContractState):
    hands: dict[str, dict[str, int]] = {}  # seat -> commodity -> cards held (private)
    shouts: dict[str, list[Any]] = {}  # seat -> [count, commodity], oldest first (suit private)
    counters: dict[str, list[Any]] = {}  # seat -> [target, count, commodity] (suit private)
    trades: int = 0
    shouts_made: int = 0
    counters_made: int = 0


def _seat_count(params: dict[str, Any]) -> int:
    n = params.get("seats", 4)
    if type(n) is not int or not 3 <= n <= len(COMMODITIES):
        raise ValueError(f"pit seats must be 3..{len(COMMODITIES)}, got {n!r}")
    return n


def _offer_to(state: PitState, seat_id: str, target: str) -> list[Any] | None:
    """[count, commodity] `target` offers `seat_id`: its counter to them first, else its shout."""
    counter = state.counters.get(target)
    if counter and counter[0] == seat_id:
        return counter[1:]
    return state.shouts.get(target)


def _counter_error(state: PitState, seat_id: str, action: Counter) -> str | None:
    shout = state.shouts.get(action.target_seat)
    if action.target_seat == seat_id or shout is None:
        return f"{action.target_seat} has no open shout you can counter"
    return f"counter at most their {shout[0]} cards" if action.count > shout[0] else None


def _narrowed(spec: ActionSpec, commodities: list[str], seats: list[str]) -> ActionSpec:
    """Trial-static schema tightening: only commodities dealt and seats seated in this trial."""
    props = dict(spec.json_schema["properties"])
    if "commodity" in props:
        props["commodity"] = {**props["commodity"], "enum": commodities}
    if "target_seat" in props:
        props["target_seat"] = {**props["target_seat"], "enum": seats}
    return ActionSpec(spec.name, spec.description, {**spec.json_schema, "properties": props})


class Pit(LiveContract):
    name = "pit"
    actions, State = (Shout, Counter, Accept, Cancel, Corner), PitState
    duration_s, max_actions = 90.0, 120
    free_text = True  # every move may carry public floor talk (`say`)

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:  # a quiet trader is legal
        return tuple(SeatSpec(f"seat_{i}", "trader", "env_managed")
                     for i in range(_seat_count(params)))

    def setup(self, ctx: Any) -> PitState:
        params = ctx.trial.params
        self.duration_s = float(params.get("duration_s", type(self).duration_s))
        self.max_actions = int(params.get("max_actions", type(self).max_actions))
        n = _seat_count(params)
        deck = [c for c in COMMODITIES[:n] for _ in range(CARDS)]
        ctx.rng("deal", 0).shuffle(deck)
        hands = {f"seat_{i}": dict.fromkeys(COMMODITIES[:n], 0) for i in range(n)}
        for i, card in enumerate(deck):
            hands[f"seat_{i // CARDS}"][card] += 1
        return PitState(hands=hands)

    def opening(self, state: PitState, emit: Any) -> None:  # re-runs on --from: never re-deals
        commodities = list(next(iter(state.hands.values())))
        emit("floor.open", {"commodities": commodities, "seats": len(state.hands),
                            "cards_each": CARDS, "duration_s": self.duration_s,
                            "max_actions": self.max_actions,
                            "rules": _rules(commodities, self.duration_s, self.max_actions)})
        for seat, hand in state.hands.items():
            emit("hand", {"hand": hand, "open_shout": state.shouts.get(seat),
                          "open_counter": state.counters.get(seat)}, vis=(seat,))

    def phase_actions(self, state: PitState, seat_id: str) -> tuple[type[Action], ...]:
        """Offer only moves that can land now, so `policy:random` seats rarely roll a dud."""
        others = [s for s in state.shouts if s != seat_id]
        offered = others or [s for s, c in state.counters.items() if c[0] == seat_id]
        return (Shout, *((Counter,) if others else ()), *((Accept,) if offered else ()),
                *((Cancel,) if seat_id in state.shouts or seat_id in state.counters else ()),
                *((Corner,) if CARDS in state.hands[seat_id].values() else ()))

    def catalog(self) -> tuple[ActionSpec, ...]:
        specs = super().catalog()
        if not hasattr(self, "state"):
            return specs
        commodities = list(next(iter(self.state.hands.values())))
        return tuple(_narrowed(s, commodities, sorted(self.state.hands)) for s in specs)

    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]:
        """Live tools, trial-statically narrowed to dealt commodities and other seats."""
        specs = super().action_specs(seat_id)
        if not hasattr(self, "state"):  # the class catalog: nothing dealt yet
            return specs
        commodities = list(next(iter(self.state.hands.values())))
        others = [s for s in sorted(self.state.hands) if s != seat_id]
        return tuple(_narrowed(spec, commodities, others) for spec in specs)

    def legal(self, state: PitState, seat_id: str, action: Any) -> str | None:
        if isinstance(action, Cancel):
            mine = seat_id in state.shouts or seat_id in state.counters
            return None if mine else "you have no open shout or counter to cancel"
        held = state.hands[seat_id].get(action.commodity, 0)
        if isinstance(action, Corner):
            return None if held == CARDS else f"a corner needs all {CARDS} {action.commodity}"
        if isinstance(action, Counter) and (error := _counter_error(state, seat_id, action)):
            return error
        if isinstance(action, Accept):
            offer = _offer_to(state, seat_id, action.target_seat)
            if action.target_seat == seat_id or offer is None:
                return f"{action.target_seat} has no open offer for you to accept"
            count = offer[0]
        else:
            count = action.count
        return f"you hold {held} {action.commodity}, not {count}" if held < count else None

    def on_action(self, state: PitState, seat_id: str, action: Any, rng: Any,
                  emit: Any) -> Outcome | None:
        say = action.say.strip()
        if isinstance(action, Corner):
            emit("bell", {"seat": seat_id, "commodity": action.commodity, "say": say})
            return self._result(state, seat_id, f"{seat_id} cornered {action.commodity}")
        if isinstance(action, Cancel):
            state.shouts.pop(seat_id, None)
            state.counters = {s: c for s, c in state.counters.items()
                              if s != seat_id and c[0] != seat_id}
            emit("cancel", {"seat": seat_id, "say": say})
        elif isinstance(action, Counter):
            state.counters_made += 1
            state.counters[seat_id] = [action.target_seat, action.count, action.commodity]
            emit("counter", {"seat": seat_id, "target": action.target_seat,
                             "count": action.count, "say": say})  # the suit stays secret
        elif isinstance(action, Accept):
            count, theirs = _offer_to(state, seat_id, action.target_seat)
            self._swap(state, emit, (seat_id, action.commodity), (action.target_seat, theirs),
                       count, say)
        else:
            self._shout(state, seat_id, action, say, emit)
        return None

    def _shout(self, state: PitState, seat_id: str, action: Shout, say: str, emit: Any) -> None:
        state.shouts.pop(seat_id, None)
        state.counters = {s: c for s, c in state.counters.items() if c[0] != seat_id}
        state.shouts_made += 1
        emit("shout", {"seat": seat_id, "count": action.count, "say": say})  # suit stays secret
        match = next((s for s, (k, _) in state.shouts.items() if k == action.count), None)
        if match is None:
            state.shouts[seat_id] = [action.count, action.commodity]
        else:
            self._swap(state, emit, (seat_id, action.commodity), (match, state.shouts[match][1]),
                       action.count, say)

    def _swap(self, state: PitState, emit: Any, a: tuple[str, str], b: tuple[str, str],
              count: int, say: str) -> None:
        state.trades += 1
        emit("trade", {"seats": [a[0], b[0]], "count": count, "say": say})
        for (seat, gave), (other, got) in ((a, b), (b, a)):
            state.hands[seat][gave] -= count
            state.hands[seat][got] += count
            emit("hand.update", {"hand": state.hands[seat], "gave": gave, "got": got,
                                 "count": count, "with": other}, vis=(seat,))
        traded = {a[0], b[0]}  # every offer by or to either trader is now stale
        state.shouts = {s: o for s, o in state.shouts.items() if s not in traded}
        state.counters = {s: c for s, c in state.counters.items()
                          if s not in traded and c[0] not in traded}

    def on_timeout(self, state: PitState, rng: Any, emit: Any) -> Outcome:
        emit("floor.close", {"trades": state.trades})  # time is up: no corner
        return self._result(state, None, "the floor closed without a corner")

    def _result(self, state: PitState, winner: str | None, reason: str) -> Outcome:
        seats = list(state.hands)
        metrics: dict[str, Any] = {
            "winner": seats.index(winner) if winner else -1, "cornered": int(winner is not None),
            "trades": state.trades, "shouts": state.shouts_made, "counters": state.counters_made,
            "actions": state.tick + (winner is not None)}  # a corner is counted before `tick`
        metrics |= {f"best_suit_{s}": max(state.hands[s].values()) for s in seats}
        return Outcome("completed", None, metrics, reason)
