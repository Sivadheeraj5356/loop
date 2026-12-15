"""Pit — the Chicago Board of Trade trading-floor card game (Parker Brothers, 1904), played live.

A `LiveContract`: there are no turns. Every seat shouts at once and each action lands the moment
it arrives, exactly like the real pit. `[params]`: `seats = 3..5` (default 4), `duration_s = 30.0`
(wall-clock floor), `max_actions = 60` (an action cap so `policy:random` runs end in under 1s).
- One commodity per seat (`wheat`, `corn`, `oats`, `barley`, `rye`), 9 cards each, shuffled and
  dealt 9 to every seat in secret (`vis=(seat,)`).
- `bid(count, commodity)`: shout "two! two!" offering `count` (1..4) cards of ONE commodity from
  your hand. Only the count is public; the suit stays secret. A new shout replaces your old one.
- If another seat already has an open shout for the same `count`, the two trade those cards
  instantly, blind (public `trade` with both seats and the count, private `hand.update` to each).
- `cancel()` withdraws your open shout. `corner()` rings the bell once you hold all 9 cards of one
  commodity: the first corner wins. No corner by the bell (`duration_s`/`max_actions`): no winner.

    loop run examples/pit.py -s 4@policy:random --seed 7
    loop run examples/pit.py -s 4@policy:random --stop-at action=20   # pause: writes state.json
    loop run examples/pit.py -s 4@policy:random --from runs/<job>/trial-000
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from loop.core import Outcome, SeatSpec
from loop.kit import Action, ContractState, LiveContract

COMMODITIES = ("wheat", "corn", "oats", "barley", "rye")
CARDS = 9  # per commodity, and per hand
Commodity = Literal["wheat", "corn", "oats", "barley", "rye"]


class Bid(Action):
    """Shout an offer to trade `count` cards of one commodity from your hand (the suit stays
    secret). It fills at once against any other seat's open shout of the same count."""
    count: int = Field(ge=1, le=4, description="How many cards to trade (all one commodity)")
    commodity: Commodity = Field(description="Which of your commodities to give away")


class Cancel(Action):
    """Withdraw your open shout."""


class Corner(Action):
    """Ring the bell: you hold all 9 cards of one commodity. The first corner wins the game."""


class PitState(ContractState):
    hands: dict[str, dict[str, int]] = {}  # seat -> commodity -> cards held (private)
    shouts: dict[str, list[Any]] = {}  # seat -> [count, commodity], oldest first (suit private)
    trades: int = 0
    shouts_made: int = 0


def _seat_count(params: dict[str, Any]) -> int:
    n = params.get("seats", 4)
    if type(n) is not int or not 3 <= n <= len(COMMODITIES):
        raise ValueError(f"pit seats must be 3..{len(COMMODITIES)}, got {n!r}")
    return n


class Pit(LiveContract):
    name = "pit"
    actions, State = (Bid, Cancel, Corner), PitState
    duration_s, max_actions = 30.0, 60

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
        emit("floor.open", {"commodities": list(next(iter(state.hands.values()))),
                            "cards_each": CARDS, "duration_s": self.duration_s,
                            "max_actions": self.max_actions})
        for seat, hand in state.hands.items():
            emit("hand", {"hand": hand, "open_shout": state.shouts.get(seat)}, vis=(seat,))

    def legal(self, state: PitState, seat_id: str, action: Any) -> str | None:
        hand = state.hands[seat_id]
        if isinstance(action, Bid) and (held := hand.get(action.commodity, 0)) < action.count:
            return f"you hold {held} {action.commodity}, not {action.count}"
        if isinstance(action, Cancel) and seat_id not in state.shouts:
            return "you have no open shout to cancel"
        if isinstance(action, Corner) and CARDS not in hand.values():
            return f"a corner needs all {CARDS} cards of one commodity"
        return None

    def on_action(self, state: PitState, seat_id: str, action: Any, rng: Any,
                  emit: Any) -> Outcome | None:
        if isinstance(action, Corner):
            suit = next(c for c, k in state.hands[seat_id].items() if k == CARDS)
            emit("bell", {"seat": seat_id, "commodity": suit})
            return self._result(state, seat_id, f"{seat_id} cornered {suit}")
        state.shouts.pop(seat_id, None)
        if isinstance(action, Cancel):
            emit("cancel", {"seat": seat_id})
            return None
        state.shouts_made += 1
        emit("shout", {"seat": seat_id, "count": action.count})  # the suit stays secret
        match = next((s for s, (k, _) in state.shouts.items() if k == action.count), None)
        if match is None:
            state.shouts[seat_id] = [action.count, action.commodity]
            return None
        _, theirs = state.shouts.pop(match)
        self._swap(state, emit, (seat_id, action.commodity), (match, theirs), action.count)
        return None

    def _swap(self, state: PitState, emit: Any, a: tuple[str, str], b: tuple[str, str],
              count: int) -> None:
        state.trades += 1
        emit("trade", {"seats": [a[0], b[0]], "count": count})
        for (seat, gave), (other, got) in ((a, b), (b, a)):
            state.hands[seat][gave] -= count
            state.hands[seat][got] += count
            emit("hand.update", {"hand": state.hands[seat], "gave": gave, "got": got,
                                 "count": count, "with": other}, vis=(seat,))

    def on_timeout(self, state: PitState, rng: Any, emit: Any) -> Outcome:
        emit("floor.close", {"trades": state.trades})  # time is up: no corner
        return self._result(state, None, "the floor closed without a corner")

    def _result(self, state: PitState, winner: str | None, reason: str) -> Outcome:
        seats = list(state.hands)
        metrics: dict[str, Any] = {
            "winner": seats.index(winner) if winner else -1, "cornered": int(winner is not None),
            "trades": state.trades, "shouts": state.shouts_made,
            "actions": state.tick + (winner is not None)}  # a corner is counted before `tick`
        metrics |= {f"best_suit_{s}": max(state.hands[s].values()) for s in seats}
        return Outcome("completed", None, metrics, reason)
