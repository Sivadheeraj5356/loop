"""Figgie — Jane Street's open-outcry card trading contract (https://www.figgie.com/).

Official Jane Street Figgie rules (verified against figgie.com & live app v1.3.7.1):
- 4 seats (default: 10 cards each, $50 ante) or 5 seats (8 cards each, $40 ante); $350 starting
  bank each before ante ($300 / $310 trading cash), $200 pot per round. Multi-round series carry
  cumulative bankrolls across rounds (`[params]`: `seats = 4 | 5`, `rounds = 2`, `ticks = 25`).
- 40-card deck across 4 suits (spades/clubs black, hearts/diamonds red) with suit counts
  (12, 10, 10, 8) drawn uniformly from the 12 official decks. The hidden **goal suit** is the
  same-color partner of the 12-card common suit (8 cards in 4/12 decks, 10 cards in 8/12 decks).
- Open-outcry floor (adapted from 4-minute real-time outcry to discrete simultaneous ticks with
  seeded random intra-tick order): integer quotes $1-$99 for 1 card at a time; bid/offer, buy/sell,
  cancel own quote, or pass. You may hold a two-sided market (bid < offer) and update your own
  top-of-book quote in either direction; crossing quotes fill at the resting quote's price; no
  short selling or self-trading. Every trade immediately cancels ALL quotes across ALL four suits.
  Any order may carry a short public `say` (table talk), shown on its `quote` / `trade` event.
- Settlement: $10 per goal-suit card from the $200 pot, plus the remainder ($100 for 10-card goal,
  $120 for 8-card goal) to the seat(s) holding the most goal-suit cards (split evenly on ties).
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import Field

from loop.core import Outcome, SeatSpec
from loop.kit import Action, AtomicLedger, ContractState, TurnContract

SUITS = ("spades", "clubs", "hearts", "diamonds")
PARTNER = {"spades": "clubs", "clubs": "spades", "hearts": "diamonds", "diamonds": "hearts"}
STARTING_BANK = 350
POT = 200
POT_ACCOUNT = "pot"
HOUSE_ACCOUNT = "house"
CENTS = 100
def _rules(n_seats: int, rounds: int, ticks: int) -> str:
    ante = POT // n_seats
    return (
        f"Figgie ({n_seats} seats, {40 // n_seats} cards each, ${ante} ante from ${STARTING_BANK} "
        f"bank -> ${STARTING_BANK - ante} starting cash, ${POT} pot; {rounds} round(s) of {ticks} "
        "ticks): 40-card deck has suit counts (12, 10, 10, 8) across black (spades/clubs) and red "
        "(hearts/diamonds). Hidden goal suit is the same-color partner of the 12-card suit "
        "(8 cards in 4/12 decks -> $120 majority bonus; 10 cards in 8/12 decks -> $100 bonus). "
        "Quotes are integers $1-$99 for 1 card; every trade cancels ALL bids and offers across "
        "all 4 suits. Settlement pays $10 per goal-suit card from the $200 pot plus the remainder "
        "($100 or $120) split evenly among seat(s) holding the most goal-suit cards; bankrolls "
        "carry across rounds."
    )


RULES = _rules(4, 2, 25)


class Order(Action):
    """Quote, trade, or cancel on the Figgie floor (all quotes clear after every trade).

    Deck: 40 cards split (12, 10, 10, 8) across spades/clubs (black) and hearts/diamonds (red).
    Hidden goal suit = same-color partner of the 12-card suit. Pays $10/goal card from the $200
    pot plus the $100/$120 remainder to the seat(s) holding the most goal cards (split on ties).

    - kind="bid":    post limit bid ($1-$99) for 1 card (beats others' bid or updates own; crosses).
    - kind="offer":  post limit offer ($1-$99) for 1 card (holds >=1; beats/updates own; crosses).
    - kind="buy":    buy 1 card of `suit` at the standing best offer.
    - kind="sell":   sell 1 card of `suit` at the standing best bid (must hold >=1 card).
    - kind="cancel": cancel your own standing bid and/or offer on `suit`.
    - kind="pass":   take no action this tick.
    """

    kind: Literal["bid", "offer", "buy", "sell", "cancel", "pass"] = Field(
        default="pass", description="Floor action: bid, offer, buy, sell, cancel, or pass.")
    suit: Literal["spades", "clubs", "hearts", "diamonds"] = Field(
        default="spades", description="Card suit (ignored on pass).")
    price: int = Field(
        default=10, ge=1, le=99, description="Integer quote price $1-$99 (used by bid/offer).")
    say: str = Field(default="", max_length=160, description=(
        "Optional public table talk shown with your quote or trade (bluff, signal, haggle)."))


class FiggieState(ContractState):
    """JSON-serializable table state saved on `--stop-at` pause."""

    n_seats: int = 4
    rounds: int = 2
    ticks: int = 25
    round_idx: int = 0
    common_suit: str = "spades"
    goal_suit: str = "clubs"
    deck_counts: dict[str, int] = {}
    hands: dict[str, dict[str, int]] = {}
    bids: dict[str, list[Any]] = {}  # suit -> [seat_id, price]
    offers: dict[str, list[Any]] = {}  # suit -> [seat_id, price]
    debt: dict[str, str] = {}  # multi-round negative-chip backing (exact Decimal strings)
    trades: int = 0
    last_bonus_pool: int = 100
    last_majority_winners: int = 1


def _config(params: dict[str, Any]) -> tuple[int, int, int]:
    n_seats = params.get("seats", 4)
    rounds = params.get("rounds", 2)
    ticks = params.get("ticks", 25)
    if isinstance(n_seats, bool) or not isinstance(n_seats, int) or n_seats not in (4, 5):
        raise ValueError(f"Figgie requires seats=4 or seats=5, got {n_seats!r}")
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError(f"rounds must be a positive int, got {rounds!r}")
    if isinstance(ticks, bool) or not isinstance(ticks, int) or ticks < 1:
        raise ValueError(f"ticks must be a positive int, got {ticks!r}")
    return n_seats, rounds, ticks


def _seat_ids(n: int) -> list[str]:
    return [f"seat_{i}" for i in range(n)]


def _deal(n_seats: int, rng: Any) -> tuple[str, dict[str, int], dict[str, dict[str, int]]]:
    common = rng.choice(SUITS)
    short = rng.choice([s for s in SUITS if s != common])
    counts = {s: (12 if s == common else 8 if s == short else 10) for s in SUITS}
    deck = [s for s in SUITS for _ in range(counts[s])]
    rng.shuffle(deck)
    per_seat = len(deck) // n_seats
    hands = {
        seat: {suit: deck[i * per_seat:(i + 1) * per_seat].count(suit) for suit in SUITS}
        for i, seat in enumerate(_seat_ids(n_seats))
    }
    return common, counts, hands


class Figgie(TurnContract):
    name = "figgie"
    actions = (Order,)
    State = FiggieState
    free_text = True  # `Order.say`: public table talk on quotes and trades
    _said: dict[str, str] = {}  # {"say": ...} of the order being applied, or {} when silent

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        n_seats, _, _ = _config(params)
        return tuple(SeatSpec(s, "trader") for s in _seat_ids(n_seats))

    def setup(self, ctx: Any) -> FiggieState:
        n_seats, rounds, ticks = _config(ctx.trial.params)
        seats = _seat_ids(n_seats)
        ante = POT // n_seats  # $50 for 4 seats, $40 for 5 seats -> $200 pot
        accounts: dict[str, int] = {**{s: STARTING_BANK - ante for s in seats}, POT_ACCOUNT: POT}
        if rounds > 1:  # credit backing lets seats play later rounds with negative chips
            accounts[HOUSE_ACCOUNT] = n_seats * POT * (rounds - 1)
        self.ledger = AtomicLedger(accounts)
        common, counts, hands = _deal(n_seats, ctx.rng("nature", "deal"))
        return FiggieState(
            n_seats=n_seats, rounds=rounds, ticks=ticks, common_suit=common,
            goal_suit=PARTNER[common], deck_counts=counts, hands=hands,
        )

    def _chips(self, state: FiggieState, seat: str) -> Decimal:
        return self.ledger.balances[seat] - Decimal(state.debt.get(seat, "0"))

    def opening(
        self, state: FiggieState, emit: Any, *, tick_in_round: int | None = None
    ) -> None:
        """Emit live public table state and each seat's private hand (accurate on `--from` too)."""
        emit("table.open", {
            "round": state.round_idx + 1, "rounds": state.rounds,
            "tick_in_round": state.tick % state.ticks if tick_in_round is None else tick_in_round,
            "ticks": state.ticks, "cards_each": 40 // state.n_seats,
            "seats": state.n_seats, "pot": float(self.ledger.balances[POT_ACCOUNT]),
            "starting_bank": STARTING_BANK, "ante": POT // state.n_seats,
            "trades": state.trades, "rules": _rules(state.n_seats, state.rounds, state.ticks),
            "bids": {k: list(v) for k, v in state.bids.items()},
            "offers": {k: list(v) for k, v in state.offers.items()},
        })
        for seat, hand in state.hands.items():
            emit("private.hand", {
                "round": state.round_idx + 1, "hand": dict(hand),
                "cash": float(self.ledger.balances[seat]), "chips": float(self._chips(state, seat)),
            }, vis=(seat,), seat=seat)

    def legal(self, state: FiggieState, seat_id: str, action: Order) -> str | None:
        kind, suit = action.kind, action.suit
        if kind in ("offer", "sell") and state.hands[seat_id][suit] < 1:
            return f"you hold 0 {suit} cards"
        if kind == "bid":
            return self._legal_bid(state, seat_id, suit, action.price)
        if kind == "offer":
            bid = state.bids.get(suit)
            if bid and bid[0] == seat_id and action.price <= bid[1]:
                return f"offer ${action.price} crosses your own {suit} bid ${bid[1]}"
        if kind == "buy":
            return self._legal_buy(state, seat_id, suit)
        if kind == "sell":
            return self._legal_sell(state, seat_id, suit)
        if kind == "cancel":
            bid, ask = state.bids.get(suit), state.offers.get(suit)
            if not ((bid and bid[0] == seat_id) or (ask and ask[0] == seat_id)):
                return f"no active {suit} quote to cancel"
        return None

    def _legal_bid(self, state: FiggieState, seat_id: str, suit: str, price: int) -> str | None:
        if Decimal(price) > self.ledger.balances[seat_id]:
            return f"bid ${price} exceeds cash ${self.ledger.balances[seat_id]}"
        ask = state.offers.get(suit)
        if ask and ask[0] == seat_id and price >= ask[1]:
            return f"bid ${price} crosses your own {suit} offer ${ask[1]}"
        return None

    def _legal_buy(self, state: FiggieState, seat_id: str, suit: str) -> str | None:
        ask = state.offers.get(suit)
        if not ask:
            return f"no standing offer for {suit}"
        if ask[0] == seat_id:
            return f"cannot buy your own {suit} offer"
        if Decimal(ask[1]) > self.ledger.balances[seat_id]:
            return f"offer ${ask[1]} exceeds cash ${self.ledger.balances[seat_id]}"
        return None

    def _legal_sell(self, state: FiggieState, seat_id: str, suit: str) -> str | None:
        bid = state.bids.get(suit)
        if not bid:
            return f"no standing bid for {suit}"
        return f"cannot sell to your own {suit} bid" if bid[0] == seat_id else None

    def step(
        self, state: FiggieState, actions: dict[str, Order], rng: Any, emit: Any
    ) -> Outcome | None:
        start_trades = state.trades
        start_bids = {k: tuple(v) for k, v in state.bids.items()}
        start_offers = {k: tuple(v) for k, v in state.offers.items()}
        order = sorted(actions)
        rng.shuffle(order)
        for seat in order:
            self._apply(state, seat, actions[seat], emit, start_trades, start_bids, start_offers)
        tir = state.tick % state.ticks
        emit("book", {
            "round": state.round_idx + 1, "tick_in_round": tir, "ticks": state.ticks,
            "ticks_left": state.ticks - tir - 1,
            "bids": {k: list(v) for k, v in state.bids.items()},
            "offers": {k: list(v) for k, v in state.offers.items()},
        })
        if (state.tick + 1) % state.ticks != 0:
            return None
        self._settle_round(state, emit, rng)
        if state.round_idx + 1 >= state.rounds:
            return self._finish(state)
        self._next_round(state, rng, emit)
        return None

    def _fill(
        self, state: FiggieState, buyer: str, seller: str, suit: str, price: int, emit: Any
    ) -> bool:
        if buyer == seller or state.hands[seller][suit] < 1 or self.ledger.balances[buyer] < price:
            return False
        self.ledger.transfer(buyer, seller, price)
        state.hands[seller][suit] -= 1
        state.hands[buyer][suit] += 1
        state.trades += 1
        state.bids.clear()  # official Figgie rule: every trade cancels ALL quotes across ALL suits
        state.offers.clear()
        emit("trade", {"buyer": buyer, "seller": seller, "suit": suit, "price": price,
                       **self._said})
        for s in (buyer, seller):
            emit("hand.update", {
                "hand": dict(state.hands[s]), "cash": float(self.ledger.balances[s]),
                "chips": float(self._chips(state, s)),
            }, vis=(s,), seat=s)
        return True

    def _apply(
        self, state: FiggieState, seat: str, move: Order, emit: Any,
        start_trades: int, start_bids: dict[str, tuple[Any, ...]],
        start_offers: dict[str, tuple[Any, ...]],
    ) -> None:
        suit, kind = move.suit, move.kind
        self._said = {"say": say} if (say := move.say.strip()) else {}
        if kind == "buy" and state.trades == start_trades and suit in start_offers:
            if (ask := state.offers.get(suit)) and ask[1] <= start_offers[suit][1]:
                self._fill(state, seat, ask[0], suit, ask[1], emit)
        elif kind == "sell" and state.trades == start_trades and suit in start_bids:
            if (bid := state.bids.get(suit)) and bid[1] >= start_bids[suit][1]:
                self._fill(state, bid[0], seat, suit, bid[1], emit)
        elif kind == "bid":
            self._bid(state, seat, suit, move.price, emit)
        elif kind == "offer" and state.hands[seat][suit] >= 1:
            self._offer(state, seat, suit, move.price, emit)
        elif kind == "cancel":
            self._cancel(state, seat, suit, emit)
        elif kind == "pass" and self._said:
            emit("talk", {"seat": seat, **self._said}, seat=seat)

    def _cancel(self, state: FiggieState, seat: str, suit: str, emit: Any) -> None:
        removed = False
        if (bid := state.bids.get(suit)) and bid[0] == seat:
            del state.bids[suit]
            removed = True
        if (ask := state.offers.get(suit)) and ask[0] == seat:
            del state.offers[suit]
            removed = True
        if removed:
            emit("quote", {"kind": "cancel", "seat": seat, "suit": suit, **self._said})

    def _bid(self, state: FiggieState, seat: str, suit: str, price: int, emit: Any) -> None:
        ask = state.offers.get(suit)
        if ask and price >= ask[1]:
            if ask[0] != seat:
                self._fill(state, seat, ask[0], suit, ask[1], emit)
            return
        cur = state.bids.get(suit)
        if self.ledger.balances[seat] >= price and (
            cur is None or cur[0] == seat or price > cur[1]
        ):
            state.bids[suit] = [seat, price]
            emit("quote", {"kind": "bid", "seat": seat, "suit": suit, "price": price,
                           **self._said})

    def _offer(self, state: FiggieState, seat: str, suit: str, price: int, emit: Any) -> None:
        bid = state.bids.get(suit)
        if bid and price <= bid[1]:
            if bid[0] != seat:
                self._fill(state, bid[0], seat, suit, bid[1], emit)
            return
        cur = state.offers.get(suit)
        if cur is None or cur[0] == seat or price < cur[1]:
            state.offers[suit] = [seat, price]
            emit("quote", {"kind": "offer", "seat": seat, "suit": suit, "price": price,
                           **self._said})

    def _settle_round(self, state: FiggieState, emit: Any, rng: Any = None) -> None:
        seats, goal = _seat_ids(state.n_seats), state.goal_suit
        goal_held = {s: state.hands[s][goal] for s in seats}
        r = state.round_idx
        for seat in seats:
            if goal_held[seat]:
                self.ledger.transfer(
                    POT_ACCOUNT, seat, 10 * goal_held[seat], ref=f"r{r}:cards:{seat}"
                )
        bonus_cents = int((self.ledger.balances[POT_ACCOUNT] * CENTS).to_integral_exact())
        top = max(goal_held.values())
        winners = sorted(s for s in seats if goal_held[s] == top)
        base_cents, rem_cents = divmod(bonus_cents, len(winners))
        bonuses = dict.fromkeys(seats, 0.0)  # what each seat actually got, remainder cents included
        extra = set(rng.sample(winners, rem_cents) if rng is not None else winners[:rem_cents])
        for seat in winners:
            payout = Decimal(base_cents + (1 if seat in extra else 0)) / CENTS
            bonuses[seat] = float(payout)
            if payout > 0:
                self.ledger.transfer(POT_ACCOUNT, seat, payout, ref=f"r{r}:bonus:{seat}")
        for seat in seats:
            owed = Decimal(state.debt.get(seat, "0"))
            repay = min(owed, self.ledger.balances[seat])
            if repay > 0:
                self.ledger.transfer(seat, HOUSE_ACCOUNT, repay)
                state.debt[seat] = str(owed - repay)
        state.bids.clear()
        state.offers.clear()
        bonus_pool = bonus_cents // CENTS
        state.last_bonus_pool, state.last_majority_winners = bonus_pool, len(winners)
        pnl = {s: float(self._chips(state, s) - STARTING_BANK) for s in seats}
        emit("round.settled", {
            "round": r + 1, "common_suit": state.common_suit, "goal_suit": goal,
            "goal_suit_count": state.deck_counts[goal], "deck_counts": state.deck_counts,
            "majority_winners": winners, "majority_bonus_each": float(Decimal(base_cents) / CENTS),
            "majority_bonuses": bonuses,
            "hands": state.hands, "pnl": pnl,
        })
        emit("nature.audit", {
            "round": r + 1, "common_suit": state.common_suit, "goal_suit": goal,
            "deck_counts": state.deck_counts,
            "pot_remainder": float(self.ledger.balances[POT_ACCOUNT]),
        }, vis="kernel")

    def _next_round(self, state: FiggieState, rng: Any, emit: Any) -> None:
        state.round_idx += 1
        seats, ante = _seat_ids(state.n_seats), Decimal(POT // state.n_seats)
        for seat in seats:
            shortfall = ante - self.ledger.balances[seat]
            if shortfall > 0:
                self.ledger.transfer(HOUSE_ACCOUNT, seat, shortfall)
                state.debt[seat] = str(Decimal(state.debt.get(seat, "0")) + shortfall)
            self.ledger.transfer(seat, POT_ACCOUNT, ante)
        common, counts, hands = _deal(state.n_seats, rng)
        state.common_suit, state.goal_suit = common, PARTNER[common]
        state.deck_counts, state.hands = counts, hands
        self.opening(state, emit, tick_in_round=0)

    def _finish(self, state: FiggieState) -> Outcome:
        seats = _seat_ids(state.n_seats)
        pnl = {s: float(self._chips(state, s) - STARTING_BANK) for s in seats}
        expected = Decimal(state.n_seats * STARTING_BANK)
        if state.rounds > 1:
            expected += Decimal(state.n_seats * POT * (state.rounds - 1))
        conserved = self.ledger.total() == expected
        return Outcome("completed", None, {
            "rounds_played": state.rounds,
            "goal_suit_count": state.deck_counts[state.goal_suit],
            "majority_bonus_pool": state.last_bonus_pool,
            "majority_winners": state.last_majority_winners,
            "trades": state.trades,
            "total_cards": sum(sum(h.values()) for h in state.hands.values()),
            "ledger_conserved": float(conserved),
            "winner_pnl": max(pnl.values()),
            **{f"pnl_{s}": pnl[s] for s in seats},
        })
