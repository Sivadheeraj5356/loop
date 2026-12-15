"""Figgie — Jane Street's open-outcry card trading contract (https://www.figgie.com/).

Terminology: in `loop`, executable multi-agent games/mechanisms are **contracts** (never "sims"
or "simulations"). Each run executes sealed **trials** across **seats** with lens-enforced privacy.

Discrete-tick adaptation of official Jane Street Figgie rules:
- 4 seats (default: 10 cards each, $50 ante) or 5 seats (8 cards each, $40 ante); $350 bank each,
  $200 pot. Override via `[params]` in `contract.toml` (`seats = 4 | 5`, `rounds = 20`).
- 40-card deck across 4 suits (spades/clubs black, hearts/diamonds red) with suit counts
  (12, 10, 10, 8) drawn uniformly from the 12 official decks. The hidden **goal suit** is the
  same-color partner of the 12-card common suit (8 or 10 cards; worth $10/card at settlement).
- Open-outcry floor (simultaneous ticks, seeded random intra-tick order): post tighter bids/offers
  or hit standing quotes for 1 card at a time. Every trade clears ALL bids and offers across ALL
  four suits.
- Settlement: $10 per goal-suit card from the $200 pot, plus the remainder ($100 or $120) as a
  majority bonus to the seat(s) holding the most goal-suit cards (split evenly on ties).
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import Field

from loop.core import Outcome, SeatSpec
from loop.kit import Action, AtomicLedger, TickKit, TickState

SUITS = ("spades", "clubs", "hearts", "diamonds")
PARTNER = {"spades": "clubs", "clubs": "spades", "hearts": "diamonds", "diamonds": "hearts"}
STARTING_BANK = 350
POT = 200
POT_ACCOUNT = "pot"
MICROS = 10**6


class Order(Action):
    """Quote or trade one card on the Figgie floor (all quotes clear after every trade).

    Deck: 40 cards split (12, 10, 10, 8) across spades/clubs (black) and hearts/diamonds (red).
    The hidden goal suit is the same-color partner of the 12-card common suit. At settlement each
    goal-suit card pays $10 from the $200 pot, and the remaining $100/$120 pot goes to the seat(s)
    with the most goal-suit cards (split evenly on ties).

    - kind="bid":   post a limit bid at `price` for 1 card (beats standing bid; crosses ask <= p).
    - kind="offer": post a limit offer at `price` for 1 card (holds >=1; beats ask; crosses >= p).
    - kind="buy":   hit the standing best offer for 1 card of `suit`.
    - kind="sell":  hit the standing best bid for 1 card of `suit` (must hold >=1 card).
    - kind="pass":  take no action this tick.
    """

    kind: Literal["bid", "offer", "buy", "sell", "pass"] = Field(
        default="pass", description="Floor action: bid, offer, buy, sell, or pass.")
    suit: Literal["spades", "clubs", "hearts", "diamonds"] = Field(
        default="spades", description="Card suit (ignored on pass).")
    price: int = Field(
        default=10, ge=1, le=200, description="Whole-dollar quote price (used by bid/offer).")


class FiggieState(TickState):
    """JSON-serializable table state saved on `--stop-at` pause."""

    n_seats: int = 4
    rounds: int = 20
    common_suit: str = "spades"
    goal_suit: str = "clubs"
    deck_counts: dict[str, int] = {}
    hands: dict[str, dict[str, int]] = {}
    bids: dict[str, list[Any]] = {}  # suit -> [seat_id, price]
    offers: dict[str, list[Any]] = {}  # suit -> [seat_id, price]
    trades: int = 0


def _config(params: dict[str, Any]) -> tuple[int, int]:
    n_seats = params.get("seats", 4)
    rounds = params.get("rounds", 20)
    if isinstance(n_seats, bool) or not isinstance(n_seats, int) or n_seats not in (4, 5):
        raise ValueError(f"Figgie requires seats=4 or seats=5, got {n_seats!r}")
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError(f"rounds must be a positive int, got {rounds!r}")
    return n_seats, rounds


def _seat_ids(n: int) -> list[str]:
    return [f"seat_{i}" for i in range(n)]


class Figgie(TickKit):
    name = "figgie"
    actions = (Order,)
    State = FiggieState
    # free_text = True  # uncomment only if adding PublicBoard() or PrivateDMs() table chat

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        n_seats, _ = _config(params)
        return tuple(SeatSpec(s, "trader") for s in _seat_ids(n_seats))

    def setup(self, ctx: Any) -> FiggieState:
        n_seats, rounds = _config(ctx.trial.params)
        seats = _seat_ids(n_seats)
        ante = POT // n_seats  # $50 for 4 seats, $40 for 5 seats -> $200 pot
        self.ledger = AtomicLedger({**{s: STARTING_BANK - ante for s in seats}, POT_ACCOUNT: POT})
        # Optional helpers (see `loop kit`):
        # self.board = PublicBoard("template", {"call": {"suit": list(SUITS)}})
        # self.dms = PrivateDMs()  # requires free_text = True

        rng = ctx.rng("nature", "deal")
        common = rng.choice(SUITS)
        short = rng.choice([s for s in SUITS if s != common])
        counts = {s: (12 if s == common else 8 if s == short else 10) for s in SUITS}
        deck = [s for s in SUITS for _ in range(counts[s])]
        rng.shuffle(deck)
        per_seat = len(deck) // n_seats
        hands = {
            seat: {suit: deck[i * per_seat:(i + 1) * per_seat].count(suit) for suit in SUITS}
            for i, seat in enumerate(seats)
        }
        return FiggieState(
            n_seats=n_seats, rounds=rounds, common_suit=common, goal_suit=PARTNER[common],
            deck_counts=counts, hands=hands,
        )

    def opening(self, state: FiggieState, emit: Any) -> None:
        """Emit live public table state and each seat's private hand (accurate on `--from` too)."""
        emit("table.open", {
            "round": state.tick, "rounds": state.rounds, "seats": state.n_seats,
            "pot": float(self.ledger.balances[POT_ACCOUNT]), "starting_bank": STARTING_BANK,
            "ante": POT // state.n_seats, "trades": state.trades,
            "rules": (
                "40-card deck has suit counts (12, 10, 10, 8) across black (spades/clubs) and red "
                "(hearts/diamonds). Hidden goal suit is the same-color partner of the 12-card suit."
                " Every trade cancels ALL bids and offers across all four suits. Settlement pays "
                "$10 per goal-suit card from the pot plus the remainder ($100 or $120) split "
                "evenly among seat(s) holding the most goal-suit cards."
            ),
            "bids": {k: list(v) for k, v in state.bids.items()},
            "offers": {k: list(v) for k, v in state.offers.items()},
        })
        for seat, hand in state.hands.items():
            emit("private.hand", {
                "hand": dict(hand), "cash": float(self.ledger.balances[seat]),
            }, vis=(seat,), seat=seat)

    def legal(self, state: FiggieState, seat_id: str, action: Order) -> str | None:
        kind, suit = action.kind, action.suit
        if kind in ("offer", "sell") and state.hands[seat_id][suit] < 1:
            return f"you hold 0 {suit} cards"
        if kind == "bid" and Decimal(action.price) > self.ledger.balances[seat_id]:
            return f"bid ${action.price} exceeds cash ${self.ledger.balances[seat_id]}"
        if kind == "buy":
            ask = state.offers.get(suit)
            if not ask:
                return f"no standing offer for {suit}"
            if ask[0] == seat_id:
                return f"cannot buy your own {suit} offer"
            if Decimal(ask[1]) > self.ledger.balances[seat_id]:
                return f"offer ${ask[1]} exceeds cash ${self.ledger.balances[seat_id]}"
        if kind == "sell":
            bid = state.bids.get(suit)
            if not bid:
                return f"no standing bid for {suit}"
            if bid[0] == seat_id:
                return f"cannot sell to your own {suit} bid"
        return None

    def step(
        self, state: FiggieState, actions: dict[str, Order], rng: Any, emit: Any
    ) -> Outcome | None:
        start_trades = state.trades
        start_bids, start_offers = set(state.bids), set(state.offers)
        order = sorted(actions)
        rng.shuffle(order)
        for seat in order:
            self._apply(state, seat, actions[seat], emit, start_trades, start_bids, start_offers)
        emit("book", {
            "round": state.tick,
            "bids": {k: list(v) for k, v in state.bids.items()},
            "offers": {k: list(v) for k, v in state.offers.items()},
        })
        return self._settle(state, emit) if state.tick >= state.rounds - 1 else None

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
        emit("trade", {"buyer": buyer, "seller": seller, "suit": suit, "price": price})
        for s in (buyer, seller):
            emit("hand.update", {
                "hand": dict(state.hands[s]), "cash": float(self.ledger.balances[s]),
            }, vis=(s,), seat=s)
        return True

    def _apply(
        self, state: FiggieState, seat: str, move: Order, emit: Any,
        start_trades: int, start_bids: set[str], start_offers: set[str],
    ) -> None:
        suit, kind = move.suit, move.kind
        if kind == "buy":
            if state.trades == start_trades and suit in start_offers:
                if ask := state.offers.get(suit):
                    self._fill(state, seat, ask[0], suit, ask[1], emit)
        elif kind == "sell":
            if state.trades == start_trades and suit in start_bids:
                if bid := state.bids.get(suit):
                    self._fill(state, bid[0], seat, suit, bid[1], emit)
        elif kind == "bid":
            self._bid(state, seat, suit, move.price, emit)
        elif kind == "offer" and state.hands[seat][suit] >= 1:
            self._offer(state, seat, suit, move.price, emit)

    def _bid(self, state: FiggieState, seat: str, suit: str, price: int, emit: Any) -> None:
        ask = state.offers.get(suit)
        if ask and price >= ask[1]:
            if ask[0] != seat:
                self._fill(state, seat, ask[0], suit, ask[1], emit)
            return
        cur = state.bids.get(suit)
        if self.ledger.balances[seat] >= price and (cur is None or price > cur[1]):
            state.bids[suit] = [seat, price]
            emit("quote", {"kind": "bid", "seat": seat, "suit": suit, "price": price})

    def _offer(self, state: FiggieState, seat: str, suit: str, price: int, emit: Any) -> None:
        bid = state.bids.get(suit)
        if bid and price <= bid[1]:
            if bid[0] != seat:
                self._fill(state, bid[0], seat, suit, bid[1], emit)
            return
        cur = state.offers.get(suit)
        if cur is None or price < cur[1]:
            state.offers[suit] = [seat, price]
            emit("quote", {"kind": "offer", "seat": seat, "suit": suit, "price": price})

    def _settle(self, state: FiggieState, emit: Any) -> Outcome:
        seats = _seat_ids(state.n_seats)
        goal = state.goal_suit
        goal_held = {s: state.hands[s][goal] for s in seats}
        for seat in seats:
            if goal_held[seat]:
                self.ledger.transfer(POT_ACCOUNT, seat, 10 * goal_held[seat], ref=f"cards:{seat}")

        bonus_pool = int(self.ledger.balances[POT_ACCOUNT])  # $100 (10-card) or $120 (8-card)
        top = max(goal_held.values())
        winners = sorted(s for s in seats if goal_held[s] == top)
        share_micros = (bonus_pool * MICROS) // len(winners)  # exact symmetric split (<=6 dp)
        share = Decimal(share_micros) / MICROS
        for seat in winners:
            if share > 0:
                self.ledger.transfer(POT_ACCOUNT, seat, share, ref=f"bonus:{seat}")

        pnl = {s: float(self.ledger.balances[s] - STARTING_BANK) for s in seats}
        total_cards = sum(sum(h.values()) for h in state.hands.values())
        conserved = self.ledger.total() == Decimal(state.n_seats * STARTING_BANK)
        emit("round.settled", {
            "common_suit": state.common_suit, "goal_suit": goal,
            "goal_suit_count": state.deck_counts[goal], "deck_counts": state.deck_counts,
            "majority_winners": winners, "majority_bonus_each": float(share),
            "hands": state.hands, "pnl": pnl,
        })
        emit("nature.audit", {
            "common_suit": state.common_suit, "goal_suit": goal, "deck_counts": state.deck_counts,
            "pot_remainder": float(self.ledger.balances[POT_ACCOUNT]),
        }, vis="kernel")
        return Outcome("completed", None, {
            "goal_suit_count": state.deck_counts[goal],
            "majority_bonus_pool": bonus_pool,
            "majority_winners": len(winners),
            "trades": state.trades,
            "total_cards": total_cards,
            "ledger_conserved": float(conserved),
            "winner_pnl": max(pnl.values()),
            **{f"pnl_{s}": pnl[s] for s in seats},
        })
