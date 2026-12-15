"""Two-seat tea bazaar on the authoring kit: `TurnContract` + `AtomicLedger` + `Marketplace` + a
template `PublicBoard` (no free text anywhere, so unsandboxed `exec:` seats are safe too).

Every tick the seller quotes a price and the buyer bids a quantity with a price limit. Both
are posted on the board; when the limit covers the quote, an order is proposed and settled
exactly once through the ledger, which never creates or destroys money.

    loop run examples/bazaar.py -s 2@policy:random --seed 7
    loop run examples/bazaar.py -s 2@policy:random --stop-at tick=1   # pause: writes state.json
    loop run examples/bazaar.py -s 2@policy:random --from runs/<job>/trial-000
"""

from __future__ import annotations

from pydantic import Field

from loop.core import Outcome, SeatSpec
from loop.kit import Action, AtomicLedger, ContractState, Marketplace, PublicBoard, TurnContract

ROUNDS, PRICES, QUANTITIES = 3, list(range(1, 11)), [1, 2, 3]


class Ask(Action):
    """Seller only: quote this tick's price per box of tea."""
    price: int = Field(ge=PRICES[0], le=PRICES[-1])


class Bid(Action):
    """Buyer only: order `quantity` boxes if the quote is at most `limit`."""
    quantity: int = Field(ge=QUANTITIES[0], le=QUANTITIES[-1])
    limit: int = Field(ge=PRICES[0], le=PRICES[-1])


class BazaarState(ContractState):
    trades: int = 0


class Bazaar(TurnContract):
    name, actions, State = "bazaar", (Ask, Bid), BazaarState  # schedule: Simultaneous (default)

    def seats(self, params):
        return (SeatSpec("buyer", "buyer"), SeatSpec("seller", "seller"))

    def setup(self, ctx):  # helpers on `self` are snapshotted into state.json automatically
        self.ledger = AtomicLedger({"buyer": 100, "seller": 0})
        self.market = Marketplace(self.ledger)
        self.board = PublicBoard("template", {
            "ask": {"price": PRICES}, "bid": {"quantity": QUANTITIES, "limit": PRICES}})
        return BazaarState()

    def opening(self, state, emit):  # re-runs on --from: replay the table, never re-trade
        for post in self.board.posts:
            emit("board.post", dict(post), seat=post["seat"])
        emit("market.open", {"balances": self.ledger.to_state()["balances"]})

    def legal(self, state, seat_id, action):
        wanted = Ask if seat_id == "seller" else Bid
        return None if isinstance(action, wanted) else f"{seat_id} may only {wanted.__name__}"

    def step(self, state, actions, rng, emit):
        ask, bid = actions["seller"], actions["buyer"]
        self.market.list_item("seller", "tea", "Green Tea", ask.price)
        self.board.post(emit, "seller", {"template": "ask", "fields": ask.model_dump()})
        self.board.post(emit, "buyer", {"template": "bid", "fields": bid.model_dump()})
        if bid.limit >= ask.price:
            tea = self.market.search("lexical", "green tea")["items"][0]
            order = self.market.propose("buyer", "seller", [{**tea, "quantity": bid.quantity}])
            key = f"tick-{state.tick}"
            self.market.accept(order.id, idempotency_key=key)
            receipt = self.market.accept(order.id, idempotency_key=key)  # a retry pays nothing
            state.trades += 1
            emit("trade", {"order": order.id, "total": receipt["proposal"]["total_price"]})
        assert self.ledger.total() == self.ledger.initial_total  # money is conserved
        if state.tick < ROUNDS - 1:
            return None
        balances = self.ledger.to_state()["balances"]
        return Outcome("completed", None, {"trades": state.trades, "balances": balances})
