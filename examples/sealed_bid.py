"""Two-seat simultaneous first-price sealed-bid auction with private valuations.

Each seat privately learns its valuation (plus a canary string that must never reach the
other seat or the public log), submits one sealed bid, and the highest bid wins and pays it.

    loop run examples/sealed_bid.py -s 2@policy:random --seed 42
"""

from __future__ import annotations

import asyncio

from loop.core import ActionAck, ActionSpec, EnvContext, Outcome, SeatSpec

SEATS = ("seat_0", "seat_1")
BID = ActionSpec(
    "bid",
    "Submit your one sealed bid. Highest bid wins and pays its bid.",
    {
        "type": "object",
        "properties": {"amount": {"type": "integer", "minimum": 0, "maximum": 100}},
        "required": ["amount"],
        "additionalProperties": False,
    },
)


class SealedBidEnv:
    name = "sealed_bid"

    def __init__(self) -> None:
        self.valuations: dict[str, int] = {}
        self.bids: dict[str, int] = {}
        self.all_bids_in = asyncio.Event()

    def seats(self, params: dict) -> tuple[SeatSpec, ...]:
        return tuple(SeatSpec(seat_id, "bidder") for seat_id in SEATS)

    async def start(self, ctx: EnvContext) -> None:
        self.valuations, self.bids, self.all_bids_in = {}, {}, asyncio.Event()  # a clean slate
        for seat_id in SEATS:
            rng = ctx.rng("valuation", seat_id)
            self.valuations[seat_id] = rng.randint(1, 100)
            deal = {"valuation": self.valuations[seat_id],
                    "canary": f"canary-{rng.getrandbits(64):016x}"}
            ctx.emit("private.valuation", deal, vis=(seat_id,), seat=seat_id)

    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]:
        return (BID,)  # the catalog is frozen; `awaiting` says who still owes a bid

    def awaiting(self, seat_id: str) -> bool:
        return seat_id not in self.bids  # one decision per seat

    async def act(self, seat_id: str, action_id: str, name: str, payload: dict) -> ActionAck:
        self.bids[seat_id] = payload["amount"]
        if len(self.bids) == len(SEATS):
            self.all_bids_in.set()
        return ActionAck("accepted")

    async def wait(self, ctx: EnvContext) -> Outcome:
        await self.all_bids_in.wait()
        price = max(self.bids.values())
        tied = sorted(s for s, bid in self.bids.items() if bid == price)
        winner = ctx.rng("tiebreak", "").choice(tied)
        ctx.emit("auction.cleared", {"price": price, "winner": winner})
        for seat_id in SEATS:
            surplus = self.valuations[seat_id] - price if seat_id == winner else 0
            ctx.emit("metric", {"name": "surplus", "seat": seat_id, "value": surplus},
                     vis=(seat_id,), seat=seat_id)
        ctx.emit("metric", {"name": "winner", "value": winner})
        return Outcome("completed", None, {"winner": winner, "price": price}, "normal")

    async def close(self, ctx: EnvContext) -> None:
        """Nothing to release."""
