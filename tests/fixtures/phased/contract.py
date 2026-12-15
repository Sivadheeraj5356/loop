"""Two-phase TickKit contract: even ticks offer `give`, odd ticks `take`; odd ticks skip seat b."""

from __future__ import annotations

from pydantic import Field

from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState


class Give(Action):
    """Give some credits."""

    amount: int = Field(ge=0, le=3)


class Take(Action):
    """Take some credits."""

    amount: int = Field(ge=0, le=3)


class Phased(TickKit):
    name = "phased"
    actions = (Give, Take)

    def seats(self, params):
        return (SeatSpec("a", "player"), SeatSpec("b", "player"))

    def phase_actions(self, state: TickState, seat_id: str):
        if state.tick % 2 == 0:
            return (Give,)
        return (Take,) if seat_id == "a" else ()  # seat b owns no tool on odd ticks

    def step(self, state, actions, rng, emit):
        if state.tick + 1 >= self.ticks:
            return Outcome("completed", None, {})
        return None

    async def start(self, ctx):
        self.ticks = ctx.trial.params["ticks"]
        await super().start(ctx)
