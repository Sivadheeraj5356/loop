"""Authoring kit: `TurnContract` (rounds) and `LiveContract` (a continuous floor) over Pydantic
models + four plain helpers; docstrings (summary, "Visibility: ...", example) feed kit_catalog."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import inspect
import random
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from loop.core import ActionAck, ActionSpec, EnvContext, Event, Outcome, schema_error

_PLACES = Decimal("0.000001")  # the finest amount a ledger moves
_LIMIT = Decimal(10) ** 12  # with _PLACES, every sum stays exact within Decimal's 28 digits
Simultaneous = "simultaneous"  # every active seat acts each tick, then `step` runs once
Sequential = "sequential"  # one seat acts per tick, rotating through the active seats


class KitError(ValueError):
    """A helper refused the call; nothing was changed."""


def _amount(value: Any, *, zero_ok: bool = False) -> Decimal:
    """Parse an amount exactly: finite, positive (or zero if `zero_ok`), <= 6 decimals, no bool."""
    clean = isinstance(value, int | float | str | Decimal) and not isinstance(value, bool)
    try:
        amount = Decimal(str(value)) if clean else Decimal("NaN")
        clean = (clean and amount.is_finite() and 0 <= amount < _LIMIT
                 and amount == amount.quantize(_PLACES) and (zero_ok or amount > 0))
    except (InvalidOperation, ValueError):
        clean = False
    if not clean:
        label = "<int>" if isinstance(value, int) and value.bit_length() > 100 else repr(value)
        raise KitError(f"{label}: need a {'non-negative' if zero_ok else 'positive'} amount below"
                       " 1e12 credits (<= 6 decimals; do not pre-scale to integers)")
    return amount


def _plain(amount: Decimal) -> int | str:
    """JSON form of an amount: an int when whole, else an exact decimal string."""
    return int(amount) if amount == amount.to_integral_value() else str(amount.normalize())


class AtomicLedger:
    """Double-entry balances and escrows in exact decimals: `sum(balances) + sum(escrows)` never
    changes, and refused calls raise `KitError` unchanged. Visibility: emits no events.

        from decimal import Decimal
        from loop.kit import AtomicLedger
        ledger = AtomicLedger({"a": 100, "b": 0})  # amounts: int | float | str | Decimal
        ledger.transfer("a", "b", Decimal("0.25"), ref="rent-1")  # a repeated ref never pays twice
        ledger.hold("a", 10, "bet")  # then ledger.release("bet", "b") or ledger.refund("bet")
        left = ledger.balances["a"]  # Decimal("89.75"): exact, never a float
    """
    def __init__(self, balances: Mapping[str, Decimal | int | float | str]) -> None:
        self.balances = {seat: _amount(v, zero_ok=True) for seat, v in balances.items()}
        self.escrows: dict[str, tuple[str, Decimal]] = {}  # escrow_id -> (payer, amount)
        self.refs: dict[str, tuple[str, str, Decimal]] = {}  # ref -> the transfer it paid for
        self._check_total()

    def _check_total(self) -> None:  # also (re)sets the invariant the ledger must keep
        self.initial_total = self.total()
        if self.initial_total >= _LIMIT:
            raise KitError("ledger total must be below 1e12 credits (do not pre-scale to integers)")

    def total(self) -> Decimal:
        return sum([*self.balances.values(), *(v for _, v in self.escrows.values())], Decimal(0))

    def _debit(self, seat_id: str, amount: Decimal) -> None:
        if self.balances.get(seat_id, -1) < amount:
            raise KitError(f"{seat_id!r} cannot cover {amount}: unknown seat or balance too low")
        self.balances[seat_id] -= amount

    def transfer(self, src: str, dst: str, amount: Decimal | int | float | str, *,
                 ref: str | None = None) -> bool:
        moved = (src, dst, _amount(amount))
        if ref is not None and ref in self.refs:
            if self.refs[ref] != moved:
                raise KitError(f"ref {ref!r} already paid for a different transfer")
            return False
        if src == dst or dst not in self.balances:
            raise KitError(f"cannot transfer {src!r} -> {dst!r}")
        self._debit(src, moved[2])
        self.balances[dst] += moved[2]
        if ref is not None:
            self.refs[ref] = moved
        return True

    def hold(self, seat_id: str, amount: Decimal | int | float | str, escrow_id: str) -> None:
        held = _amount(amount)
        if escrow_id in self.escrows:
            raise KitError(f"escrow {escrow_id!r} is already held")
        self._debit(seat_id, held)
        self.escrows[escrow_id] = (seat_id, held)

    def release(self, escrow_id: str, dst: str) -> None:
        if escrow_id not in self.escrows or dst not in self.balances:
            raise KitError(f"cannot release escrow {escrow_id!r} to {dst!r}")
        self.balances[dst] += self.escrows.pop(escrow_id)[1]

    def refund(self, escrow_id: str) -> None:
        self.release(escrow_id, self.escrows.get(escrow_id, ("",))[0])

    def to_state(self) -> dict[str, Any]:
        return {"balances": {s: _plain(v) for s, v in self.balances.items()},
                "escrows": {k: [s, _plain(v)] for k, (s, v) in self.escrows.items()},
                "refs": {k: [s, d, _plain(v)] for k, (s, d, v) in self.refs.items()}}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> AtomicLedger:
        ledger = cls(state["balances"])  # a hand-edited total becomes the new invariant
        ledger.escrows = {k: (s, _amount(v)) for k, (s, v) in state["escrows"].items()}
        if any(s not in ledger.balances for s, _ in ledger.escrows.values()):
            raise KitError("escrow payer must exist in balances")
        ledger.refs = {k: (s, d, _amount(v)) for k, (s, d, v) in state["refs"].items()}
        ledger._check_total()
        return ledger


class PublicBoard:
    """Broadcast channel (`"free"` requires `free_text = True` on the contract; `"template"` uses
    fixed choices). Visibility: every post is a vis="public" `board.post` event.

        from loop.kit import PublicBoard
        PublicBoard().post(emit, "a", "selling wheat")  # free text
        menu = PublicBoard("template", {"offer": {"item": ["wheat", "ore"], "price": [1, 2]}})
        menu.post(emit, "a", {"template": "offer", "fields": {"item": "ore", "price": 2}})
    """
    def __init__(self, mode: Literal["free", "template"] = "free",
                 templates: Mapping[str, Mapping[str, Collection[Any]]] | None = None) -> None:
        if mode not in ("free", "template") or (mode == "template") != bool(templates):
            raise KitError("mode is 'free' (no templates) or 'template' (with templates)")
        self.mode, self.free_text, self.posts = mode, mode == "free", []
        self.templates = {name: {f: list(choices) for f, choices in fields.items()}
                          for name, fields in (templates or {}).items()}
        self.schema: dict[str, Any] = {"type": "string", "minLength": 1} if self.free_text else {
            "anyOf": [{"type": "object", "additionalProperties": False,
                       "required": ["template", "fields"], "properties": {
                           "template": {"const": name}, "fields": {
                               "type": "object", "additionalProperties": False,
                               "required": list(fields),
                               "properties": {f: {"enum": c} for f, c in fields.items()}}}}
                      for name, fields in self.templates.items()]}

    def post(self, emit: Callable[..., Event], seat_id: str, content: Any) -> Event:
        if schema_error(content, self.schema):
            raise KitError(f"a {self.mode} post must match {self.schema}")
        event = emit("board.post", {"seat": seat_id, "content": content}, vis="public",
                     seat=seat_id)
        self.posts.append({"seat": seat_id, "content": copy.deepcopy(content)})
        return event

    def to_state(self) -> dict[str, Any]:
        return copy.deepcopy({"mode": self.mode, "templates": self.templates, "posts": self.posts})

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> PublicBoard:
        board = cls(state["mode"], state["templates"] or None)
        board.posts = copy.deepcopy(state["posts"])
        return board


class PrivateDMs:
    """Pair-scoped free text (needs `free_text = True` on the contract); optional `topology` limits
    allowed neighbors. Visibility: each `dm` event is vis=(sender, recipient).

        from loop.kit import PrivateDMs
        dms = PrivateDMs()  # or PrivateDMs({"a": ["b"], "b": ["a"]})
        dms.send(emit, "a", "b", "psst")
    """
    free_text = True  # like a free board: the contract class must declare `free_text = True`

    def __init__(self, topology: Mapping[str, Collection[str]] | None = None) -> None:
        self.topology = topology

    def send(self, emit: Callable[..., Event], sender: str, recipient: str, text: str) -> Event:
        if not isinstance(text, str) or not text or sender == recipient:
            raise KitError("a DM is a non-empty string sent to another seat")
        if self.topology is not None and recipient not in self.topology.get(sender, ()):
            raise KitError(f"{sender!r} may not DM {recipient!r}")
        return emit("dm", {"from": sender, "to": recipient, "text": text},
                    vis=(sender, recipient), seat=sender)

    def to_state(self) -> dict[str, Any]:
        topo = self.topology
        return {"topology": None if topo is None else {k: sorted(v) for k, v in topo.items()}}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> PrivateDMs:
        return cls(state["topology"])


# Vendored BY COPY from microsoft/multi-agent-marketplace @ 9a651c7 (messaging.py, lexical_algo.py;
# search re-implemented in-memory). SPDX-License-Identifier: MIT; see THIRD_PARTY_NOTICES.


class OrderItem(BaseModel):
    """An item in an order with quantity and pricing."""
    model_config = ConfigDict(allow_inf_nan=False)
    id: str = Field(description="Menu item ID from the business")
    item_name: str = Field(description="Name of the item")
    quantity: int = Field(description="Quantity ordered", ge=1)
    unit_price: float = Field(description="Price per unit", ge=0)


class OrderProposal(BaseModel):
    """Order proposal details sent by service agents to customers."""
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    type: Literal["order_proposal"] = "order_proposal"
    id: str = Field(description="The unique id of this proposal", min_length=1)
    items: list[OrderItem] = Field(min_length=1, description="Required; the OrderItem list")
    total_price: float = Field(description="Required; total price for the entire order")
    special_instructions: str | None = Field(None, description="Optional; special requests")
    estimated_delivery: str | None = Field(None, description="Optional; estimated delivery time")
    expiry_time: str | None = Field(None, description="Optional; when this proposal expires")


def shingle_overlap_score(query: str, doc: str, k: int = 4) -> float:
    """How much of the query's k-character shingles the doc covers (0.0 to 1.0)."""
    def get_shingles(s: str) -> set[str]:  # lowercase, drop punctuation, squeeze whitespace
        s = (" " + re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower())).strip() + " ").ljust(k)
        return {s[i : i + k] for i in range(len(s) - k + 1)}
    shingles_query = get_shingles(query)
    return len(shingles_query.intersection(get_shingles(doc))) / len(shingles_query)


class Marketplace:
    """Catalog and order proposals settled idempotently through one `AtomicLedger`. Visibility:
    emits no events, so publish listings, proposals and receipts yourself.

        from loop.kit import AtomicLedger, Marketplace
        market = Marketplace(AtomicLedger({"buyer": 50, "seller": 0}))
        market.list_item("seller", "tea", "Green Tea", 4.5, rating=4.7)
        tea = market.search("lexical", "tea")["items"][0]  # or "simple" / "filtered"
        order = market.propose("buyer", "seller", [{**tea, "quantity": 2}])
        market.accept(order.id, idempotency_key="k1")  # a retry pays nothing more
    """
    def __init__(self, ledger: AtomicLedger) -> None:
        self.ledger = ledger
        self.listings: dict[str, dict[str, Any]] = {}
        self.proposals: dict[str, dict[str, Any]] = {}

    def list_item(self, seller: str, item_id: str, item_name: str, unit_price: float, *,
                  description: str = "", rating: float = 0.0,
                  amenity_features: Mapping[str, bool] | None = None) -> None:
        """Add a catalog entry; only its seller may list the same `item_id` again."""
        if seller not in self.ledger.balances or seller != self.listings.get(
                item_id, {"seller": seller})["seller"]:
            raise KitError(f"{seller!r} cannot list {item_id!r}")
        self.listings[item_id] = {
            "id": item_id, "seller": seller, "item_name": item_name, "description": description,
            "unit_price": float(_amount(unit_price, zero_ok=True)),
            "rating": float(_amount(rating, zero_ok=True)),
            "amenity_features": dict(amenity_features or {})}

    def search(self, mode: str = "simple", query: str = "", *,
               rating_threshold: float | None = None, amenity_features: Collection[str] = (),
               limit: int = 10, page: int = 1) -> dict[str, Any]:
        """`simple`: best rated first. `filtered`: name/description substring plus the rating
        and amenity constraints. `lexical`: ranked by shingle overlap, rating breaking ties."""
        if mode not in ("simple", "filtered", "lexical") or limit < 1 or page < 1:
            raise KitError(f"bad search: mode={mode!r} limit={limit!r} page={page!r}")
        items = sorted(self.listings.values(), key=lambda i: i["rating"], reverse=True)
        if mode == "filtered":
            items = [i for i in items
                     if query.casefold() in f"{i['item_name']}\n{i['description']}".casefold()
                     and (rating_threshold is None or i["rating"] >= rating_threshold)
                     and all(i["amenity_features"].get(a) is True for a in amenity_features)]
        elif mode == "lexical" and query:
            items.sort(key=lambda i: shingle_overlap_score(
                query, f"{i['item_name']}, {i['description']}, "), reverse=True)
        return {"items": copy.deepcopy(items[(page - 1) * limit:page * limit]),
                "search_algorithm": mode, "total_possible_results": len(items),
                "total_pages": -(-len(items) // limit)}

    def propose(self, buyer: str, seller: str, items: Sequence[OrderItem | dict[str, Any]], *,
                total_price: float | None = None, special_instructions: str | None = None,
                estimated_delivery: str | None = None,
                expiry_time: str | None = None) -> OrderProposal:
        """Open an order; `total_price` defaults to the exact sum of quantity x unit price."""
        if buyer == seller or not {buyer, seller} <= set(self.ledger.balances):
            raise KitError(f"buyer {buyer!r} and seller {seller!r} must be two ledger accounts")
        try:
            lines = [OrderItem.model_validate(item) for item in items]
            for line in lines:
                _amount(line.unit_price, zero_ok=True)
            exact = _amount(sum(Decimal(str(i.unit_price)) * i.quantity for i in lines)
                            if total_price is None else total_price)
            if _amount(shown := float(exact)) != exact:
                raise KitError(f"total_price {exact} is not exact as a JSON float")
            pid = f"p{max((int(k[1:]) for k in self.proposals if k[1:].isdigit()), default=0) + 1}"
            proposal = OrderProposal(
                id=pid, items=lines, total_price=shown, special_instructions=special_instructions,
                estimated_delivery=estimated_delivery, expiry_time=expiry_time)
        except ValidationError as exc:
            raise KitError(str(exc)) from exc
        self.proposals[pid] = {"buyer": buyer, "seller": seller, "status": "open", "key": None,
                               "proposal": proposal.model_dump(mode="json")}
        return proposal

    def _record(self, proposal_id: str, closed: str) -> dict[str, Any]:
        record = self.proposals.get(proposal_id, {"status": closed})
        if record["status"] == closed:
            raise KitError(f"proposal {proposal_id!r} is unknown or already {closed}")
        return record

    def accept(self, proposal_id: str, *, idempotency_key: str | None = None) -> dict[str, Any]:
        """Settle an open proposal; a retry with the same key returns the same record unpaid."""
        record = self._record(proposal_id, "rejected")
        if record["status"] == "open":  # the ledger ref makes a replayed settlement a no-op
            self.ledger.transfer(record["buyer"], record["seller"],
                                 record["proposal"]["total_price"], ref=f"order:{proposal_id}")
            record.update(status="accepted", key=idempotency_key)
        elif record["key"] != idempotency_key:
            raise KitError(f"proposal {proposal_id!r} was already accepted under another key")
        return copy.deepcopy(record)

    def reject(self, proposal_id: str) -> dict[str, Any]:
        """Close an unpaid proposal for good (idempotent)."""
        record = self._record(proposal_id, "accepted")
        record["status"] = "rejected"
        return copy.deepcopy(record)

    def to_state(self) -> dict[str, Any]:
        return copy.deepcopy({"listings": self.listings, "proposals": self.proposals})

    @classmethod
    def from_state(cls, state: dict[str, Any], ledger: AtomicLedger) -> Marketplace:
        market = cls(ledger)
        market.listings, market.proposals = copy.deepcopy((state["listings"], state["proposals"]))
        return market


class Action(BaseModel):
    """A seat action: snake_case class name = tool name, docstring = description; no extras."""
    model_config = ConfigDict(extra="forbid")


class ContractState(BaseModel):
    """A contract's JSON state; `tick` counts completed `step` calls (LiveContract: actions)."""
    model_config = ConfigDict(extra="forbid")
    tick: int = Field(default=0, ge=0)


class _ContractKit:
    """What both contract styles share: Pydantic tools, author hooks and JSON snapshots."""
    actions: tuple[type[BaseModel], ...] = ()
    State: type[ContractState] = ContractState
    free_text = False  # must be True when a free-text helper (free board, DMs) is on `self`
    _restored: tuple[ContractState, dict[str, Any]] | None = None
    _options: tuple[str, ...] = ("actions", "State", "free_text")  # what `loop kit` lists
    _hooks: tuple[str, ...] = ("setup", "opening", "active", "phase_actions", "legal")

    def setup(self, ctx: EnvContext) -> ContractState:
        return self.State()

    def opening(self, state: ContractState, emit: Callable[..., Event]) -> None:
        pass

    def active(self, state: ContractState) -> Sequence[str]:
        return self.seat_ids

    def legal(self, state: ContractState, seat_id: str, action: BaseModel) -> str | None:
        return None

    @functools.cached_property
    def _tools(self) -> dict[str, tuple[ActionSpec, type[BaseModel]]]:
        tools = {}
        for model in self.actions:
            name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_",
                          model.__name__).lower()
            if name in tools:
                raise ValueError(f"duplicate action tool name: {name!r}")
            schema = model.model_json_schema()
            tools[name] = (ActionSpec(name, schema.get("description", name), schema), model)
        return tools

    def phase_actions(self, state: ContractState, seat_id: str) -> Sequence[type[BaseModel]]:
        return self.actions  # override: the tools legal for `seat_id` in this state

    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]:
        live = self.phase_actions(self.state, seat_id) if hasattr(self, "state") else self.actions
        return tuple(spec for spec, model in self._tools.values() if model in live)

    def save_state(self) -> dict[str, Any]:
        return {"state": self.state.model_dump(mode="json"),
                "helpers": {name: helper.to_state() for name, helper in vars(self).items()
                            if callable(getattr(helper, "to_state", None))}}

    def restore_state(self, state: dict[str, Any]) -> None:
        self._restored = (self.State.model_validate(state["state"]), state.get("helpers", {}))

    def _begin(self, ctx: EnvContext) -> None:
        """Deal in `setup`, swap in a `--from` snapshot if any, then emit the `opening`."""
        self.seat_ids = tuple(s.seat_id for s in self.seats(ctx.trial.params))
        self.state = self.setup(ctx)
        if self._restored is not None:
            self.state, saved = self._restored
            for name, snapshot in saved.items():  # in place: helpers keep sharing each other
                old = getattr(self, name)
                deps = (old.ledger,) if isinstance(old, Marketplace) else ()
                vars(old).update(vars(type(old).from_state(snapshot, *deps)))
        if not getattr(type(self), "free_text", False) and any(
                getattr(h, "free_text", False) for h in vars(self).values()):
            raise RuntimeError(f"{type(self).__name__}: a free-text helper needs free_text = True")
        self.opening(self.state, ctx.emit)

    def _parse(self, seat_id: str, name: str, payload: dict[str, Any]) -> BaseModel | ActionAck:
        """The validated action, or the rejection: unknown tool, bad payload or `legal()`."""
        if name not in (spec.name for spec in self.action_specs(seat_id)):
            return ActionAck("rejected", "unknown_action", name)
        try:
            action = self._tools[name][1].model_validate(payload)
        except ValidationError as exc:
            return ActionAck("rejected", "schema_invalid", str(exc))
        reason = self.legal(self.state, seat_id, action)
        return ActionAck("rejected", "illegal_action", reason) if reason else action

    async def act(self, seat_id: str, action_id: str, name: str,
                  payload: dict[str, Any]) -> ActionAck:
        if isinstance(action := self._parse(seat_id, name, payload), ActionAck):
            return action
        self._accept(seat_id, action)  # TurnContract: record for `step`; Live: apply now
        return ActionAck("accepted")

    async def close(self, ctx: EnvContext) -> None:
        """Nothing to release."""


class TurnContract(_ContractKit):
    """Round-based contract base: `Simultaneous` (every active seat moves, then `step` runs) or
    `Sequential` (one seat per tick); JSON snapshots, pause at `ctx.boundary("tick", n)`.
    `SeatSpec.role` is PUBLIC: deal secret roles/clues via vis=(seat,), kernel-only audits via
    vis="kernel". Override `phase_actions(state, seat)` to offer a seat only this phase's tools.
    `--from` resume: setup(ctx) runs, saved State & helpers restore, then opening() re-runs into
    a fresh log (re-emit state, never deal). Visibility: `tick` events are public.

        from loop.core import Outcome, SeatSpec
        from loop.kit import Action, AtomicLedger, ContractState, TurnContract
        class Move(Action): offer: int  # tool "move"; a docstring describes it to agents
        class MatchState(ContractState): clue: dict[str, int] = {}  # saved on pause (+ helpers)
        class Match(TurnContract):
            actions, State = (Move,), MatchState
            def seats(self, params): return (SeatSpec("a", "bidder"), SeatSpec("b", "bidder"))
            def setup(self, ctx):  # deal here: on --from, saved State and helpers replace it
                self.ledger = AtomicLedger({"a": ctx.trial.params.get("cash", 9), "b": 9})
                return self.State(clue=dict(zip("ab", ctx.rng("deal", 0).sample(range(9), 2))))
            def opening(self, state, emit):  # re-runs on --from: re-emit, never deal
                for s, clue in state.clue.items():
                    emit("brief", {"clue": clue, "cash": str(self.ledger.balances[s])}, vis=(s,))
            def step(self, state, actions, rng, emit): return Outcome("completed", None, {})
    """
    schedule: str = Simultaneous
    _due: Sequence[str] = ()
    _options = ("schedule", *_ContractKit._options)
    _hooks = (*_ContractKit._hooks, "step")

    def step(self, state: ContractState, actions: dict[str, BaseModel], rng: random.Random,
             emit: Callable[..., Event]) -> Outcome | None:
        raise NotImplementedError(f"{type(self).__name__} must define step()")

    def awaiting(self, seat_id: str) -> bool:
        return seat_id in self._due and seat_id not in self._acted

    async def start(self, ctx: EnvContext) -> None:
        if self.schedule not in (Simultaneous, Sequential):
            raise ValueError(f"schedule must be Simultaneous or Sequential, got {self.schedule!r}")
        self._begin(ctx)

    def _accept(self, seat_id: str, action: BaseModel) -> None:
        self._acted[seat_id] = action
        if set(self._due) <= set(self._acted):
            self._ready.set()

    async def wait(self, ctx: EnvContext) -> Outcome:
        while True:
            tick = self.state.tick
            if ctx.boundary("tick", tick):
                return Outcome("paused", None, {"tick": tick}, f"paused at tick {tick}")
            active = list(self.active(self.state))
            turn = active[tick % len(active):][:1] if active else []
            self._acted, self._ready = {}, asyncio.Event()
            due = turn if self.schedule == Sequential else active
            self._due = [s for s in due if self.action_specs(s)]  # no tool: never awaited
            ctx.emit("tick", {"tick": tick, "awaiting": list(self._due)})
            if self._due:
                await self._ready.wait()
            await asyncio.sleep(0)  # a tick nobody owes a move for must stay cancellable
            self._due = ()
            outcome = self.step(self.state, dict(self._acted), ctx.rng("tick", tick), ctx.emit)
            if outcome is not None:
                return outcome
            self.state.tick = tick + 1


class LiveContract(_ContractKit):
    """Continuous real-time contract base: every `active` seat may act at any moment and each
    accepted action applies at once in `on_action` (no rounds: nobody waits for anybody).
    `state.tick` counts accepted actions, so `--stop-at action=N` pauses and `--from` resumes
    as for TurnContract. Ends when `on_action` returns an Outcome, at `max_actions`, or after
    `duration_s` wall-clock seconds via `on_timeout`. Visibility: emits nothing itself.

        from loop.core import Outcome, SeatSpec
        from loop.kit import Action, LiveContract
        class Shout(Action): price: int  # tool "shout"
        class Floor(LiveContract):
            actions, duration_s, max_actions = (Shout,), 30.0, 40  # whichever comes first
            def seats(self, params): return (SeatSpec("a", "trader"), SeatSpec("b", "trader"))
            def on_action(self, state, seat_id, action, rng, emit):  # applied at once
                emit("quote", {"seat": seat_id, "price": action.price})  # public, instantly
                if action.price >= 90: return Outcome("completed", None, {"price": action.price})
    """
    duration_s: float | None = None  # wall-clock length of the floor (None: no clock)
    max_actions: int | None = None  # end after this many accepted actions (fast $0 runs)
    _options = (*_ContractKit._options, "duration_s", "max_actions")
    _hooks = (*_ContractKit._hooks, "on_action", "on_timeout")
    _done: asyncio.Future[Outcome] | None = None

    def on_action(self, state: ContractState, seat_id: str, action: BaseModel,
                  rng: random.Random, emit: Callable[..., Event]) -> Outcome | None:
        raise NotImplementedError(f"{type(self).__name__} must define on_action()")

    def on_timeout(self, state: ContractState, rng: random.Random,
                   emit: Callable[..., Event]) -> Outcome:
        return Outcome("completed", None, {"actions": state.tick})

    def awaiting(self, seat_id: str) -> bool:  # every active seat, until the floor closes
        return bool(self._done and not self._done.done()) and seat_id in self.active(self.state)

    async def start(self, ctx: EnvContext) -> None:
        self._ctx, self._done = ctx, asyncio.get_running_loop().create_future()
        self._begin(ctx)
        self._kit_settle(None)  # before any seat acts: `--stop-at action=0`, resumed at the cap

    def _kit_settle(self, outcome: Outcome | None) -> None:  # close: an Outcome, pause or cap
        ctx, n = self._ctx, self.state.tick
        if outcome is None and ctx.boundary("action", n):
            outcome = Outcome("paused", None, {"action": n}, f"paused after action {n}")
        elif outcome is None and self.max_actions is not None and n >= self.max_actions:
            outcome = self.on_timeout(self.state, ctx.rng("timeout", n), ctx.emit)
        if outcome is not None and not self._done.done():
            self._done.set_result(outcome)

    def _accept(self, seat_id: str, action: BaseModel) -> None:
        n, emit = self.state.tick, self._ctx.emit
        outcome = self.on_action(self.state, seat_id, action, self._ctx.rng("action", n), emit)
        self.state.tick = n + 1
        self._kit_settle(outcome)

    async def wait(self, ctx: EnvContext) -> Outcome:
        with contextlib.suppress(TimeoutError):  # shielded: an Outcome landing as the clock
            async with asyncio.timeout(self.duration_s):  # expires is kept, never overwritten
                return await asyncio.shield(self._done)
        if not self._done.done():  # the clock ran out first: on_timeout, and the floor closes
            self._kit_settle(self.on_timeout(s := self.state, ctx.rng("timeout", s.tick), ctx.emit))
        return self._done.result()


def kit_catalog() -> list[dict[str, Any]]:
    """What `loop kit [--json]` prints, read off each class: options, methods, docstring."""
    catalog = []
    for cls in (TurnContract, LiveContract, PublicBoard, PrivateDMs, AtomicLedger, Marketplace):
        text, snippet = (inspect.getdoc(cls) or "").split("\n\n", 1)
        summary, _, visibility = " ".join(text.split()).partition(" Visibility: ")
        options = {p.name: "required" if p.default is p.empty else repr(p.default)
                   for p in inspect.signature(cls).parameters.values()}
        actions = {name: str(inspect.signature(member))
                   for name, member in inspect.getmembers(cls, inspect.isroutine)
                   if not name.startswith("_")}
        if issubclass(cls, _ContractKit):  # configured by class attributes and author hooks
            options = {k: getattr(v := getattr(cls, k), "__name__", repr(v)) for k in cls._options}
            actions = {"seats": "(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]",
                       **{k: actions[k] for k in cls._hooks}}
        catalog.append({
            "name": cls.__name__, "summary": summary, "options": options, "actions": actions,
            "visibility": visibility, "snippet": f"{inspect.cleandoc(snippet)}\n"})
    return catalog


TickKit, TickState = TurnContract, ContractState  # the v0.2.7 names, kept as aliases
