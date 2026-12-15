"""S6a adversarial + Hypothesis tests for the authoring kit (`loop.kit`).

Public surface verified:
1. `AtomicLedger(balances)`: `transfer` / `hold` / `release` / `refund` conserve
   `sum(balances) + sum(escrows) == initial_total` over arbitrary sequences (checked against an
   independent `Fraction` model), never go negative, reject NaN/bool/negative/zero/over-fine
   amounts without touching state, replay an idempotent `ref` exactly once, round-trip JSON.
2. `Marketplace(ledger)`: vendored MIT `OrderItem` / `OrderProposal`, `simple` / `filtered` /
   `lexical` search, `propose` / `accept` / `reject`; a retried `accept` settles exactly once.
3. `PrivateDMs(topology)`: `vis=(sender, recipient)` is invisible to third seats and `public`.
4. `PublicBoard(mode)`: `free` strings vs. `template` fields/choices.
5. `TickKit`: `Simultaneous` / `Sequential` contracts through the real `run_trial`, frozen
   `action_specs`, `ctx.boundary("tick", N)` pause -> `save_state` -> `restore_state` resume.
6. `kit_catalog()`: JSON catalog with runnable snippets for `loop kit`.
"""

from __future__ import annotations

import ast
import asyncio
import functools
import json
import random
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import Field

from loop import kit
from loop.core import (
    ActionAck,
    ActionPort,
    ActionSpec,
    Event,
    MediatedPort,
    Outcome,
    SeatSpec,
    Trial,
    random_payload,
    random_seat,
    redact,
    run_trial,
    schema_error,
)

KIT_PATH = Path(__file__).resolve().parents[1] / "src" / "loop" / "kit.py"
SEATS = ("a", "b", "c")
CANARY = "CANARY-dm-7f3a91"


def _trial(seats: tuple[str, ...] = SEATS, seed: int = 7, branch: str = "g0") -> Trial:
    return Trial("t0", "kit-test", {}, seed, branch, tuple((s, "policy:random") for s in seats))


class _Idle:
    """A contract that only declares seats: a real kernel `emit` for the plain helpers."""

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return tuple(SeatSpec(s, "player") for s in SEATS)


def _port() -> MediatedPort:
    return MediatedPort(_Idle(), _trial())  # type: ignore[arg-type]


def _frac(value: Any) -> Fraction:
    return Fraction(str(value))


def _ledger_totals(state: dict[str, Any]) -> tuple[dict[str, Fraction], Fraction]:
    """Balances and the grand total, recomputed from the serialized bytes alone."""
    state = json.loads(json.dumps(state, allow_nan=False))
    balances = {s: _frac(v) for s, v in state["balances"].items()}
    held = sum((_frac(amount) for _, amount in state["escrows"].values()), Fraction(0))
    return balances, sum(balances.values(), Fraction(0)) + held


# ------------------------------------------------------------------------- AtomicLedger

AMOUNTS = st.one_of(
    st.integers(min_value=-5, max_value=400),
    st.decimals(min_value=-1, max_value=300, places=2).map(float),
    st.sampled_from([float("nan"), float("inf"), True, 0, 1e-9, "x", None, 10**30]),
)
SEAT_OR_BAD = st.sampled_from([*SEATS, "ghost"])
IDS = st.sampled_from(["e1", "e2", "e3"])
OPS = st.one_of(
    st.tuples(st.just("transfer"), SEAT_OR_BAD, SEAT_OR_BAD, AMOUNTS,
              st.sampled_from([None, None, "r1", "r2"])),
    st.tuples(st.just("hold"), SEAT_OR_BAD, AMOUNTS, IDS),
    st.tuples(st.just("release"), IDS, SEAT_OR_BAD),
    st.tuples(st.just("refund"), IDS),
)
START = st.fixed_dictionaries({s: st.one_of(
    st.integers(0, 500), st.decimals(min_value=0, max_value=500, places=2).map(float))
    for s in SEATS})


class _Model:
    """Independent reference ledger in exact `Fraction`s (None = the op must be refused)."""

    def __init__(self, balances: dict[str, Any]) -> None:
        self.bal = {s: _frac(v) for s, v in balances.items()}
        self.esc: dict[str, tuple[str, Fraction]] = {}
        self.refs: dict[str, tuple[str, str, Fraction]] = {}

    @staticmethod
    def amount(raw: Any) -> Fraction | None:
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            return None
        if raw != raw or raw in (float("inf"), float("-inf")) or raw <= 0 or raw >= 10**12:
            return None
        value = _frac(raw)
        return value if (value * 10**6).denominator == 1 else None

    def apply(self, op: tuple[Any, ...]) -> bool:
        """Mutate like a correct ledger would; return whether the op must be accepted."""
        kind = op[0]
        if kind == "transfer":
            _, src, dst, raw, ref = op
            amt = self.amount(raw)
            if amt is None:
                return False
            if ref in self.refs:
                return self.refs[ref] == (src, dst, amt)
            if src == dst or {src, dst} - set(self.bal) or self.bal[src] < amt:
                return False
            self.bal[src] -= amt
            self.bal[dst] += amt
            if ref is not None:
                self.refs[ref] = (src, dst, amt)
            return True
        if kind == "hold":
            _, seat, raw, eid = op
            amt = self.amount(raw)
            if amt is None or seat not in self.bal or eid in self.esc or self.bal[seat] < amt:
                return False
            self.bal[seat] -= amt
            self.esc[eid] = (seat, amt)
            return True
        eid = op[1]
        dst = op[2] if kind == "release" else self.esc.get(eid, ("ghost",))[0]
        if eid not in self.esc or dst not in self.bal:
            return False
        self.bal[dst] += self.esc.pop(eid)[1]
        return True


def _apply(ledger: Any, op: tuple[Any, ...]) -> bool:
    try:
        getattr(ledger, op[0])(*op[1:4], **({"ref": op[4]} if op[0] == "transfer" else {}))
    except kit.KitError:
        return False
    return True


@settings(max_examples=300, deadline=None)
@given(start=START, ops=st.lists(OPS, max_size=40))
def test_ledger_conserves_total_and_matches_reference_model(
        start: dict[str, Any], ops: list[tuple[Any, ...]]) -> None:
    ledger, model = kit.AtomicLedger(start), _Model(start)
    initial = sum(model.bal.values(), Fraction(0))
    assert _frac(ledger.initial_total) == initial
    for op in ops:
        before = json.dumps(ledger.to_state(), sort_keys=True)
        accepted = _apply(ledger, op)
        assert accepted == model.apply(op), op
        balances, total = _ledger_totals(ledger.to_state())
        assert total == initial == _frac(ledger.total())  # strict conservation
        assert all(v >= 0 for v in balances.values())
        assert balances == model.bal
        if not accepted:  # a refused op leaves no trace
            assert json.dumps(ledger.to_state(), sort_keys=True) == before
    wire = json.loads(json.dumps(ledger.to_state(), allow_nan=False))
    clone = kit.AtomicLedger.from_state(wire)
    assert clone.to_state() == ledger.to_state()
    assert _ledger_totals(clone.to_state())[1] == initial
    for op in ops[:5]:  # the clone keeps behaving like the original (refs, escrows survive)
        assert _apply(clone, op) == _apply(ledger, op)
        assert clone.to_state() == ledger.to_state()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, 0, 0.0, True, False, None,
                                 "ten", [1], 1e-9, 0.0000001, 10**30, -0.01])
def test_ledger_rejects_unclean_amounts_everywhere(bad: Any) -> None:
    ledger = kit.AtomicLedger({"a": 10, "b": 10})
    ledger.hold("a", 1, "held")
    before = ledger.to_state()
    for call in (lambda: ledger.transfer("a", "b", bad), lambda: ledger.hold("a", bad, "e9"),
                 lambda: ledger.transfer("a", "b", bad, ref="r")):
        with pytest.raises(kit.KitError):
            call()
    assert ledger.to_state() == before
    if bad not in (0, 0.0, False):
        with pytest.raises(kit.KitError):
            kit.AtomicLedger({"a": bad})
        with pytest.raises(kit.KitError):
            kit.AtomicLedger.from_state({"balances": {"a": bad}, "escrows": {}, "refs": {}})


def test_ledger_kit_error_is_a_value_error_and_floats_are_exact() -> None:
    assert issubclass(kit.KitError, ValueError)
    ledger = kit.AtomicLedger({"a": 0.3, "b": 0})
    for _ in range(3):
        assert ledger.transfer("a", "b", 0.1) is True
    assert ledger.balances["a"] == 0 and ledger.balances["b"] == _frac("0.3")
    with pytest.raises(kit.KitError):
        ledger.transfer("a", "b", 0.01)  # nothing left: binary-float dust must not exist
    assert ledger.total() == ledger.initial_total


def test_ledger_ref_is_idempotent_and_conflicts_are_refused() -> None:
    ledger = kit.AtomicLedger({"a": 10, "b": 0})
    assert ledger.transfer("a", "b", 4, ref="pay-1") is True
    assert ledger.transfer("a", "b", 4, ref="pay-1") is False  # replay: no second debit
    assert (ledger.balances["a"], ledger.balances["b"]) == (6, 4)
    for args in (("a", "b", 5), ("b", "a", 4)):
        with pytest.raises(kit.KitError):
            ledger.transfer(*args, ref="pay-1")
    assert (ledger.balances["a"], ledger.balances["b"]) == (6, 4)


def test_ledger_escrow_lifecycle_and_guards() -> None:
    ledger = kit.AtomicLedger({"a": 10, "b": 0})
    ledger.hold("a", 7, "e1")
    assert ledger.balances["a"] == 3 and ledger.total() == 10
    for call in (lambda: ledger.hold("a", 1, "e1"),  # duplicate id
                 lambda: ledger.hold("a", 4, "e2"),  # overdraft
                 lambda: ledger.hold("ghost", 1, "e2"),
                 lambda: ledger.release("e1", "ghost"),
                 lambda: ledger.release("nope", "b"),
                 lambda: ledger.refund("nope"),
                 lambda: ledger.transfer("a", "a", 1),
                 lambda: ledger.transfer("a", "ghost", 1),
                 lambda: ledger.transfer("a", "b", 4)):
        with pytest.raises(kit.KitError):
            call()
    ledger.release("e1", "b")
    assert (ledger.balances["a"], ledger.balances["b"]) == (3, 7)
    for call in (lambda: ledger.release("e1", "b"), lambda: ledger.refund("e1")):
        with pytest.raises(kit.KitError):  # an escrow pays out once
            call()
    ledger.hold("b", 7, "e1")
    ledger.refund("e1")
    assert (ledger.balances["a"], ledger.balances["b"]) == (3, 7) and ledger.total() == 10


def test_ledger_restored_from_hand_edited_state_adopts_the_edited_total() -> None:
    state = kit.AtomicLedger({"a": 10, "b": 5}).to_state()
    state["balances"]["a"] = 1000  # the Risk-turn-10 counterfactual edit
    edited = kit.AtomicLedger.from_state(state)
    assert edited.initial_total == 1005 == edited.total()
    with pytest.raises(kit.KitError):
        kit.AtomicLedger.from_state({**state, "balances": {"a": -1}})


# -------------------------------------------------------------------------- Marketplace


def _market() -> tuple[Any, Any]:
    ledger = kit.AtomicLedger({"buyer": 100, "ann": 0, "bob": 0})
    market = kit.Marketplace(ledger)
    market.list_item("ann", "taco", "Fish Taco", 4.5, description="crispy cod, lime crema",
                     rating=4.1, amenity_features={"delivery": True, "vegan": False})
    market.list_item("bob", "ramen", "Tonkotsu Ramen", 12, description="pork broth noodles",
                     rating=4.8, amenity_features={"delivery": False})
    market.list_item("bob", "salad", "Garden Salad", 7, description="vegan greens, fish-free",
                     rating=3.2, amenity_features={"delivery": True, "vegan": True})
    return ledger, market


def _ids(result: dict[str, Any]) -> list[str]:
    return [item["id"] for item in result["items"]]


def test_marketplace_vendors_mit_schemas_by_copy_with_attribution() -> None:
    source = KIT_PATH.read_text(encoding="utf-8")
    imported = {a.name for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Import)
                for a in n.names} | {n.module for n in ast.walk(ast.parse(source))
                                     if isinstance(n, ast.ImportFrom)}
    assert not any("magentic" in (name or "") for name in imported)
    assert "microsoft/multi-agent-marketplace" in source
    assert "SPDX-License-Identifier: MIT" in source
    notices = (KIT_PATH.parents[2] / "THIRD_PARTY_NOTICES").read_text(encoding="utf-8")
    for needle in ("microsoft/multi-agent-marketplace", "MIT License",
                   "Copyright (c) Microsoft Corporation", "Permission is hereby granted",
                   'WITHOUT WARRANTY OF ANY KIND'):
        assert needle in notices, needle
    assert list(kit.OrderItem.model_fields) == ["id", "item_name", "quantity", "unit_price"]
    assert list(kit.OrderProposal.model_fields) == [
        "type", "id", "items", "total_price", "special_instructions", "estimated_delivery",
        "expiry_time"]
    for bad in ({"quantity": 0}, {"unit_price": -1}):
        with pytest.raises(ValueError):
            kit.OrderItem(**{"id": "x", "item_name": "x", "quantity": 1, "unit_price": 1, **bad})
    with pytest.raises(ValueError):
        kit.OrderProposal(id="p", items=[], total_price=1)
    assert kit.OrderProposal(id="p", total_price=1, items=[
        {"id": "x", "item_name": "x", "quantity": 1, "unit_price": 1}]).type == "order_proposal"


def test_marketplace_simple_filtered_and_lexical_search() -> None:
    _, market = _market()
    simple = market.search("simple")
    assert _ids(simple) == ["ramen", "taco", "salad"]  # by rating, best first
    assert simple["search_algorithm"] == "simple" and simple["total_possible_results"] == 3
    page = market.search("simple", limit=2, page=2)
    assert _ids(page) == ["salad"] and page["total_pages"] == 2

    assert _ids(market.search("filtered", "FISH")) == ["taco", "salad"]  # name or description
    assert _ids(market.search("filtered", rating_threshold=4.0)) == ["ramen", "taco"]
    assert _ids(market.search("filtered", amenity_features=["delivery"])) == ["taco", "salad"]
    assert _ids(market.search("filtered", amenity_features=["delivery", "vegan"])) == ["salad"]
    assert _ids(market.search("filtered", "zzz")) == []

    assert _ids(market.search("lexical", "tonkotsu ramen noodles"))[0] == "ramen"
    assert _ids(market.search("lexical", "garden salad"))[0] == "salad"
    assert _ids(market.search("lexical", "")) == ["ramen", "taco", "salad"]  # rating fallback
    assert _ids(market.search("lexical", "qqqq")) == ["ramen", "taco", "salad"]  # stable ties
    json.dumps(market.search("lexical", "taco"), allow_nan=False)
    with pytest.raises(kit.KitError):
        market.search("optimal")
    assert kit.shingle_overlap_score("fish taco", "Fish Taco!") == 1.0
    assert kit.shingle_overlap_score("fish taco", "zzzz") == 0.0


def test_marketplace_listing_guards() -> None:
    _, market = _market()
    market.list_item("ann", "taco", "Fish Taco", 5, rating=4.1)  # a seller may re-price
    assert next(i for i in market.search("simple")["items"] if i["id"] == "taco")[
        "unit_price"] == 5
    for args in (("bob", "taco", "Fake Taco", 1), ("ghost", "x", "X", 1),
                 ("ann", "y", "Y", -1), ("ann", "z", "Z", float("nan"))):
        with pytest.raises(kit.KitError):
            market.list_item(*args)
    assert len(market.search("simple")["items"]) == 3


def test_marketplace_retried_accept_settles_exactly_once() -> None:
    ledger, market = _market()
    proposal = market.propose("buyer", "ann", [
        {"id": "taco", "item_name": "Fish Taco", "quantity": 3, "unit_price": 4.5}],
        special_instructions="no onions")
    assert isinstance(proposal, kit.OrderProposal) and proposal.total_price == 13.5
    assert proposal.special_instructions == "no onions"
    first = market.accept(proposal.id, idempotency_key="k1")
    for _ in range(5):  # network retries
        assert market.accept(proposal.id, idempotency_key="k1") == first
    assert first["status"] == "accepted"
    assert ledger.balances["buyer"] == _frac("86.5") and ledger.balances["ann"] == _frac("13.5")
    assert ledger.total() == ledger.initial_total == 100
    with pytest.raises(kit.KitError):  # another caller's accept is a conflict, never a charge
        market.accept(proposal.id, idempotency_key="other")
    with pytest.raises(kit.KitError):
        market.reject(proposal.id)
    assert ledger.balances["buyer"] == _frac("86.5")

    unkeyed = market.propose("buyer", "bob", [kit.OrderItem(
        id="ramen", item_name="Tonkotsu Ramen", quantity=1, unit_price=12)], total_price=10)
    assert unkeyed.id != proposal.id and unkeyed.total_price == 10  # a negotiated total
    assert market.accept(unkeyed.id) == market.accept(unkeyed.id)
    assert ledger.balances["bob"] == 10 and ledger.total() == 100


def test_marketplace_insufficient_balance_rejects_without_partial_debit() -> None:
    ledger, market = _market()
    big = market.propose("buyer", "bob", [
        {"id": "ramen", "item_name": "Tonkotsu Ramen", "quantity": 9, "unit_price": 12}])
    before = ledger.to_state()
    for _ in range(3):
        with pytest.raises(kit.KitError):
            market.accept(big.id, idempotency_key="k")
    assert ledger.to_state() == before and market.proposals[big.id]["status"] == "open"
    small = market.propose("buyer", "bob", [
        {"id": "salad", "item_name": "Garden Salad", "quantity": 1, "unit_price": 7}])
    market.accept(small.id)
    assert ledger.balances["buyer"] == 93 and ledger.total() == 100
    with pytest.raises(kit.KitError):  # still open, still unaffordable, still atomic
        market.accept(big.id)
    assert ledger.balances["buyer"] == 93


def test_marketplace_reject_and_proposal_guards() -> None:
    ledger, market = _market()
    item = {"id": "taco", "item_name": "Fish Taco", "quantity": 1, "unit_price": 4.5}
    proposal = market.propose("buyer", "ann", [item])
    assert market.reject(proposal.id)["status"] == "rejected"
    assert market.reject(proposal.id)["status"] == "rejected"  # idempotent
    with pytest.raises(kit.KitError):
        market.accept(proposal.id)
    for call in (lambda: market.accept("nope"), lambda: market.reject("nope"),
                 lambda: market.propose("buyer", "buyer", [item]),
                 lambda: market.propose("ghost", "ann", [item]),
                 lambda: market.propose("buyer", "ann", []),
                 lambda: market.propose("buyer", "ann", [{**item, "quantity": 0}]),
                 lambda: market.propose("buyer", "ann", [item], total_price=-3),
                 lambda: market.propose("buyer", "ann", [item], total_price=float("nan")),
                 lambda: market.propose("buyer", "ann", [{**item, "unit_price": 0}])):
        with pytest.raises(kit.KitError):
            call()
    assert ledger.balances["buyer"] == 100 and list(market.proposals) == [proposal.id]


def test_marketplace_state_round_trip_keeps_accept_idempotent() -> None:
    ledger, market = _market()
    item = {"id": "taco", "item_name": "Fish Taco", "quantity": 2, "unit_price": 4.5}
    paid, open_ = market.propose("buyer", "ann", [item]), market.propose("buyer", "ann", [item])
    receipt = market.accept(paid.id, idempotency_key="k1")
    wire = json.loads(json.dumps({"l": ledger.to_state(), "m": market.to_state()},
                                 allow_nan=False))
    ledger2 = kit.AtomicLedger.from_state(wire["l"])
    market2 = kit.Marketplace.from_state(wire["m"], ledger2)
    assert market2.ledger is ledger2 and market2.to_state() == market.to_state()
    assert market2.accept(paid.id, idempotency_key="k1") == receipt  # retry after a restore
    assert ledger2.balances["buyer"] == 91
    market2.accept(open_.id)
    assert ledger2.balances["buyer"] == 82 and ledger2.total() == 100
    assert market2.propose("buyer", "ann", [item]).id not in (paid.id, open_.id)
    assert _ids(market2.search("simple")) == _ids(market.search("simple"))
    # Even a marketplace that forgot the acceptance cannot charge twice: the ledger remembers.
    amnesiac = kit.Marketplace.from_state(json.loads(json.dumps(wire["m"]).replace(
        '"accepted"', '"open"')), ledger2)
    amnesiac.accept(paid.id, idempotency_key="k1")
    assert ledger2.balances["buyer"] == 82 and ledger2.total() == 100


MARKET_OPS = st.lists(st.one_of(
    st.tuples(st.just("propose"), st.sampled_from(SEATS), st.sampled_from(SEATS),
              st.integers(1, 4), st.decimals(min_value=0, max_value=30, places=2).map(float)),
    st.tuples(st.just("accept"), st.integers(0, 6), st.sampled_from([None, "k1", "k2"])),
    st.tuples(st.just("reject"), st.integers(0, 6)),
), max_size=30)


@settings(max_examples=200, deadline=None)
@given(ops=MARKET_OPS)
def test_marketplace_never_double_charges_and_conserves_the_ledger(
        ops: list[tuple[Any, ...]]) -> None:
    ledger = kit.AtomicLedger(dict.fromkeys(SEATS, 50))
    market, ids = kit.Marketplace(ledger), []
    for op in ops:
        try:
            if op[0] == "propose":
                ids.append(market.propose(op[1], op[2], [
                    {"id": "i", "item_name": "i", "quantity": op[3], "unit_price": op[4]}]).id)
            elif op[1] < len(ids):
                kwargs = {"idempotency_key": op[2]} if op[0] == "accept" else {}
                getattr(market, op[0])(ids[op[1]], **kwargs)
        except kit.KitError:
            pass
        assert ledger.total() == ledger.initial_total == 150
        expected = dict.fromkeys(SEATS, Fraction(50))
        for record in market.proposals.values():  # each accepted proposal moved money once
            if record["status"] == "accepted":
                total = _frac(record["proposal"]["total_price"])
                expected[record["buyer"]] -= total
                expected[record["seller"]] += total
        assert {s: _frac(v) for s, v in ledger.balances.items()} == expected
        assert all(v >= 0 for v in ledger.balances.values())


# --------------------------------------------------------------------------- PrivateDMs


def _text(events: Any) -> str:
    return json.dumps([e.to_dict() for e in events])


async def test_private_dms_are_invisible_to_third_seats_and_the_public_lens() -> None:
    port, dms = _port(), kit.PrivateDMs()
    assert dms.free_text is True
    event = dms.send(port.emit, "a", "b", CANARY)
    assert isinstance(event, Event) and event.vis == ("a", "b") and event.seat == "a"
    assert event.data == {"from": "a", "to": "b", "text": CANARY}
    for lens, sees in (("seat:a", True), ("seat:b", True), ("seat:c", False),
                       ("public", False)):
        assert (CANARY in _text(redact(port.events, lens))) is sees, lens
    for seat, sees in (("a", True), ("b", True), ("c", False)):  # the live per-seat stream
        batch = await port.observe(seat, 0)
        assert (CANARY in _text(batch.events)) is sees, seat


def test_private_dms_reject_self_unknown_and_non_text() -> None:
    port, dms = _port(), kit.PrivateDMs()
    for args in (("a", "a", "hi"), ("a", "ghost", "hi"), ("ghost", "a", "hi"),
                 ("a", "b", ""), ("a", "b", 7), ("a", "b", None)):
        with pytest.raises(ValueError):
            dms.send(port.emit, *args)
    assert port.events == []


def test_private_dms_topology_blocks_disallowed_edges() -> None:
    port = _port()
    line = kit.PrivateDMs({"a": ["b"], "b": ("a", "c"), "c": {"b"}})  # a - b - c
    line.send(port.emit, "a", "b", "ok")
    line.send(port.emit, "c", "b", "ok")
    sent = len(port.events)
    for args in (("a", "c", CANARY), ("c", "a", CANARY), ("a", "a", CANARY),
                 ("a", "ghost", CANARY), ("ghost", "a", CANARY)):
        with pytest.raises(kit.KitError):
            line.send(port.emit, *args)
    assert len(port.events) == sent and CANARY not in _text(port.events)
    one_way = kit.PrivateDMs({"a": ["b"], "b": []})  # adjacency is directed as written
    one_way.send(port.emit, "a", "b", "ok")
    with pytest.raises(kit.KitError):
        one_way.send(port.emit, "b", "a", "no")


def test_private_dms_state_roundtrips_topology_through_json() -> None:
    import json

    for topology in (None, {"a": ["b"], "b": {"c", "a"}, "c": []}):
        dms = kit.PrivateDMs(topology)
        state = json.loads(json.dumps(dms.to_state(), allow_nan=False))
        back = kit.PrivateDMs.from_state(state)
        assert back.to_state() == dms.to_state()
        port = _port()
        if topology is None:
            back.send(port.emit, "a", "b", "ok")
            continue
        back.send(port.emit, "b", "c", "ok")  # allowed edge survives the round trip
        for pair in (("a", "c"), ("c", "a")):  # a disallowed edge stays disallowed
            with pytest.raises(kit.KitError):
                back.send(port.emit, *pair, "no")


# --------------------------------------------------------------------------- PublicBoard


def test_public_board_free_mode_broadcasts_strings() -> None:
    port, board = _port(), kit.PublicBoard()
    assert board.free_text is True
    event = board.post(port.emit, "a", "selling wheat")
    assert event.vis == "public" and event.seat == "a" and event.kind == "board.post"
    assert event.data == {"seat": "a", "content": "selling wheat"}
    for lens in ("public", "seat:b", "seat:c"):
        assert "selling wheat" in _text(redact(port.events, lens))
    for bad in ("", 7, None, {"template": "offer"}):
        with pytest.raises(kit.KitError):
            board.post(port.emit, "a", bad)
    assert len(port.events) == 1 and board.posts == [{"seat": "a", "content": "selling wheat"}]
    clone = kit.PublicBoard.from_state(json.loads(json.dumps(board.to_state())))
    assert clone.to_state() == board.to_state() and clone.free_text is True


def test_public_board_template_mode_validates_fields_and_choices() -> None:
    templates = {"offer": {"item": ["wheat", "ore"], "price": range(1, 4)}, "pass": {}}
    port, board = _port(), kit.PublicBoard("template", templates)
    assert board.free_text is False
    good = {"template": "offer", "fields": {"item": "ore", "price": 3}}
    assert board.post(port.emit, "b", good).data == {"seat": "b", "content": good}
    board.post(port.emit, "b", {"template": "pass", "fields": {}})
    for bad in ("free text", {"template": "bribe", "fields": {}},
                {"template": "offer", "fields": {"item": "ore"}},  # missing field
                {"template": "offer", "fields": {"item": "ore", "price": 3, "note": "psst"}},
                {"template": "offer", "fields": {"item": "gold", "price": 3}},
                {"template": "offer", "fields": {"item": "ore", "price": True}},  # bool != 1
                {"template": "offer", "fields": {"item": "ore", "price": 4}},
                {"template": "offer", "fields": {"item": "ore", "price": 3}, "extra": "psst"},
                {"template": "offer"}, {"fields": {}}):
        with pytest.raises(kit.KitError):
            board.post(port.emit, "b", bad)
    assert len(port.events) == 2 == len(board.posts)
    clone = kit.PublicBoard.from_state(json.loads(json.dumps(board.to_state())))
    assert clone.to_state() == board.to_state() and clone.free_text is False
    with pytest.raises(kit.KitError):
        clone.post(port.emit, "b", "still no free text after a restore")


def test_public_board_constructor_guards() -> None:
    for args in (("shout",), ("template",), ("template", {}), ("free", {"t": {}})):
        with pytest.raises(kit.KitError):
            kit.PublicBoard(*args)


# ------------------------------------------------------------------------------ TickKit


class Bid(kit.Action):
    """Bid for this tick's prize."""

    amount: int = Field(ge=0, le=10)


class Move(kit.Action):
    """Add `delta` to the shared counter."""

    delta: int = Field(ge=1, le=3)
    note: str | None = None


class Fold(kit.Action):
    """Skip this turn."""


class AuctionState(kit.TickState):
    scores: dict[str, int] = {}
    seen: list[list[str]] = []


class Auction(kit.TickKit):
    """Simultaneous: every seat bids each tick; three ticks."""

    schedule = kit.Simultaneous
    actions = (Bid,)
    State = AuctionState

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return tuple(SeatSpec(s, "player") for s in SEATS)

    def opening(self, state: AuctionState, emit: Any) -> None:
        emit("scores", {"scores": state.scores, "tick": state.tick})

    def step(self, state: AuctionState, actions: dict[str, Any], rng: random.Random,
             emit: Any) -> Outcome | None:
        state.seen.append(sorted(actions))
        for seat, bid in actions.items():
            assert isinstance(bid, Bid)
            state.scores[seat] = state.scores.get(seat, 0) + bid.amount + rng.randint(0, 9)
        emit("scores", {"scores": state.scores, "tick": state.tick})
        if state.tick >= 3:
            return Outcome("completed", None, {"scores": dict(state.scores)})
        return None


class CounterState(kit.TickState):
    total: int = 0
    order: list[str] = []


class Counter(kit.TickKit):
    """Sequential: seats take turns adding to a counter until it reaches 12."""

    schedule = kit.Sequential
    actions = (Move, Fold)
    State = CounterState

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return tuple(SeatSpec(s, "player") for s in SEATS)

    def legal(self, state: CounterState, seat_id: str, action: Any) -> str | None:
        return "note may not say 'cheat'" if getattr(action, "note", None) == "cheat" else None

    def step(self, state: CounterState, actions: dict[str, Any], rng: random.Random,
             emit: Any) -> Outcome | None:
        (seat, action), = actions.items()
        state.order.append(seat)
        state.total += action.delta if isinstance(action, Move) else 0
        if state.total >= 12 or state.tick >= 40:
            return Outcome("completed", None, {"total": state.total, "order": state.order})
        return None


RANDOM = dict.fromkeys(SEATS, random_seat)


async def _steady(seat_id: str, port: Any, _rng: random.Random) -> None:
    await random_seat(seat_id, port, random.Random(0))  # same draws however the run was resumed


STEADY = dict.fromkeys(SEATS, _steady)  # a resumed random seat is re-salted: compare with these


async def test_simultaneous_contract_runs_end_to_end_with_random_seats() -> None:
    env, events = Auction(), []
    outcome = await run_trial(env, _trial(), RANDOM, events.append)
    assert outcome.status == "completed" and outcome.fault is None, outcome
    assert env.state.seen == [sorted(SEATS)] * 4  # step ran once per tick, with every seat
    assert env.state.tick == 3 and set(outcome.metrics["scores"]) == set(SEATS)
    ticks = [e.data for e in events if e.kind == "tick"]
    assert ticks == [{"tick": t, "awaiting": list(SEATS)} for t in range(4)]
    assert all(e.vis == "public" for e in events if e.kind in ("tick", "scores"))
    again = await run_trial(Auction(), _trial(), RANDOM)
    other = await run_trial(Auction(), _trial(seed=8), RANDOM)
    assert again.metrics == outcome.metrics != other.metrics  # seeded, named RNG per tick


async def test_action_models_become_frozen_valid_action_specs() -> None:
    env = Counter()
    specs = env.action_specs("a")
    assert [s.name for s in specs] == ["move", "fold"]
    assert all(isinstance(s, ActionSpec) for s in specs)
    assert specs[0].description == "Add `delta` to the shared counter."
    assert specs[0].json_schema["additionalProperties"] is False
    assert schema_error({"delta": 2}, specs[0].json_schema) is None
    assert schema_error({"delta": 2, "note": None}, specs[0].json_schema) is None
    for bad in ({"delta": 9}, {"delta": "2"}, {}, {"delta": 1, "x": 1}, {"delta": True}):
        assert schema_error(bad, specs[0].json_schema), bad
    rng = random.Random(0)
    for spec, model in zip(specs, (Move, Fold), strict=True):
        for _ in range(50):  # whatever `policy:random` samples, the model accepts
            model.model_validate(random_payload(spec.json_schema, rng))
    frozen = json.dumps([(s.name, s.description, s.json_schema) for s in specs], sort_keys=True)
    seen: list[str] = []

    async def spy(seat_id: str, port: ActionPort, rng: random.Random) -> None:
        cursor = 0
        while True:
            obs = await port.observe(seat_id, cursor, 5.0)
            cursor = obs.cursor
            seen.append(json.dumps([(s.name, s.description, s.json_schema)
                                    for s in port.action_specs(seat_id)], sort_keys=True))
            if obs.status == "ended":
                return
            if obs.action_token:
                await port.act(seat_id, obs.action_token, "move", {"delta": 1})

    outcome = await run_trial(env, _trial(), dict.fromkeys(SEATS, spy))
    assert outcome.status == "completed" and len(seen) > 12 and set(seen) == {frozen}
    assert all(env.action_specs(s) == specs for s in SEATS)  # same catalog for idle seats too


async def test_sequential_awaits_only_the_active_seat_in_order() -> None:
    env, owed, acks = Counter(), [], []

    async def probe(seat_id: str, port: ActionPort, rng: random.Random) -> None:
        cursor = 0
        while True:
            obs = await port.observe(seat_id, cursor, 5.0)
            cursor = obs.cursor
            if obs.status == "ended":
                return
            if obs.action_token:
                owed.append((seat_id, tuple(s for s in SEATS if env.awaiting(s))))
                if seat_id == "b" and not acks:  # an illegal move is bounced, then retried
                    acks.append(await port.act(seat_id, obs.action_token, "move",
                                               {"delta": 1, "note": "cheat"}))
                    assert env.awaiting("b") and env.state.order == ["a"]
                await port.act(seat_id, obs.action_token, "move", {"delta": 1})

    events: list[Event] = []
    outcome = await run_trial(env, _trial(), dict.fromkeys(SEATS, probe), events.append)
    assert outcome.status == "completed" and outcome.metrics["total"] == 12
    assert outcome.metrics["order"] == list(SEATS) * 4  # strict rotation, one seat per tick
    assert owed == [(s, (s,)) for s in SEATS * 4]  # only the active seat ever owes a move
    assert acks == [ActionAck("rejected", "illegal_action", "note may not say 'cheat'")]
    assert [e.data["awaiting"] for e in events if e.kind == "tick"] == [[s] for s in SEATS * 4]
    assert not any(env.awaiting(s) for s in SEATS)

    random_run = await run_trial(Counter(), _trial(), RANDOM)
    assert random_run.status == "completed" and random_run.metrics["total"] >= 12
    order = random_run.metrics["order"]
    assert order == [SEATS[i % 3] for i in range(len(order))]


@pytest.mark.parametrize("contract", [Auction, Counter])
async def test_tick_boundary_pauses_saves_and_resumes(contract: Any) -> None:
    paused_states: list[dict[str, Any]] = []
    env = contract()
    paused = await run_trial(env, _trial(), RANDOM, stop_at=("tick", 2),
                             on_pause=paused_states.append)
    assert paused == Outcome("paused", None, {"tick": 2}, "paused at tick 2")
    (snapshot,) = paused_states
    assert snapshot == json.loads(json.dumps(env.save_state(), allow_nan=False))
    assert snapshot["state"]["tick"] == 2
    progress = "seen" if contract is Auction else "order"
    assert len(snapshot["state"][progress]) == 2  # ticks 0 and 1 were played, tick 2 was not

    resumed_env, events = contract(), []
    resumed = await run_trial(resumed_env, _trial(), RANDOM, events.append,
                              initial_state=snapshot)
    assert resumed.status == "completed", resumed
    ticks = [e.data["tick"] for e in events if e.kind == "tick"]
    assert ticks[0] == 2 and ticks == list(range(2, 2 + len(ticks)))  # picks up where it left
    history = getattr(resumed_env.state, progress)
    assert history[:2] == snapshot["state"][progress] and len(history) == 2 + len(ticks)
    never = await run_trial(contract(), _trial(), RANDOM, stop_at=("tick", 999))
    assert never.status == "completed"
    assert (await run_trial(contract(), _trial(), RANDOM, stop_at=("tick", 0))).metrics == {
        "tick": 0}


async def test_hand_edited_state_diverges_on_resume() -> None:
    states: list[dict[str, Any]] = []
    await run_trial(Auction(), _trial(), RANDOM, stop_at=("tick", 2), on_pause=states.append)
    snapshot = states[0]
    edited = json.loads(json.dumps(snapshot))
    edited["state"]["scores"]["a"] += 1000
    plain = await run_trial(Auction(), _trial(), STEADY, initial_state=snapshot)
    again = await run_trial(Auction(), _trial(), STEADY, initial_state=snapshot)
    forked = await run_trial(Auction(), _trial(), STEADY, initial_state=edited)
    assert plain.metrics == again.metrics  # resume is deterministic
    assert forked.metrics["scores"]["a"] == plain.metrics["scores"]["a"] + 1000
    assert forked.metrics["scores"]["b"] == plain.metrics["scores"]["b"]
    bad = await run_trial(Auction(), _trial(), RANDOM,
                          initial_state={"state": {"tick": "soon"}, "helpers": {}})
    assert (bad.status, bad.fault) == ("error", "env")  # a corrupt snapshot fails closed


class Pay(kit.Action):
    """Pay the next seat."""

    amount: int = Field(ge=1, le=5)


@functools.cache
def _bazaar(board_mode: str, declare_free_text: bool) -> type:
    class Bazaar(kit.TickKit):
        """Sequential payments over helpers that must survive pause and resume."""

        schedule = kit.Sequential
        actions = (Pay,)
        free_text = declare_free_text

        def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
            return tuple(SeatSpec(s, "trader") for s in SEATS)

        def setup(self, ctx: Any) -> kit.TickState:
            self.ledger = kit.AtomicLedger(dict.fromkeys(SEATS, 20))
            self.market = kit.Marketplace(self.ledger)
            self.board = kit.PublicBoard(board_mode, {"paid": {"amount": range(1, 6)}}
                                         if board_mode == "template" else None)
            return kit.TickState()

        def step(self, state: kit.TickState, actions: dict[str, Any], rng: random.Random,
                 emit: Any) -> Outcome | None:
            (seat, pay), = actions.items()
            self.ledger.transfer(seat, SEATS[(SEATS.index(seat) + 1) % 3], pay.amount,
                                 ref=f"tick-{state.tick}")
            self.board.post(emit, seat, {"template": "paid", "fields": {"amount": pay.amount}}
                            if board_mode == "template" else f"paid {pay.amount}")
            if state.tick >= 5:
                return Outcome("completed", None, {"balances": {
                    s: int(v) for s, v in self.ledger.balances.items()}})
            return None

    return Bazaar


async def test_helpers_on_the_contract_survive_pause_and_resume() -> None:
    contract = _bazaar("template", False)
    full = await run_trial(contract(), _trial(), RANDOM)
    assert full.status == "completed" and sum(full.metrics["balances"].values()) == 60
    states: list[dict[str, Any]] = []
    env = contract()
    await run_trial(env, _trial(), RANDOM, stop_at=("tick", 3), on_pause=states.append)
    snapshot = states[0]
    assert set(snapshot["helpers"]) == {"ledger", "market", "board"}
    assert snapshot["helpers"]["ledger"] == json.loads(json.dumps(env.ledger.to_state()))
    assert len(snapshot["helpers"]["board"]["posts"]) == 3
    assert set(snapshot["helpers"]["ledger"]["refs"]) == {"tick-0", "tick-1", "tick-2"}

    resumed_env = contract()
    resumed = await run_trial(resumed_env, _trial(), STEADY, initial_state=snapshot)
    assert resumed.status == "completed" and sum(resumed.metrics["balances"].values()) == 60
    assert resumed_env.market.ledger is resumed_env.ledger  # shared references survive
    assert len(resumed_env.board.posts) == 6 and resumed_env.board.posts[:3] == snapshot[
        "helpers"]["board"]["posts"]
    assert set(resumed_env.ledger.to_state()["refs"]) == {f"tick-{t}" for t in range(6)}

    rich = json.loads(json.dumps(snapshot))
    rich["helpers"]["ledger"]["balances"]["a"] += 500
    forked = await run_trial(contract(), _trial(), STEADY, initial_state=rich)
    assert forked.metrics["balances"]["a"] == resumed.metrics["balances"]["a"] + 500


async def test_free_text_helpers_require_the_contract_to_declare_free_text() -> None:
    silent = await run_trial(_bazaar("free", False)(), _trial(), RANDOM)
    assert (silent.status, silent.fault) == ("error", "env") and "free_text" in silent.reason
    declared = _bazaar("free", True)
    assert declared.free_text is True and kit.TickKit.free_text is False
    assert (await run_trial(declared(), _trial(), RANDOM)).status == "completed"


async def test_kit_step_crash_is_an_env_error_and_default_step_is_abstract() -> None:
    class Bare(kit.TickKit):
        actions = (Fold,)

        def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
            return (SeatSpec("a", "player"), SeatSpec("b", "player"))

    outcome = await asyncio.wait_for(
        run_trial(Bare(), _trial(("a", "b")), dict.fromkeys(("a", "b"), random_seat)), 10)
    assert (outcome.status, outcome.fault) == ("error", "env")
    assert "NotImplementedError" in outcome.reason and "step" in outcome.reason


# ------------------------------------------------------------------------- kit_catalog


def test_kit_catalog_is_json_and_every_snippet_runs() -> None:
    catalog = kit.kit_catalog()
    assert [entry["name"] for entry in catalog] == [
        "TurnContract", "LiveContract", "PublicBoard", "PrivateDMs", "AtomicLedger", "Marketplace"]
    assert json.loads(json.dumps(catalog, allow_nan=False)) == catalog
    by_name = {entry["name"]: entry for entry in catalog}
    for entry in catalog:
        assert set(entry) == {"name", "summary", "options", "actions", "visibility", "snippet"}
        assert entry["summary"] and entry["visibility"] and entry["actions"]
        emitted: list[tuple[str, dict[str, Any], Any]] = []

        def emit(kind: str, data: dict[str, Any], *, vis: Any = "public",
                 seat: str | None = None, _log: list = emitted) -> SimpleNamespace:
            _log.append((kind, data, vis))
            return SimpleNamespace(kind=kind, data=data, vis=vis, seat=seat)

        exec(compile(entry["snippet"], entry["name"], "exec"), {"emit": emit})
        if entry["name"] in ("PublicBoard", "PrivateDMs"):
            assert emitted, entry["name"]
    assert by_name["PublicBoard"]["options"] == {"mode": "'free'", "templates": "None"}
    assert by_name["PrivateDMs"]["options"] == {"topology": "None"}
    assert set(by_name["AtomicLedger"]["actions"]) >= {"transfer", "hold", "release", "refund"}
    assert set(by_name["Marketplace"]["actions"]) >= {
        "list_item", "search", "propose", "accept", "reject"}
    assert set(by_name["TurnContract"]["actions"]) >= {"step", "setup", "legal", "active"}
    assert set(by_name["LiveContract"]["actions"]) >= {"on_action", "on_timeout", "legal", "active"}
    assert {"duration_s", "max_actions"} <= set(by_name["LiveContract"]["options"])
    assert "public" in by_name["PublicBoard"]["visibility"]
    assert "(sender, recipient)" in by_name["PrivateDMs"]["visibility"]


async def test_tickkit_doc_teaches_public_roles_and_resume_with_a_runnable_stateful_snippet(
        ) -> None:
    (entry,) = [e for e in kit.kit_catalog() if e["name"] == "TurnContract"]
    for needle in ("`SeatSpec.role` is PUBLIC", "vis=(seat,)", 'vis="kernel"', "`--from`",
                   "setup(ctx)", "fresh log", "never deal"):
        assert needle in entry["summary"], needle
    for needle in ("(ContractState)", "ctx.trial.params", 'ctx.rng("deal", 0)', 'emit("brief"',
                   "vis=(", "self.ledger.balances["):
        assert needle in entry["snippet"], needle
    scope: dict[str, Any] = {}
    exec(compile(entry["snippet"], "TurnContract", "exec"), scope)
    contract = next(v for k, v in scope.items() if isinstance(v, type) and k != "TurnContract"
                    and issubclass(v, kit.TurnContract))
    seats = tuple(s.seat_id for s in contract().seats({"cash": 5}))
    trial = Trial("t0", "snippet", {"cash": 5}, 7, "main", tuple((s, "x") for s in seats))
    runners = dict.fromkeys(seats, random_seat)
    first: list[Event] = []
    saved: list[dict[str, Any]] = []
    paused = await run_trial(contract(), trial, runners, first.append, stop_at=("tick", 0),
                             on_pause=saved.append)
    assert paused.status == "paused", paused
    again: list[Event] = []
    resumed = Trial("t1", "snippet", {"cash": 5}, 999, "g1", tuple((s, "x") for s in seats))
    done = await run_trial(contract(), resumed, runners, again.append, initial_state=saved[0])
    assert done.status == "completed", done
    briefs = [[(e.vis, e.data) for e in log if e.kind == "brief"] for log in (first, again)]
    assert briefs[0] and briefs[0] == briefs[1]  # re-emitted from the restored state
    assert all(len(vis) == 1 for vis, _ in briefs[0])  # each brief is that seat's secret
    assert all(not e.kind == "brief" for e in redact(first, "public"))
    assert "5" in {str(data.get("cash")) for _, data in briefs[0]}  # ctx.trial.params reached


def test_ledger_annotations_and_errors_say_what_amounts_it_takes() -> None:
    import typing
    from decimal import Decimal

    for method, arg in ((kit.AtomicLedger.transfer, "amount"), (kit.AtomicLedger.hold, "amount")):
        assert typing.get_type_hints(method)[arg] == Decimal | int | float | str
    init = typing.get_type_hints(kit.AtomicLedger.__init__)["balances"]
    assert typing.get_args(init)[1] == Decimal | int | float | str
    ledger = kit.AtomicLedger({"a": "1.5", "b": Decimal("0.25")})
    with pytest.raises(kit.KitError, match=r"positive.*below 1e12 credits.*do not pre-scale"):
        ledger.transfer("a", "b", 0)
    with pytest.raises(kit.KitError, match=r"non-negative.*<= 6 decimals"):
        kit.AtomicLedger({"a": -1})
    with pytest.raises(kit.KitError, match=r"total must be below 1e12 credits.*do not pre-scale"):
        kit.AtomicLedger({"a": 6 * 10**11, "b": 6 * 10**11})
    (entry,) = [e for e in kit.kit_catalog() if e["name"] == "AtomicLedger"]
    assert 'Decimal("0.25")' in entry["snippet"]
    assert 'ledger.balances["a"]  # Decimal' in entry["snippet"]


async def test_s6a_audit_p0_regressions() -> None:
    # 1. inf/nan rejected on OrderItem & OrderProposal
    with pytest.raises(ValueError):
        kit.OrderItem(id="x", item_name="x", quantity=1, unit_price=float("inf"))
    with pytest.raises(ValueError):
        kit.OrderProposal(id="p", total_price=float("nan"), items=[
            {"id": "x", "item_name": "x", "quantity": 1, "unit_price": 1}])
    # 2. Marketplace.from_state deep-copies proposals so sibling branches never alias
    l0 = kit.AtomicLedger({"buyer": 50, "seller": 0})
    m0 = kit.Marketplace(l0)
    p = m0.propose("buyer", "seller", [{"id": "t", "item_name": "tea", "quantity": 1,
                                        "unit_price": 10}])
    snap = m0.to_state()
    l1, l2 = kit.AtomicLedger.from_state(l0.to_state()), kit.AtomicLedger.from_state(l0.to_state())
    m1, m2 = kit.Marketplace.from_state(snap, l1), kit.Marketplace.from_state(snap, l2)
    m1.accept(p.id, idempotency_key="k1")
    m2.accept(p.id, idempotency_key="k2")
    assert l1.balances["seller"] == 10 and l2.balances["seller"] == 10
    # 3. propose rejects typos, precision drift, and survives edited proposal deletion
    with pytest.raises(TypeError):
        m0.propose("buyer", "seller", [{"id": "t", "item_name": "tea", "quantity": 1,
                                        "unit_price": 10}], special_instruction="typo")  # type: ignore[call-arg]
    with pytest.raises(kit.KitError):
        m0.propose("buyer", "seller", [{"id": "t", "item_name": "tea", "quantity": 1,
                                        "unit_price": 10}], total_price="10000000000.123456")  # type: ignore[arg-type]
    # 4. AtomicLedger total < 1e12, orphaned escrow rejected, huge int is KitError
    with pytest.raises(kit.KitError):
        kit.AtomicLedger({"a": 999_999_999_999, "b": 1})
    with pytest.raises(kit.KitError):
        kit.AtomicLedger({"a": 10**5000})
    with pytest.raises(kit.KitError):
        kit.AtomicLedger.from_state({"balances": {"a": 10}, "escrows": {"e": ["ghost", 5]},
                                     "refs": {}})
    # 5. SendDM -> send_dm, TickState extra="forbid", bad schedule & instance free_text bypass
    class SendDM(kit.Action):
        text: str

    class BadSched(kit.TickKit):
        schedule, actions = "Sequential", (SendDM,)
        def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
            return (SeatSpec("a", "p"), SeatSpec("b", "p"))
        def step(self, state: Any, actions: Any, rng: Any, emit: Any) -> Any:
            return None

    assert [s.name for s in BadSched().action_specs("a")] == ["send_dm"]
    with pytest.raises(ValueError):
        kit.TickState.model_validate({"tick": 0, "typo": 1})
    out = await run_trial(BadSched(), _trial(("a", "b")), dict.fromkeys(("a", "b"), random_seat))
    assert (out.status, out.fault) == ("error", "env") and "schedule" in out.reason
