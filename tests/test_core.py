"""S1 tests for `loop.core` — the kernel contract (SPEC-LOOP-CORE v8.0 §2).

API: `Event(seq, kind, data, vis="public"|"kernel"|non-empty tuple[seat_id,...], seat=None,
ts="", v="loop-events/1")` frozen, `.to_dict()`/`Event.from_dict(d)`; `ActionSpec(name,
description, json_schema)` (any JSON-serializable schema object); `ObsBatch(status, cursor,
action_token, events, deadline_s=None)`; `ActionAck(status, code=None, reason=None,
next_obs=None)`; `SeatSpec(seat_id, role, on_no_action="void"|"env_managed")`;
`Trial(trial_id, contract, params, seed, branch, seats=((seat_id, agent), ...))`;
`Outcome(status, fault=None, metrics={}, reason="")` + `.public()`; `InfraError`.
`MediatedPort(env, trial, sink=None)` owns `.events`, `.emit(...)`, `.ctx` (`EnvContext(trial,
emit, rng)`), `.begin(timeout)`, `.end()`; `observe(seat, cursor, timeout_s=0.0)` long-polls.
Seats get `seat_port(port, seat_id)` and run as `async def run_seat(seat_id, port, rng)`.
`redact(events, lens)`; `make_rng(seed, branch, stream, key)`; `random_payload(schema, rng)`;
`async run_trial(env, trial, runners, sink=None, *, trial_timeout_sec, connect_timeout_sec)`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, Field

FIXTURE = Path(__file__).parent / "fixtures" / "sealed_bid.events.jsonl"
SEAT_POOL = ["seat_0", "seat_1", "seat_10", "seat_1_x", "s"]
ADD_SCHEMA = {
    "type": "object",
    "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 5}},
    "required": ["n"],
    "additionalProperties": False,
}


# --------------------------------------------------------------------------- helpers


def _fixture_events() -> list[Any]:
    from loop.core import Event

    return [Event.from_dict(json.loads(line)) for line in FIXTURE.read_text().splitlines()]


def _authorized(vis: Any, lens: str) -> bool:
    if vis == "public":
        return True
    if lens.startswith("seat:") and isinstance(vis, tuple):
        return lens.removeprefix("seat:") in vis
    return False


def _dump(events: list[Any]) -> str:
    return json.dumps([e.to_dict() for e in events], sort_keys=True)


def _contains_key(obj: Any, key: str) -> bool:
    if isinstance(obj, dict):
        return key in obj or any(_contains_key(v, key) for v in obj.values())
    if isinstance(obj, list | tuple):
        return any(_contains_key(v, key) for v in obj)
    return False


def _trial(*, n_seats: int = 2, seed: int = 42, branch: str = "") -> Any:
    from loop.core import Trial

    seats = tuple((f"seat_{i}", "test") for i in range(n_seats))
    return Trial("trial-test", "counter", {}, seed, branch, seats)


class CounterEnv:
    """Toy contract: each seat owes `turns` decisions; an accepted `add` bumps `total` and
    emits a public consequence; `n == 4` is an env-side reject. `paused` seats owe nothing
    (`awaiting` is False) yet keep their frozen `action_specs` catalog."""

    def __init__(self, *, n_seats: int = 2, turns: int = 1, on_no_action: str = "void",
                 start_delay: float = 0.0, wait_forever: bool = False,
                 fail_in: str | None = None, idle_sec: float = 0.3,
                 secret: str = "") -> None:
        self.n_seats, self.turns, self.on_no_action = n_seats, turns, on_no_action
        self.start_delay, self.wait_forever = start_delay, wait_forever
        self.fail_in, self.idle_sec, self.secret = fail_in, idle_sec, secret
        self.total, self.applied, self.closed, self.spec_calls = 0, 0, 0, 0
        self.acted: dict[str, int] = {}
        self.paused: set[str] = set()
        self.ctx: Any = None

    def seats(self, params: dict) -> tuple:
        from loop.core import SeatSpec

        return tuple(SeatSpec(f"seat_{i}", "player", self.on_no_action)
                     for i in range(self.n_seats))

    async def start(self, ctx: Any) -> None:
        self.ctx = ctx
        await asyncio.sleep(self.start_delay)
        if self.fail_in == "start":
            raise RuntimeError(f"env start boom {self.secret}")
        ctx.emit("setup.done", {"ready": True})

    def action_specs(self, seat_id: str) -> tuple:
        from loop.core import ActionSpec

        if self.fail_in == "action_specs":
            raise RuntimeError(f"env action_specs boom {self.secret}")
        return (ActionSpec("add", "Add n to the shared counter.", ADD_SCHEMA),)

    def awaiting(self, seat_id: str) -> bool:
        self.spec_calls += 1
        if self.fail_in == "awaiting":
            raise RuntimeError(f"env awaiting boom {self.secret}")
        return seat_id not in self.paused and self.acted.get(seat_id, 0) < self.turns

    async def act(self, seat_id: str, action_id: str, name: str, payload: dict) -> Any:
        from loop.core import ActionAck

        await asyncio.sleep(0)  # yield so concurrent callers interleave
        if self.fail_in == "act":
            raise RuntimeError(f"env act boom {self.secret}")
        n = payload.pop("n")  # mutating our copy must never reach the caller or the log
        if n == 4:
            return ActionAck("rejected", "env_rule")
        self.applied += 1
        self.total += n
        self.acted[seat_id] = self.acted.get(seat_id, 0) + 1
        self.ctx.emit("counter.changed", {"total": self.total})
        return ActionAck("accepted", None)

    async def wait(self, ctx: Any) -> Any:
        from loop.core import Outcome

        if self.fail_in == "wait":
            raise RuntimeError(f"env wait boom {self.secret}")
        if self.wait_forever:
            await asyncio.Event().wait()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.idle_sec
        while len(self.acted) < self.n_seats and loop.time() < deadline:
            await asyncio.sleep(0.01)
        total = float("nan") if self.fail_in == "metrics" else self.total
        return Outcome("completed", metrics={"total": total})

    async def close(self, ctx: Any) -> None:
        self.closed += 1


async def _until_ready(port: Any, seat_id: str) -> Any:
    """Long-poll until the seat owes a decision (or the trial ended)."""
    cursor = 0
    while True:
        obs = await port.observe(seat_id, cursor, 5.0)
        if obs.action_token or obs.status == "ended":
            return obs
        cursor = obs.cursor


async def _until_ended(port: Any, seat_id: str) -> None:
    cursor = 0
    while True:
        obs = await port.observe(seat_id, cursor, 5.0)
        if obs.status == "ended":
            return
        cursor = obs.cursor


async def _act_once(seat_id: str, port: Any, rng: Any) -> None:
    obs = await _until_ready(port, seat_id)
    ack = await port.act(seat_id, obs.action_token, "add", {"n": 1})
    assert ack.status == "accepted"


async def _do_nothing(seat_id: str, port: Any, rng: Any) -> None:
    return None


async def _ported(**env_kw: Any) -> tuple[Any, Any, Any]:
    """A live port with the ready barrier already lifted, driven by hand (no seat tasks)."""
    from loop.core import MediatedPort

    env = CounterEnv(**{"turns": 3, **env_kw})
    port = MediatedPort(env, _trial())
    await env.start(port.ctx)
    port.begin(5.0)
    return env, port.ctx, port


# ------------------------------------------------------------------- dataclasses


def test_event_defaults_frozen_and_golden_roundtrip() -> None:
    import dataclasses

    from loop.core import Event

    ev = Event(seq=0, kind="x", data={"a": 1})
    assert ev.v == "loop-events/1" and ev.vis == "public" and ev.seat is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        ev.seq = 5  # type: ignore[misc]
    lines = FIXTURE.read_text().splitlines()
    for line in lines:
        ev = Event.from_dict(json.loads(line))
        assert not isinstance(ev.vis, list), "JSON list vis must become a tuple"
        assert json.dumps(ev.to_dict(), sort_keys=True, separators=(",", ":")) == line
        assert set(ev.to_dict()) == {"data", "kind", "seat", "seq", "ts", "v", "vis"}


@pytest.mark.parametrize("bad_vis", ["seat_0", "PUBLIC", "", ("seat_0", 3), (), []])
def test_event_rejects_ambiguous_or_empty_vis(bad_vis: Any) -> None:
    from loop.core import Event

    with pytest.raises(ValueError):
        Event(seq=0, kind="x", data={}, vis=bad_vis)


def test_value_dataclasses_match_spec_v8_field_order() -> None:
    import dataclasses

    from loop.core import ActionAck, ActionSpec, EnvContext, ObsBatch, Outcome, SeatSpec, Trial

    def fields(cls: type) -> list[str]:
        return [f.name for f in dataclasses.fields(cls)]

    assert fields(ActionSpec) == ["name", "description", "json_schema"]
    assert fields(ObsBatch) == ["status", "cursor", "action_token", "events", "deadline_s"]
    assert fields(ActionAck) == ["status", "code", "reason", "next_obs"]
    assert fields(SeatSpec) == ["seat_id", "role", "on_no_action"]
    assert fields(Trial) == ["trial_id", "contract", "params", "seed", "branch", "seats",
                             "from_state", "tags"]
    assert fields(Outcome) == ["status", "fault", "metrics", "reason"]
    assert fields(EnvContext) == ["trial", "emit", "rng", "boundary"], "no raw log, no trial_dir"
    obs = ObsBatch("waiting", 0, None, ())
    assert obs.deadline_s is None
    ack = ActionAck("rejected", "idempotency_conflict")
    assert (ack.reason, ack.next_obs) == (None, None)
    assert SeatSpec("seat_0", "bidder").on_no_action == "void"
    trial = Trial("t1", "c", {}, 7, "g0", (("seat_0", "policy:random"),))
    assert trial.from_state is None and trial.tags == {}
    out = Outcome("completed")
    assert out.fault is None and out.metrics == {} and out.reason == ""


@pytest.mark.parametrize(
    "kwargs",
    [
        {"status": "done"},
        {"status": "completed", "fault": "gremlins"},
        {"status": "error", "fault": "Agent"},
    ],
)
def test_outcome_rejects_unknown_literals(kwargs: dict) -> None:
    from loop.core import Outcome

    with pytest.raises(ValueError):
        Outcome(**kwargs)


def test_seatspec_rejects_unknown_on_no_action() -> None:
    from loop.core import SeatSpec

    for ok in ("void", "env_managed"):
        assert SeatSpec("s", "player", on_no_action=ok).on_no_action == ok
    with pytest.raises(ValueError):
        SeatSpec("s", "player", on_no_action="skip")


@pytest.mark.parametrize(
    "bad", ["..", "../../etc", "a/b", "seat.0", "Seat_0", "", "-x", "_x", "a" * 49, "a b", None]
)
def test_seat_id_must_be_a_safe_path_component(bad: Any) -> None:
    from loop.core import Event, SeatSpec, redact

    with pytest.raises(ValueError):
        SeatSpec(bad, "player")
    with pytest.raises(ValueError):
        redact([Event(seq=0, kind="x", data={})], f"seat:{bad}")
    for ok in ("0", "seat_0", "a-b_c", "a" * 48):
        assert SeatSpec(ok, "player").seat_id == ok


def test_actionspec_validates_its_name_and_keeps_schema_annotations() -> None:
    from loop.core import ActionSpec

    with pytest.raises(ValueError):
        ActionSpec("bad name!", "x", ADD_SCHEMA)
    assert ActionSpec("submit-Bid_1", "x", ADD_SCHEMA).name == "submit-Bid_1"
    with_defaults = {
        "type": "object",
        "title": "Bid",
        "properties": {"amount": {"type": "integer", "minimum": 0, "default": 0, "examples": [10]}},
    }
    assert ActionSpec("bid", "x", with_defaults).json_schema == with_defaults


async def test_emit_assigns_contiguous_global_seq_and_validates_vis() -> None:
    env, ctx, port = await _ported()
    base = len(port.events)
    a = ctx.emit("a", {"x": 1})
    b = ctx.emit("b", {"x": 2}, vis="kernel")
    c = ctx.emit("c", {"x": 3}, vis=("seat_1",), seat="seat_1")
    assert [e.seq for e in (a, b, c)] == [base, base + 1, base + 2]
    assert port.events[base:] == [a, b, c]
    assert c.vis == ("seat_1",) and c.seat == "seat_1"
    for bad in ((), ("seat_9",), ("seat_0", "ghost")):
        with pytest.raises(ValueError):
            ctx.emit("d", {}, vis=bad)
    assert len(port.events) == base + 3, "a rejected emit must leave no trace"


# ------------------------------------------------------------------------ redact

_vis = st.one_of(
    st.just("public"),
    st.just("kernel"),
    st.lists(st.sampled_from(SEAT_POOL), min_size=1, max_size=3, unique=True).map(tuple),
)
_raw_events = st.lists(
    st.tuples(
        st.integers(min_value=0, max_value=10_000),
        st.sampled_from(["a", "b", "metric", "private.valuation"]),
        _vis,
        st.dictionaries(st.sampled_from(["k", "secret"]), st.integers(), max_size=2),
    ),
    max_size=40,
)
_lens = st.one_of(st.just("public"), st.sampled_from(SEAT_POOL).map(lambda s: f"seat:{s}"))


@settings(max_examples=300, deadline=None)
@given(raw=_raw_events, lens=_lens)
def test_redact_property_zero_leak_and_contiguous_seq(raw: list, lens: str) -> None:
    from loop.core import Event, redact

    events = [Event(seq=s, kind=k, data=d, vis=v) for s, k, v, d in raw]
    snapshot = [e.to_dict() for e in events]
    out = redact(iter(events), lens)  # must accept a one-shot iterable
    assert [e.seq for e in out] == list(range(len(out)))
    assert all(e.vis != "kernel" for e in out)
    assert all(_authorized(e.vis, lens) for e in out)
    expected = [(e.kind, e.data, e.vis) for e in events if _authorized(e.vis, lens)]
    assert [(e.kind, e.data, e.vis) for e in out] == expected
    assert [e.to_dict() for e in events] == snapshot, "redact must not mutate its input"
    assert [e.to_dict() for e in redact(out, lens)] == [e.to_dict() for e in out]


@pytest.mark.parametrize(
    "lens", ["kernel", "", "seat:", "seat", "Public", "seat_0", "public ", "seat:seat_0:x", None]
)
def test_redact_rejects_invalid_lens(lens: Any) -> None:
    from loop.core import redact

    with pytest.raises(ValueError):
        redact(_fixture_events(), lens)


def test_redact_seat_prefix_is_not_substring_match() -> None:
    from loop.core import Event, redact

    events = [Event(seq=0, kind="p", data={"who": "seat_10"}, vis=("seat_10",))]
    assert redact(events, "seat:seat_1") == []
    assert len(redact(events, "seat:seat_10")) == 1


@pytest.mark.parametrize(
    ("lens", "present", "absent"),
    [
        ("public", [], ["SECRET_VAL_S0", "SECRET_VAL_S1"]),
        ("seat:seat_0", ["SECRET_VAL_S0"], ["SECRET_VAL_S1"]),
        ("seat:seat_1", ["SECRET_VAL_S1"], ["SECRET_VAL_S0"]),
    ],
)
def test_golden_fixture_redaction(lens: str, present: list, absent: list) -> None:
    from loop.core import redact

    out = redact(_fixture_events(), lens)
    text = _dump(out)
    assert [e.seq for e in out] == list(range(len(out)))
    for s in present:
        assert s in text
    for s in absent:
        assert s not in text
    assert all(e.kind != "trial.meta" for e in out)
    assert not _contains_key([e.to_dict() for e in out], "seed")
    assert all(42 not in e.data.values() for e in out)
    assert out[0].kind == "trial.start" and out[-1].kind == "trial.end"


def test_golden_fixture_public_view_is_exact() -> None:
    from loop.core import redact

    out = redact(_fixture_events(), "public")
    assert [e.kind for e in out] == ["trial.start", "auction.cleared", "metric", "trial.end"]
    seat0 = redact(_fixture_events(), "seat:seat_0")
    assert [e.kind for e in seat0] == [
        "trial.start",
        "private.valuation",
        "action",
        "auction.cleared",
        "metric",
        "metric",
        "trial.end",
    ]


# --------------------------------------------------------------------------- rng


def test_make_rng_pinned_derivation_and_determinism() -> None:
    from loop.core import make_rng

    digest = hashlib.sha256(b"42:main:valuation:seat_0").digest()
    ref = random.Random(int.from_bytes(digest, "big"))
    got = make_rng(42, "main", "valuation", "seat_0")
    assert [got.random() for _ in range(5)] == [ref.random() for _ in range(5)]
    a = make_rng(42, "", "valuation", "seat_0")
    b = make_rng(42, "", "valuation", "seat_0")
    assert a is not b
    assert [a.random() for _ in range(5)] == [b.random() for _ in range(5)]


@settings(max_examples=100, deadline=None)
@given(
    base=st.tuples(st.integers(0, 2**31), st.text(max_size=5), st.text(max_size=5), st.integers()),
    which=st.integers(0, 3),
)
def test_make_rng_distinct_across_seed_branch_stream_key(base: tuple, which: int) -> None:
    from loop.core import make_rng

    other = list(base)
    other[which] = other[which] + (1 if isinstance(other[which], int) else "~")
    a, b = make_rng(*base), make_rng(*other)
    assert [a.random() for _ in range(4)] != [b.random() for _ in range(4)]


def test_make_rng_isolated_from_global_random_and_hash_seed() -> None:
    from loop.core import make_rng

    state = random.getstate()
    first = make_rng(7, "b", "s", "k").random()
    assert random.getstate() == state, "must not consume the global RNG"
    random.seed(999)
    assert make_rng(7, "b", "s", "k").random() == first
    code = "from loop.core import make_rng; print(repr(make_rng(7, 'b', 's', 'k').random()))"
    outs = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": hs},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for hs in ("0", "1", "12345")
    }
    assert outs == {repr(first)}


def test_ctx_rng_uses_trial_seed_and_branch() -> None:
    from loop.core import MediatedPort, make_rng

    got = MediatedPort(CounterEnv(), _trial(seed=1234, branch="fork-a")).ctx.rng("deal", 3)
    ref = make_rng(1234, "fork-a", "deal", 3)
    assert [got.random() for _ in range(3)] == [ref.random() for _ in range(3)]


# ------------------------------------------------------------ ActionPort.act()


async def test_act_identical_replay_returns_stored_ack_without_reapplying() -> None:
    env, ctx, port = await _ported()
    obs = await port.observe("seat_0", 0)
    ack1 = await port.act("seat_0", obs.action_token, "add", {"n": 2})
    ack2 = await port.act("seat_0", obs.action_token, "add", {"n": 2})
    assert ack1.status == "accepted" and ack2 == ack1
    assert (env.applied, env.total) == (1, 2)


@pytest.mark.parametrize(("name", "payload"), [("add", {"n": 3}), ("sub", {"n": 2})])
async def test_act_same_id_different_call_is_idempotency_conflict(name: str, payload: dict) -> None:
    # Once a token is spent, the stored-ack check takes precedence over schema/name validation.
    env, ctx, port = await _ported()
    obs = await port.observe("seat_0", 0)
    assert (await port.act("seat_0", obs.action_token, "add", {"n": 2})).status == "accepted"
    ack = await port.act("seat_0", obs.action_token, name, payload)
    assert (ack.status, ack.code) == ("rejected", "idempotency_conflict")
    assert (env.applied, env.total) == (1, 2)


@pytest.mark.parametrize(
    ("name", "payload"),
    [("add", {"n": 99}), ("add", {"n": "2"}), ("add", {}), ("add", {"n": 1, "x": 0}),
     ("explode", {"n": 1}), ("add", {"n": 4})],  # last one: env-side rejection
)
async def test_rejected_action_does_not_burn_token(name: str, payload: dict) -> None:
    env, ctx, port = await _ported()
    obs = await port.observe("seat_0", 0)
    bad = await port.act("seat_0", obs.action_token, name, payload)
    assert bad.status == "rejected" and bad.code != "idempotency_conflict"
    assert env.total == 0
    good = await port.act("seat_0", obs.action_token, "add", {"n": 1})
    assert good.status == "accepted" and env.total == 1


async def test_concurrent_duplicate_acts_apply_exactly_once() -> None:
    env, ctx, port = await _ported()
    obs = await port.observe("seat_0", 0)
    acks = await asyncio.gather(
        *(port.act("seat_0", obs.action_token, "add", {"n": 1}) for _ in range(8))
    )
    assert env.applied == 1
    assert all(a == acks[0] and a.status == "accepted" for a in acks)


async def test_act_rejects_foreign_or_stale_tokens() -> None:
    env, ctx, port = await _ported()
    tok0 = (await port.observe("seat_0", 0)).action_token
    foreign = await port.act("seat_1", tok0, "add", {"n": 1})
    assert foreign.status == "rejected" and env.applied == 0
    assert (await port.act("seat_0", tok0, "add", {"n": 1})).status == "accepted"
    tok1 = (await port.observe("seat_0", 0)).action_token
    assert tok1 and tok1 != tok0
    forged = await port.act("seat_0", "not-a-token", "add", {"n": 1})
    ghost = await port.act("seat_9", tok1, "add", {"n": 1})
    assert (forged.code, ghost.code) == ("stale_token", "stale_token") and env.applied == 1
    port.end()  # once nothing is owed there is no token: None must not match "no token"
    for action_id in (None, tok1, ""):
        late = await port.act("seat_0", action_id, "add", {"n": 1})
        assert (late.status, late.code) == ("rejected", "stale_token")
    assert env.applied == 1


async def test_token_is_bound_to_the_decision_and_goes_stale_when_it_closes() -> None:
    env, ctx, port = await _ported()
    old = (await port.observe("seat_0", 0)).action_token
    env.paused.add("seat_0")  # the contract moves on without seat_0 ...
    closed = await port.observe("seat_0", 0)
    assert (closed.status, closed.action_token) == ("waiting", None)
    env.paused.clear()  # ... and later owes it a *new* decision
    new = (await port.observe("seat_0", 0)).action_token
    assert new and new != old
    stale = await port.act("seat_0", old, "add", {"n": 1})
    assert (stale.status, stale.code) == ("rejected", "stale_token") and env.applied == 0
    assert (await port.act("seat_0", new, "add", {"n": 1})).status == "accepted"


@pytest.mark.parametrize("replay", [{"n": True}, {"n": 1.0}, {"n": "1"}])
async def test_idempotency_compares_canonical_json_so_1_is_not_true(replay: dict) -> None:
    env, ctx, port = await _ported()
    tok = (await port.observe("seat_0", 0)).action_token
    first = await port.act("seat_0", tok, "add", {"n": 1})
    assert first.status == "accepted"
    assert await port.act("seat_0", tok, "add", {"n": 1}) == first
    ack = await port.act("seat_0", tok, "add", replay)
    assert (ack.status, ack.code) == ("rejected", "idempotency_conflict")
    assert env.applied == 1


async def test_act_rejects_non_json_payload_and_snapshots_before_the_env() -> None:
    env, ctx, port = await _ported()
    tok = (await port.observe("seat_0", 0)).action_token
    bad = await port.act("seat_0", tok, "add", {"n": {1, 2}})
    nan = await port.act("seat_0", tok, "add", {"n": float("nan")})
    assert (bad.code, nan.code) == ("schema_invalid", "schema_invalid") and env.applied == 0
    mine = {"n": 2}
    assert (await port.act("seat_0", tok, "add", mine)).status == "accepted"
    assert mine == {"n": 2}, "the env mutated the caller's payload"
    logged = [e for e in port.events if e.kind == "action"]
    assert logged[-1].data["payload"] == {"n": 2}, "the env mutated the logged payload"


async def test_action_event_is_seat_private_and_precedes_its_consequences() -> None:
    env, ctx, port = await _ported()
    tok = (await port.observe("seat_0", 0)).action_token
    await port.act("seat_0", tok, "add", {"n": 4})  # env-side reject
    await port.act("seat_0", tok, "add", {"n": 2})
    kinds = [e.kind for e in port.events if e.kind.startswith(("action", "counter"))]
    assert kinds == ["action", "action.rejected", "action", "counter.changed"]
    mine = [e for e in (await port.observe("seat_0", 0)).events if e.kind.startswith("action")]
    theirs = [e for e in (await port.observe("seat_1", 0)).events if e.kind.startswith("action")]
    assert theirs == [] and all(e.vis == ("seat_0",) for e in mine)
    assert mine[-1].data == {"action_id": tok, "name": "add", "payload": {"n": 2}}
    assert mine[1].data == {"action_id": tok, "code": "env_rule"}


async def test_observe_is_seat_redacted_contiguous_cursor_stream() -> None:
    from loop.core import redact

    env, ctx, port = await _ported()
    ctx.emit("deal", {"canary": "CANARY_S0"}, vis=("seat_0",), seat="seat_0")
    ctx.emit("meta", {"seed": 42}, vis="kernel")
    ctx.emit("board", {"n": 1})
    obs = await port.observe("seat_1", 0)
    assert [e.seq for e in obs.events] == list(range(len(obs.events)))
    assert obs.cursor == len(obs.events)
    assert "CANARY_S0" not in _dump(list(obs.events)) and not _contains_key(
        [e.to_dict() for e in obs.events], "seed"
    )
    ctx.emit("board", {"n": 2})
    nxt = await port.observe("seat_1", obs.cursor)
    assert [e.seq for e in nxt.events] == [obs.cursor] and nxt.events[0].data == {"n": 2}
    full = (await port.observe("seat_0", 0)).events
    assert "CANARY_S0" in _dump(list(full))
    for seat_id in ("seat_0", "seat_1"):  # the incremental stream IS the frozen redaction
        live = (await port.observe(seat_id, 0)).events
        assert list(live) == redact(port.events, f"seat:{seat_id}")
    for args in (("seat_9", 0), ("seat_0", -1)):
        with pytest.raises(ValueError):
            await port.observe(*args)


async def test_observe_long_poll_wakes_on_emit_without_busy_polling() -> None:
    env, ctx, port = await _ported()
    env.paused.update({"seat_0", "seat_1"})  # nobody owes a decision: observers must sleep
    cursor = (await port.observe("seat_1", 0)).cursor
    loop = asyncio.get_running_loop()
    t0, calls = loop.time(), env.spec_calls
    idle = await port.observe("seat_1", cursor, 0.3)
    assert (idle.status, idle.events, idle.action_token) == ("waiting", (), None)
    assert 0.25 <= loop.time() - t0 < 2.0, "timeout_s must bound the wait"
    assert env.spec_calls - calls <= 3, "observe() busy-polled the contract while idle"
    assert (await port.observe("seat_1", cursor, 0.0)).status == "waiting"  # 0 = no wait

    waiter = asyncio.ensure_future(port.observe("seat_1", cursor, 30.0))
    await asyncio.sleep(0.05)
    assert not waiter.done()
    t0 = loop.time()
    ctx.emit("board", {"n": 7})
    woke = await asyncio.wait_for(waiter, 1.0)
    assert loop.time() - t0 < 0.5 and [e.data for e in woke.events] == [{"n": 7}]

    waiter = asyncio.ensure_future(port.observe("seat_1", woke.cursor, 30.0))
    await asyncio.sleep(0.05)
    env.paused.clear()  # a state transition with no event: the next kernel wake-up shows it
    ctx.emit("tick", {}, vis="kernel")
    ready = await asyncio.wait_for(waiter, 1.0)
    assert (ready.status, ready.events) == ("ready", ()) and ready.action_token

    env.paused.update({"seat_0", "seat_1"})
    waiter = asyncio.ensure_future(port.observe("seat_1", ready.cursor, 30.0))
    await asyncio.sleep(0.05)
    port.end()
    ended = await asyncio.wait_for(waiter, 1.0)
    assert (ended.status, ended.action_token) == ("ended", None)


# ------------------------------------------------------------------- run_trial


async def test_run_trial_envelope_events_and_seed_only_in_kernel() -> None:
    from loop.core import run_trial

    env, events = CounterEnv(), []
    out = await run_trial(env, _trial(), {"seat_0": _act_once, "seat_1": _act_once}, events.append)
    assert out.status == "completed" and out.metrics["total"] == 2
    assert [e.seq for e in events] == list(range(len(events)))
    assert (events[0].kind, events[0].vis) == ("trial.start", "public")
    assert events[0].data["contract"] == "counter"
    assert (events[1].kind, events[1].vis) == ("trial.meta", "kernel")
    assert events[1].data["seed"] == 42
    assert (events[-1].kind, events[-1].vis) == ("trial.end", "public")
    assert events[-1].data["status"] == "completed"
    public = [e.to_dict() for e in events if e.vis != "kernel"]
    assert not _contains_key(public, "seed")
    assert env.closed == 1


async def test_run_trial_rejects_seat_bindings_that_do_not_match_the_contract() -> None:
    from loop.core import run_trial

    before = asyncio.all_tasks()
    with pytest.raises(ValueError):
        await run_trial(CounterEnv(n_seats=3), _trial(n_seats=2), {})
    with pytest.raises(ValueError, match="seat_1"):  # a missing runner must not leak seat_0's
        await run_trial(CounterEnv(), _trial(), {"seat_0": _act_once})
    assert asyncio.all_tasks() == before


async def test_seats_are_isolated_from_the_kernel_and_from_each_other() -> None:
    from loop.core import run_trial

    class Dealer(CounterEnv):
        async def start(self, ctx: Any) -> None:
            await super().start(ctx)
            for seat_id in ("seat_0", "seat_1"):
                ctx.emit("deal", {"canary": f"CANARY_{seat_id}"}, vis=(seat_id,), seat=seat_id)

    got: dict[str, Any] = {}

    async def snoop(seat_id: str, port: Any, rng: Any) -> None:
        other = "seat_1" if seat_id == "seat_0" else "seat_0"
        obs = await _until_ready(port, seat_id)
        denied = 0
        for call in (port.observe(other, 0), port.act(other, f"{other}:1", "add", {"n": 1})):
            try:
                await call
            except PermissionError:
                denied += 1
        try:
            port.action_specs(other)
        except PermissionError:
            denied += 1
        public = [n for n in dir(port) if not n.startswith("__")]
        seen = _dump(list((await port.observe(seat_id, 0)).events))  # everything it may see
        got[seat_id] = (rng, denied, public, seen)
        await port.act(seat_id, obs.action_token, "add", {"n": 1})
        await _until_ended(port, seat_id)

    env, events = Dealer(), []
    out = await run_trial(env, _trial(), {"seat_0": snoop, "seat_1": snoop}, events.append)
    assert out.status == "completed" and env.applied == 2, "the foreign act must not apply"
    for seat_id, other in (("seat_0", "seat_1"), ("seat_1", "seat_0")):
        rng, denied, public, seen = got[seat_id]
        assert isinstance(rng, random.Random), "seats get an RNG, never an EnvContext"
        assert denied == 3, "a seat reached another seat's view or actions"
        assert sorted(public) == ["act", "action_specs", "observe"], "kernel surface leaked"
        assert f"CANARY_{seat_id}" in seen and f"CANARY_{other}" not in seen
        assert "seed" not in seen and "trial.meta" not in seen
    a, b = got["seat_0"][0].random(), got["seat_1"][0].random()
    assert a != b, "each seat gets its own RNG stream"


async def test_ready_barrier_holds_tokens_and_the_clock_until_every_seat_connects() -> None:
    from loop.core import run_trial

    early: list[Any] = []

    async def eager(seat_id: str, port: Any, rng: Any) -> None:
        early.append(await port.observe(seat_id, 0))  # seat_1 has not connected yet
        await _act_once(seat_id, port, rng)

    async def slow(seat_id: str, port: Any, rng: Any) -> None:
        await asyncio.sleep(0.4)
        await _act_once(seat_id, port, rng)

    env = CounterEnv(start_delay=0.2)
    out = await run_trial(env, _trial(), {"seat_0": eager, "seat_1": slow},
                          trial_timeout_sec=0.3)
    assert out.status == "completed", "start/connect time must not count toward the trial clock"
    obs = early[0]
    assert (obs.status, obs.action_token, obs.deadline_s) == ("waiting", None, None)
    assert "setup.done" in [e.kind for e in obs.events], "seat ran before env.start() finished"


async def test_connect_timeout_is_an_infra_error() -> None:
    from loop.core import run_trial

    async def never_connects(seat_id: str, port: Any, rng: Any) -> None:
        await asyncio.Event().wait()

    env = CounterEnv()
    out = await asyncio.wait_for(
        run_trial(env, _trial(), {"seat_0": _act_once, "seat_1": never_connects},
                  connect_timeout_sec=0.2), timeout=10)
    assert (out.status, out.fault) == ("error", "infra") and "seat_1" in out.reason
    assert env.closed == 1 and env.applied == 0, "nobody may act before the barrier lifts"


async def test_trial_timeout_yields_timeout_fault_and_closes() -> None:
    from loop.core import run_trial

    env = CounterEnv(wait_forever=True)
    out = await asyncio.wait_for(
        run_trial(env, _trial(), {"seat_0": _connect_and_hang, "seat_1": _connect_and_hang},
                  trial_timeout_sec=0.2), timeout=10)
    assert (out.status, out.fault) == ("void", "timeout")
    assert env.closed == 1


async def _connect_and_hang(seat_id: str, port: Any, rng: Any) -> None:
    await port.observe(seat_id, 0)
    await asyncio.Event().wait()


async def test_seat_spinning_on_observe_cannot_starve_the_trial_clock() -> None:
    from loop.core import run_trial

    async def spinner(seat_id: str, port: Any, rng: Any) -> None:
        while True:  # owed a decision, never acts, never sleeps
            await port.observe(seat_id, 0, 5.0)

    out = await asyncio.wait_for(
        run_trial(CounterEnv(wait_forever=True), _trial(),
                  {"seat_0": spinner, "seat_1": spinner}, trial_timeout_sec=0.2), timeout=10)
    assert (out.status, out.fault) == ("void", "timeout")


@pytest.mark.parametrize("fail_in", ["start", "wait"])
async def test_close_always_runs_when_env_raises(fail_in: str) -> None:
    from loop.core import run_trial

    env = CounterEnv(fail_in=fail_in)
    out = await run_trial(env, _trial(), {"seat_0": _act_once, "seat_1": _act_once})
    assert (out.status, out.fault) == ("error", "env")
    assert env.closed == 1


async def test_seat_crash_cancels_surviving_seats_before_run_trial_returns() -> None:
    from loop.core import run_trial

    writes: list[float] = []
    state = {"cancelled": False, "cleaned": False}

    async def busy_writer(seat_id: str, port: Any, rng: Any) -> None:
        await port.observe(seat_id, 0)
        try:
            while True:  # stands in for an LLM seat appending to calls.jsonl
                writes.append(asyncio.get_running_loop().time())
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            state["cancelled"] = True
            await asyncio.sleep(0.05)  # async cleanup must be awaited, not abandoned
            state["cleaned"] = True
            raise

    async def boom(seat_id: str, port: Any, rng: Any) -> None:
        await port.observe(seat_id, 0)
        await asyncio.sleep(0.05)
        raise RuntimeError("agent crashed")

    env = CounterEnv(wait_forever=True)
    before = asyncio.all_tasks()
    out = await run_trial(env, _trial(), {"seat_0": busy_writer, "seat_1": boom})
    assert (out.status, out.fault) == ("error", "agent") and env.closed == 1
    assert state == {"cancelled": True, "cleaned": True}
    assert asyncio.all_tasks() == before, "a seat or env task outlived run_trial()"
    n = len(writes)
    await asyncio.sleep(0.1)
    assert len(writes) == n, "a surviving seat kept writing after the trial was sealed"


async def test_env_verdict_cancels_seats_that_ignore_the_end() -> None:
    from loop.core import run_trial

    async def lingers(seat_id: str, port: Any, rng: Any) -> None:
        await _act_once(seat_id, port, rng)
        await asyncio.Event().wait()  # never looks for status == "ended"

    before = asyncio.all_tasks()
    out = await asyncio.wait_for(
        run_trial(CounterEnv(), _trial(), {"seat_0": lingers, "seat_1": lingers}), timeout=10)
    assert out.status == "completed"
    assert asyncio.all_tasks() == before


async def test_infra_error_from_a_seat_is_an_infra_fault() -> None:
    from loop.core import InfraError, run_trial

    async def provider_down(seat_id: str, port: Any, rng: Any) -> None:
        await port.observe(seat_id, 0)
        raise InfraError("503 from provider")

    out = await run_trial(CounterEnv(wait_forever=True), _trial(),
                          {"seat_0": _connect_and_hang, "seat_1": provider_down})
    assert (out.status, out.fault) == ("error", "infra") and "503" in out.reason


async def test_trial_end_is_a_public_projection_without_raw_error_text() -> None:
    from loop.core import Outcome, run_trial

    secret = "sk-SECRET-IN-TRACEBACK"

    async def boom(seat_id: str, port: Any, rng: Any) -> None:
        raise RuntimeError(f"auth failed for {secret}")

    for env, runner in ((CounterEnv(fail_in="wait", secret=secret), _act_once),
                        (CounterEnv(wait_forever=True), boom)):
        events: list[Any] = []
        out = await run_trial(env, _trial(), {"seat_0": _act_once, "seat_1": runner},
                              events.append)
        assert out.status == "error" and secret in out.reason, "result.json keeps the detail"
        end = events[-1]
        assert (end.kind, end.vis) == ("trial.end", "public")
        assert set(end.data) == {"status", "fault", "metrics", "reason"}
        assert end.data == out.public() and end.data["fault"] == out.fault
        for lens_view in (_dump(events[-1:]), json.dumps(out.public())):
            assert secret not in lens_view and "RuntimeError" not in lens_view
    ok = Outcome("completed", None, {"winner": "seat_0"}, "normal")
    assert ok.public() == {"status": "completed", "fault": None,
                           "metrics": {"winner": "seat_0"}, "reason": "normal"}


@pytest.mark.parametrize(
    ("policy", "status", "fault"),
    [("void", "void", "agent"), ("env_managed", "completed", None)],
)
async def test_seat_returning_while_owed_a_decision(policy: str, status: str, fault: Any) -> None:
    from loop.core import run_trial

    env = CounterEnv(idle_sec=0.2, on_no_action=policy, wait_forever=policy == "void")
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    out = await run_trial(env, _trial(), {"seat_0": _act_once, "seat_1": _do_nothing},
                          trial_timeout_sec=30.0)
    assert (out.status, out.fault) == (status, fault)
    assert loop.time() - t0 < 5.0, "a seat that left must void at once, not at the timeout"
    assert env.closed == 1


async def test_void_seat_that_stays_but_never_acts_voids_a_completed_trial() -> None:
    from loop.core import run_trial

    for policy, status in (("void", "void"), ("env_managed", "completed")):
        env = CounterEnv(idle_sec=0.2, on_no_action=policy)
        out = await run_trial(env, _trial(), {"seat_0": _act_once, "seat_1": _connect_and_hang})
        assert out.status == status and (out.fault == "agent") == (status == "void")


# ------------------------------------------------------------------ random policy

_leaf = st.one_of(
    st.tuples(st.integers(-50, 50), st.integers(0, 20)).map(
        lambda t: {"type": "integer", "minimum": t[0], "maximum": t[0] + t[1]}
    ),
    st.tuples(st.floats(-1e3, 1e3), st.floats(0, 1e3)).map(
        lambda t: {"type": "number", "minimum": t[0], "maximum": t[0] + t[1]}
    ),
    st.lists(st.text(max_size=4), min_size=1, max_size=4, unique=True).map(
        lambda xs: {"type": "string", "enum": xs}
    ),
    st.tuples(st.integers(0, 5), st.integers(0, 5)).map(
        lambda t: {"type": "string", "minLength": t[0], "maxLength": t[0] + t[1]}
    ),
    st.just({"type": "boolean"}),
)
_field = st.one_of(
    _leaf,
    st.tuples(_leaf, st.integers(0, 3), st.integers(0, 3)).map(
        lambda t: {"type": "array", "items": t[0], "minItems": t[1], "maxItems": t[1] + t[2]}
    ),
)


def _object_schema(fields: dict) -> dict:
    return {
        "type": "object",
        "properties": fields,
        "required": sorted(fields),
        "additionalProperties": False,
    }


_schemas = st.dictionaries(st.from_regex(r"[a-z]{1,6}", fullmatch=True), _field, max_size=5).map(
    _object_schema
)
_nested = st.tuples(_schemas, _schemas).map(
    lambda t: _object_schema({**t[0]["properties"], "inner": t[1]})
)


@settings(max_examples=200, deadline=None)
@given(schema=st.one_of(_schemas, _nested), seed=st.integers(0, 2**32))
def test_random_payload_generates_schema_valid_payloads(schema: dict, seed: int) -> None:
    import jsonschema

    from loop.core import ActionSpec, random_payload, schema_error

    spec = ActionSpec("act", "generated", schema)  # also proves the subset loads
    payload = random_payload(spec.json_schema, random.Random(seed))
    jsonschema.validate(payload, schema)
    assert schema_error(payload, schema) is None
    json.dumps(payload, allow_nan=False)
    assert random_payload(schema, random.Random(seed)) == payload, "must be rng-deterministic"


# ------------------------------------------------------- S1 sign-off P0 regressions



class TurnEnv:
    """Sequential game: seats move strictly in order, one move each; the catalog is frozen."""

    def __init__(self) -> None:
        self.moves: list[str] = []
        self.done = asyncio.Event()

    def seats(self, params: dict) -> tuple:
        from loop.core import SeatSpec

        return (SeatSpec("seat_0", "player"), SeatSpec("seat_1", "player"))

    async def start(self, ctx: Any) -> None:
        return None

    def action_specs(self, seat_id: str) -> tuple:
        from loop.core import ActionSpec

        return (ActionSpec("add", "Add n.", ADD_SCHEMA),)

    def awaiting(self, seat_id: str) -> bool:
        return len(self.moves) < 2 and seat_id == f"seat_{len(self.moves)}"

    async def act(self, seat_id: str, action_id: str, name: str, payload: dict) -> Any:
        from loop.core import ActionAck

        self.moves.append(seat_id)
        if len(self.moves) == 2:
            self.done.set()
        return ActionAck("accepted")

    async def wait(self, ctx: Any) -> Any:
        from loop.core import Outcome

        await self.done.wait()
        return Outcome("completed", metrics={"moves": len(self.moves)})

    async def close(self, ctx: Any) -> None:
        return None


async def test_sequential_game_has_a_frozen_catalog_but_no_token_until_its_turn() -> None:
    from loop.core import MediatedPort, run_trial

    env = TurnEnv()
    port = MediatedPort(env, _trial())
    catalog = port.action_specs("seat_1")
    assert [s.name for s in catalog] == ["add"], "tools/list must never be empty before a turn"
    port.begin(5.0)  # t=0: the barrier is up and seat_0 is on the move
    first, second = await port.observe("seat_0", 0), await port.observe("seat_1", 0)
    assert (first.status, second.status) == ("ready", "waiting")
    assert first.action_token and second.action_token is None
    assert port.action_specs("seat_1") == catalog, "the catalog is frozen while waiting"
    early = await port.act("seat_1", "seat_1:1", "add", {"n": 1})
    assert (early.status, early.code) == ("rejected", "stale_token") and env.moves == []
    assert (await port.act("seat_0", first.action_token, "add", {"n": 1})).status == "accepted"
    after = await port.observe("seat_1", 0)
    assert after.status == "ready" and after.action_token
    assert (await port.observe("seat_0", 0)).action_token is None
    assert port.action_specs("seat_0") == catalog, "acting never shrinks the catalog"
    assert (await port.act("seat_1", after.action_token, "add", {"n": 2})).status == "accepted"
    assert env.moves == ["seat_0", "seat_1"]

    from loop.core import random_seat

    played = TurnEnv()
    out = await asyncio.wait_for(
        run_trial(played, _trial(), {"seat_0": random_seat, "seat_1": random_seat}), timeout=10)
    assert out.status == "completed" and played.moves == ["seat_0", "seat_1"]


async def test_seat_with_a_catalog_that_is_never_awaited_is_not_absent() -> None:
    from loop.core import run_trial

    env = CounterEnv(idle_sec=0.2)
    env.paused.add("seat_1")  # seat_1 keeps its tools yet never owes a decision
    assert env.action_specs("seat_1")
    out = await run_trial(env, _trial(), {"seat_0": _act_once, "seat_1": _do_nothing})
    assert (out.status, out.fault) == ("completed", None)


# ------------------------------------------------------------ P0-2: Pydantic schemas


class Item(BaseModel):
    sku: str
    qty: int = Field(gt=0)
    price: float = Field(gt=0, lt=1000)


class Order(BaseModel):
    side: Literal["buy"]
    note: str | None = None  # Optional[str]
    items: list[Item]
    tags: dict[str, str]
    floor: int = Field(le=-5)


_GOOD_ORDER = {"side": "buy", "note": None, "tags": {"k": "v"}, "floor": -5,
               "items": [{"sku": "a", "qty": 1, "price": 0.5}]}


def test_pydantic_v2_model_schema_loads_validates_and_samples() -> None:
    import jsonschema

    from loop.core import ActionSpec, random_payload, schema_error

    schema = Order.model_json_schema()
    assert "$defs" in schema and "anyOf" in json.dumps(schema) and "$ref" in json.dumps(schema)
    spec = ActionSpec("order", "Place an order.", schema)
    assert schema_error(_GOOD_ORDER, spec.json_schema) is None
    assert schema_error({**_GOOD_ORDER, "note": "hi"}, schema) is None
    item = _GOOD_ORDER["items"][0]
    bad = [
        {**_GOOD_ORDER, "side": "sell"},
        {**_GOOD_ORDER, "note": 5},
        {**_GOOD_ORDER, "floor": -4},
        {**_GOOD_ORDER, "tags": {"k": 1}},
        {**_GOOD_ORDER, "items": [{**item, "qty": 0}]},
        {**_GOOD_ORDER, "items": [{**item, "price": 1000}]},
        {**_GOOD_ORDER, "items": [{"qty": 1, "price": 1.0}]},
        {**_GOOD_ORDER, "items": "none"},
        {k: v for k, v in _GOOD_ORDER.items() if k != "tags"},
    ]
    for payload in bad:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(payload, schema)
        assert schema_error(payload, schema), f"accepted {payload}"
    sizes = set()
    for seed in range(60):
        payload = random_payload(schema, random.Random(seed))
        jsonschema.validate(payload, schema)
        assert schema_error(payload, schema) is None
        Order.model_validate(payload)
        json.dumps(payload, allow_nan=False)
        sizes.add(len(payload["items"]))
    assert len(sizes) > 1 and max(sizes) > 0, "nested $ref items must actually be sampled"


_VERDICTS: list[tuple[Any, dict, bool]] = [
    ("x", {"type": ["string", "null"]}, True),
    (None, {"type": ["string", "null"]}, True),
    (3, {"type": ["string", "null"]}, False),
    (1, {"const": 1}, True),
    (True, {"const": 1}, False),
    (1, {"const": True}, False),
    ("buy", {"const": "buy", "type": "string"}, True),
    (True, {"enum": [1, 2]}, False),
    (1, {"enum": [True, "a"]}, False),
    (False, {"enum": [0]}, False),
    (2, {"enum": [1, 2]}, True),
    (0, {"type": "integer", "exclusiveMinimum": 0}, False),
    (1, {"type": "integer", "exclusiveMinimum": 0}, True),
    (10, {"type": "number", "exclusiveMaximum": 10}, False),
    (9.99, {"type": "number", "exclusiveMaximum": 10}, True),
    (-6, {"type": "integer", "maximum": -5}, True),
    (-4, {"type": "integer", "maximum": -5}, False),
    ({"a": "s"}, {"type": "object", "additionalProperties": {"type": "string"}}, True),
    ({"a": 1}, {"type": "object", "additionalProperties": {"type": "string"}}, False),
    ({"a": 1}, {"type": "object", "properties": {"a": {"type": "integer"}},
                "additionalProperties": {"type": "string"}}, True),
    ([1, "a", None, {"k": []}], {"type": "array"}, True),
    ([1, 2, 3], {"type": "array", "maxItems": 2}, False),
    (3, {"$ref": "#/definitions/N", "definitions": {"N": {"type": "integer", "maximum": 3}}}, True),
    (5, {"$ref": "#/definitions/N", "definitions": {"N": {"type": "integer", "maximum": 3}}},
     False),
    ([5], {"type": "array", "items": {"$ref": "#/$defs/N"},
           "$defs": {"N": {"$ref": "#/$defs/M"}, "M": {"type": "string"}}}, False),
    ("a", {"oneOf": [{"type": "integer"}, {"type": "string"}]}, True),
    (1.5, {"oneOf": [{"type": "integer"}, {"type": "string"}]}, False),
    (None, {"anyOf": [{"type": "integer", "minimum": 3}, {"type": "null"}]}, True),
    (2, {"anyOf": [{"type": "integer", "minimum": 3}, {"type": "null"}]}, False),
    ("abc", {"type": "string", "format": "email", "$comment": "x", "default": "d",
             "examples": ["e"], "title": "T"}, True),
    (7, {}, True),
    (-1, {"minimum": 0}, False),
]


def test_schema_error_understands_the_pydantic_v2_keyword_set() -> None:
    import jsonschema

    from loop.core import ActionSpec, schema_error

    for value, schema, ok in _VERDICTS:
        ActionSpec("act", "x", {"type": "object", "properties": {"v": schema}})
        try:
            jsonschema.validate(value, schema)
            reference = True
        except jsonschema.ValidationError:
            reference = False
        assert reference is ok, f"test table disagrees with jsonschema: {value!r} {schema}"
        assert (schema_error(value, schema) is None) is ok, f"{value!r} vs {schema}"
    for ignored in ({"pattern": "^z"}, {"$schema": "x"}, {"multipleOf": 7}):
        assert schema_error("abc", {"type": "string", **ignored}) is None, "unknown: ignored"


_SAMPLED: list[dict] = [
    {"type": "integer", "maximum": -5},
    {"type": "integer", "minimum": -9, "maximum": -7},
    {"type": "integer", "exclusiveMinimum": 0, "exclusiveMaximum": 2},
    {"type": "integer", "exclusiveMinimum": -3},
    {"type": "integer", "exclusiveMaximum": -3},
    {"type": "integer", "minimum": 0.5, "maximum": 3.5},
    {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1e-9},
    {"type": "number", "minimum": -2.5, "maximum": -1.5},
    {"type": "number", "maximum": -0.5},
    {"type": "number", "exclusiveMinimum": 2},
    {"type": ["string", "null"]},
    {"anyOf": [{"type": "integer", "exclusiveMinimum": 0}, {"type": "null"}]},
    {"oneOf": [{"type": "boolean"}, {"type": "string", "minLength": 2}]},
    {"const": "buy", "type": "string"},
    {"enum": [1, "a", None]},
    {"type": "array"},
    {"type": "array", "minItems": 2},
    {"type": "array", "items": {"$ref": "#/definitions/N"}, "minItems": 1,
     "definitions": {"N": {"type": "integer", "exclusiveMaximum": 0}}},
    {"type": "object", "additionalProperties": {"type": "string"}},
    {"type": "string", "format": "date", "pattern": ".*", "default": "x", "examples": ["y"]},
    {"type": "null"},
    {},
]


def test_random_payload_samples_every_supported_shape_validly() -> None:
    import jsonschema

    from loop.core import random_payload, schema_error

    for schema in _SAMPLED:
        seen = set()
        for seed in range(40):
            payload = random_payload(schema, random.Random(seed))
            jsonschema.validate(payload, schema)
            assert schema_error(payload, schema) is None, f"{payload!r} vs {schema}"
            assert random_payload(schema, random.Random(seed)) == payload
            seen.add(json.dumps(payload, allow_nan=False))
        if "anyOf" in schema or "oneOf" in schema or isinstance(schema.get("type"), list):
            assert len({s == "null" or s[0] for s in seen}) > 1, f"one branch only: {schema}"
    assert random_payload({"type": "array"}, random.Random(0)) == []
    assert random_payload({"type": "integer", "exclusiveMinimum": 0, "exclusiveMaximum": 2},
                          random.Random(0)) == 1


def test_actionspec_requires_only_a_json_serializable_schema_object() -> None:
    from loop.core import ActionSpec

    rejected = [
        None, [], "object",
        {"type": "integer", "maximum": float("nan")},
        {"type": "string", "default": {1, 2}},
        {"type": "object", "additionalProperties": "yes"},
        {"type": "object", "additionalProperties": None},
    ]
    for schema in rejected:
        with pytest.raises((TypeError, ValueError), match="(?i)schema|JSON"):
            ActionSpec("act", "x", schema)
    accepted = [
        {"type": "object", "properties": {"x": {"anyOf": [{"type": "integer"}]}}},
        {"type": ["integer", "null"]},
        {"type": "string", "pattern": "^a+$", "format": "email"},
        {"type": "array"},
        {"type": "object", "additionalProperties": {"type": "string"}},
        {"$schema": "https://json-schema.org/draft/2020-12/schema", "properties": {}},
        Order.model_json_schema(),
    ]
    for schema in accepted:
        assert ActionSpec("act", "x", schema).json_schema == schema


# --------------------------------------------------------- P0-3: emit() snapshots


async def test_contract_mutating_data_after_emit_cannot_rewrite_the_log_or_views() -> None:
    env, ctx, port = await _ported()
    data = {"book": {"bids": [1]}}
    event = ctx.emit("book", data)
    data["book"]["bids"].append(999)
    data["leak"] = "late secret"
    want = {"book": {"bids": [1]}}
    assert event.data == want and port.events[-1].data == want
    for seat_id in ("seat_0", "seat_1"):
        assert (await port.observe(seat_id, 0)).events[-1].data == want
    n, seen = len(port.events), (await port.observe("seat_0", 0)).cursor
    for bad in ({"x": float("nan")}, {"x": float("inf")}, {"x": {1, 2}}, {"x": object()}):
        with pytest.raises((TypeError, ValueError)):
            ctx.emit("bad", bad)  # no sink here: the kernel itself must refuse non-JSON data
    assert len(port.events) == n and (await port.observe("seat_0", 0)).cursor == seen


async def test_seat_mutating_observed_event_data_cannot_reach_the_log_or_other_seats() -> None:
    from loop.core import seat_port

    env, ctx, port = await _ported()
    ctx.emit("book", {"book": {"bids": [1]}, "note": "ok"})
    want = {"book": {"bids": [1]}, "note": "ok"}
    mine = (await seat_port(port, "seat_0").observe("seat_0", 0)).events[-1]
    mine.data["note"] = "tampered"
    mine.data["book"]["bids"].append(999)
    mine.data["injected"] = True
    assert port.events[-1].data == want, "a seat rewrote the kernel log"
    theirs = (await seat_port(port, "seat_1").observe("seat_1", 0)).events[-1]
    assert theirs.data == want, "a seat's mutation leaked into another seat's live view"
    theirs.data["book"]["bids"].clear()
    assert port.events[-1].data == want


# ------------------------------------------------- P0-4: contract faults are "env"


async def _act_swallowing_errors(seat_id: str, port: Any, rng: Any) -> None:
    """Stands in for an MCP bridge: the crash surfaces outside any seat task's control."""
    try:
        obs = await _until_ready(port, seat_id)
        await port.act(seat_id, obs.action_token, "add", {"n": 1})
    except Exception:
        pass
    await asyncio.Event().wait()


@pytest.mark.parametrize("fail_in", ["act", "action_specs", "awaiting"])
@pytest.mark.parametrize("runner", [_act_once, _act_swallowing_errors])
async def test_contract_crash_mid_trial_is_an_env_fault(fail_in: str, runner: Any) -> None:
    from loop.core import run_trial

    secret = "sk-ENV-SECRET"
    env = CounterEnv(fail_in=fail_in, wait_forever=True, secret=secret)
    events: list[Any] = []
    out = await asyncio.wait_for(
        run_trial(env, _trial(), {"seat_0": runner, "seat_1": runner}, events.append,
                  trial_timeout_sec=30.0), timeout=10)
    assert (out.status, out.fault) == ("error", "env"), out
    assert f"env {fail_in} boom" in out.reason and "RuntimeError" in out.reason
    assert env.closed == 1 and events[-1].kind == "trial.end"
    assert events[-1].data == {"status": "error", "fault": "env", "metrics": {},
                               "reason": "env error"}
    assert secret not in _dump(events)


async def test_env_fault_kernel_reason_names_the_crash_site_but_public_stays_generic() -> None:
    import re

    from loop.core import run_trial

    events: list[Any] = []
    out = await asyncio.wait_for(run_trial(
        CounterEnv(fail_in="start", secret="sk-SITE"), _trial(),
        {"seat_0": _do_nothing, "seat_1": _do_nothing}, events.append), timeout=10)
    assert (out.status, out.fault) == ("error", "env")
    site = re.search(r" \((test_core\.py):(\d+)\)$", out.reason)
    assert site, out.reason  # innermost frame: the contract line that raised, by file name only
    raised = Path(__file__).read_text().splitlines()[int(site[2]) - 1]
    assert "raise RuntimeError" in raised and "env start boom" in raised
    assert out.public()["reason"] == "env error" and events[-1].data["reason"] == "env error"
    assert "test_core.py" not in _dump(events) and "sk-SITE" not in _dump(events)


async def test_action_rejected_carries_the_contract_reason_to_that_seat_only() -> None:
    from loop.core import ActionAck, redact

    env, ctx, port = await _ported()

    async def act(seat_id: str, action_id: str, name: str, payload: dict) -> Any:
        return ActionAck("rejected", "illegal_action", "REASON_CANARY: not your turn")

    env.act = act
    tok = (await port.observe("seat_0", 0)).action_token
    await port.act("seat_0", tok, "add", {"n": 1})
    (rejected,) = [e for e in port.events if e.kind == "action.rejected"]
    assert rejected.data == {"action_id": tok, "code": "illegal_action",
                             "reason": "REASON_CANARY: not your turn"}
    assert (rejected.vis, rejected.seat) == (("seat_0",), "seat_0")
    assert "REASON_CANARY" in _dump(redact(port.events, "seat:seat_0"))
    for lens in ("public", "seat:seat_1"):
        assert "REASON_CANARY" not in _dump(redact(port.events, lens))


async def test_infra_error_inside_the_contract_stays_an_infra_fault() -> None:
    from loop.core import InfraError, run_trial

    env = CounterEnv(wait_forever=True)

    async def act(seat_id: str, action_id: str, name: str, payload: dict) -> Any:
        raise InfraError("ledger backend down")

    env.act = act
    out = await asyncio.wait_for(
        run_trial(env, _trial(), {"seat_0": _act_once, "seat_1": _connect_and_hang}), timeout=10)
    assert (out.status, out.fault) == ("error", "infra") and "ledger" in out.reason


@pytest.mark.parametrize("with_sink", [False, True])
async def test_non_json_outcome_metrics_are_an_env_fault_not_infra(with_sink: bool) -> None:
    from loop.core import run_trial

    def strict_sink(event: Any) -> None:
        json.dumps(event.to_dict(), allow_nan=False)
        events.append(event)

    events: list[Any] = []
    out = await run_trial(CounterEnv(fail_in="metrics"), _trial(),
                          {"seat_0": _act_once, "seat_1": _act_once},
                          strict_sink if with_sink else None)
    assert (out.status, out.fault) == ("error", "env"), out
    assert out.metrics == {} and "contract" in out.reason
    json.dumps(out.public(), allow_nan=False)
    if with_sink:
        assert [e.kind for e in events].count("trial.end") == 1
        assert events[-1].data["fault"] == "env"


# ------------------------------------------------------------------- v0.2.5 hardening


async def test_trial_clock_expires_even_when_events_fire_continuously() -> None:
    from loop.core import run_trial

    class Chatty(CounterEnv):
        async def wait(self, ctx: Any) -> Any:
            while True:  # an event every tick: the kernel is never idle
                ctx.emit("tick", {})
                await asyncio.sleep(0)

    out = await asyncio.wait_for(
        run_trial(Chatty(), _trial(), {"seat_0": _connect_and_hang, "seat_1": _connect_and_hang},
                  trial_timeout_sec=0.2), timeout=5)
    assert (out.status, out.fault) == ("void", "timeout")


async def test_cancelled_seat_runner_is_an_agent_error_not_a_referee_crash() -> None:
    from loop.core import run_trial

    async def cancelled(seat_id: str, port: Any, rng: Any) -> None:
        raise asyncio.CancelledError

    out = await asyncio.wait_for(
        run_trial(CounterEnv(wait_forever=True), _trial(),
                  {"seat_0": cancelled, "seat_1": _connect_and_hang}), timeout=10)
    assert (out.status, out.fault) == ("error", "agent")
    assert "seat_0 runner cancelled" in out.reason


_TUPLE_SCHEMA = {"type": "array", "prefixItems": [{"type": "integer", "minimum": 5, "maximum": 6},
                                                  {"type": "string", "enum": ["a", "b"]}],
                 "minItems": 2, "maxItems": 2}


def test_prefix_items_are_checked_per_position() -> None:
    from loop.core import schema_error

    assert schema_error([5, "a"], _TUPLE_SCHEMA) is None
    assert schema_error(["a", 5], _TUPLE_SCHEMA) is not None
    assert schema_error([5, "z"], _TUPLE_SCHEMA) is not None
    assert schema_error([5], _TUPLE_SCHEMA) is not None  # minItems still binds


def test_prefix_items_extra_elements_follow_items() -> None:
    from loop.core import schema_error

    schema = {"type": "array", "prefixItems": [{"type": "integer"}], "items": {"type": "string"}}
    assert schema_error([1, "x", "y"], schema) is None
    assert schema_error([1, 2], schema) is not None


class _Pair(BaseModel):
    pair: tuple[int, str]
    triple: tuple[float, float, float]


@given(seed=st.integers(0, 10_000))
@settings(max_examples=40, deadline=None)
def test_pydantic_tuple_fields_sample_and_validate(seed: int) -> None:
    from loop.core import random_payload, schema_error

    schema = _Pair.model_json_schema()
    payload = random_payload(schema, random.Random(seed))
    assert schema_error(payload, schema) is None
    _Pair.model_validate(payload)


async def test_random_seat_backs_off_after_a_rejection() -> None:
    from loop.core import ActionAck, ObsBatch, random_seat

    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def spy(delay: float) -> None:
        sleeps.append(delay)
        await real_sleep(0)

    class Port:
        calls = 0

        async def observe(self, seat: str, cursor: int, timeout: float = 0.0) -> Any:
            self.calls += 1
            if self.calls > 22:
                return ObsBatch("ended", cursor, None, [])
            return ObsBatch("running", cursor, f"{seat}:1", [])

        def action_specs(self, seat: str) -> tuple:
            from loop.core import ActionSpec

            return (ActionSpec("add", "", ADD_SCHEMA),)

        async def act(self, seat: str, token: str, name: str, payload: dict) -> Any:
            return ActionAck("rejected", "env_rule")

    import loop.core as core

    orig = core.asyncio.sleep
    core.asyncio.sleep = spy  # type: ignore[assignment]
    try:
        await random_seat("seat_0", Port(), random.Random(1))  # type: ignore[arg-type]
    finally:
        core.asyncio.sleep = orig  # type: ignore[assignment]
    assert sleeps == [0] * 20 + [0.005] * 2  # yields on 20 misses, backs off from the 21st
