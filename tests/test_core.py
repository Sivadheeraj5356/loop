"""S1 red tests for `loop.core` — the exact contract the S1 author implements against.

API: `Event(seq, kind, data, vis="public"|"kernel"|tuple[seat_id,...], seat=None, ts="",
v="loop-events/1")` frozen, `.to_dict()`/`Event.from_dict(d)` (JSON list<->tuple vis);
`ActionSpec(name, description, json_schema)`; `ObsBatch(seat_id, events, cursor,
action_token=None, deadline_s=None, done=False)`; `ActionAck(status, code=None, ...)`;
`SeatSpec(seat_id, role, policy="policy:random", on_no_action="void"|"env_managed")`;
`Trial(trial_id, seed, seats, branch="", params={}, trial_timeout_sec=60.0)`;
`Outcome(status, fault=None, reason="", metrics={})`; `EnvContext(trial, trial_dir=None)`
with `.events`, `.emit(kind, data, *, vis="public", seat=None) -> Event`, `.rng(stream, key)`.
`@runtime_checkable` Protocols `ActionPort` (action_specs/observe/act) and `Environment`
(seats/start/wait/close + inner action_specs/act); `MediatedPort(env, ctx)`;
`redact(events, lens) -> list[Event]`; `make_rng(seed, branch, stream, key)`;
`random_policy(spec, rng) -> dict`; `async run_trial(env, trial, runners, sink=None) -> Outcome`.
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
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

RED = pytest.mark.xfail(strict=True, reason="S1 red test")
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


def _trial(*, n_seats: int = 2, on_no_action: str = "void", timeout: float = 5.0) -> Any:
    from loop.core import SeatSpec, Trial

    seats = tuple(
        SeatSpec(f"seat_{i}", "player", on_no_action=on_no_action) for i in range(n_seats)
    )
    return Trial("trial-test", 42, seats, trial_timeout_sec=timeout)


class CounterEnv:
    """Toy environment: each accepted `add` bumps `total`; `n == 4` is an env-side reject."""

    def __init__(
        self,
        *,
        n_seats: int = 2,
        start_delay: float = 0.0,
        wait_forever: bool = False,
        fail_in: str | None = None,
        idle_sec: float = 0.3,
    ) -> None:
        self.n_seats, self.start_delay, self.wait_forever = n_seats, start_delay, wait_forever
        self.fail_in, self.idle_sec = fail_in, idle_sec
        self.total, self.applied, self.closed = 0, 0, 0
        self.acted: set[str] = set()
        self.ctx: Any = None

    def seats(self) -> list[Any]:
        from loop.core import SeatSpec

        return [SeatSpec(f"seat_{i}", "player") for i in range(self.n_seats)]

    async def start(self, ctx: Any) -> None:
        self.ctx = ctx
        await asyncio.sleep(self.start_delay)
        if self.fail_in == "start":
            raise RuntimeError("env start boom")
        ctx.emit("setup.done", {"ready": True})

    def action_specs(self, seat_id: str) -> list[Any]:
        from loop.core import ActionSpec

        return [ActionSpec("add", "Add n to the shared counter.", ADD_SCHEMA)]

    async def act(self, seat_id: str, action_id: str, name: str, payload: dict) -> Any:
        from loop.core import ActionAck

        await asyncio.sleep(0)  # yield so concurrent callers interleave
        if payload.get("n") == 4:
            return ActionAck("rejected", "env_rule")
        self.applied += 1
        self.total += payload["n"]
        self.acted.add(seat_id)
        return ActionAck("accepted", None)

    async def wait(self, ctx: Any) -> Any:
        from loop.core import Outcome

        if self.fail_in == "wait":
            raise RuntimeError("env wait boom")
        if self.wait_forever:
            await asyncio.Event().wait()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.idle_sec
        while len(self.acted) < self.n_seats and loop.time() < deadline:
            await asyncio.sleep(0.01)
        return Outcome("completed", metrics={"total": self.total})

    async def close(self, ctx: Any) -> None:
        self.closed += 1


async def _act_once(seat_id: str, port: Any, ctx: Any) -> None:
    obs = await port.observe(seat_id, 0)
    assert obs.action_token
    ack = await port.act(seat_id, obs.action_token, "add", {"n": 1})
    assert ack.status == "accepted"


async def _do_nothing(seat_id: str, port: Any, ctx: Any) -> None:
    return None


async def _ported() -> tuple[Any, Any, Any]:
    from loop.core import EnvContext, MediatedPort

    env = CounterEnv()
    ctx = EnvContext(_trial())
    await env.start(ctx)
    return env, ctx, MediatedPort(env, ctx)


# ------------------------------------------------------------------- dataclasses


@RED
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


@RED
@pytest.mark.parametrize("bad_vis", ["seat_0", "PUBLIC", "", ("seat_0", 3)])
def test_event_rejects_ambiguous_vis_labels(bad_vis: Any) -> None:
    from loop.core import Event

    with pytest.raises(ValueError):
        Event(seq=0, kind="x", data={}, vis=bad_vis)


@RED
def test_value_dataclasses_construct_with_pinned_fields() -> None:
    from loop.core import ActionAck, ActionSpec, ObsBatch, Outcome, SeatSpec, Trial

    spec = ActionSpec("bid", "Place a sealed bid.", ADD_SCHEMA)
    assert (spec.name, spec.json_schema) == ("bid", ADD_SCHEMA)
    obs = ObsBatch("seat_0", (), 0)
    assert (obs.action_token, obs.deadline_s, obs.done) == (None, None, False)
    ack = ActionAck("rejected", "idempotency_conflict")
    assert (ack.status, ack.code) == ("rejected", "idempotency_conflict")
    seat = SeatSpec("seat_0", "bidder")
    assert seat.on_no_action == "void" and seat.policy == "policy:random"
    trial = Trial("t1", 7, (seat,))
    assert trial.branch == "" and trial.params == {} and trial.trial_timeout_sec > 0
    out = Outcome("completed")
    assert out.fault is None and out.metrics == {}


@RED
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


@RED
def test_seatspec_rejects_unknown_on_no_action() -> None:
    from loop.core import SeatSpec

    for ok in ("void", "env_managed"):
        assert SeatSpec("s", "player", on_no_action=ok).on_no_action == ok
    with pytest.raises(ValueError):
        SeatSpec("s", "player", on_no_action="skip")


@RED
def test_protocols_are_runtime_checkable_structural_contracts() -> None:
    from loop.core import ActionPort, EnvContext, Environment, MediatedPort

    env = CounterEnv()
    assert isinstance(env, Environment)
    assert isinstance(MediatedPort(env, EnvContext(_trial())), ActionPort)

    class NotAnEnv:
        def seats(self) -> list:
            return []

    assert not isinstance(NotAnEnv(), Environment)
    assert not isinstance(NotAnEnv(), ActionPort)


@RED
def test_envcontext_emit_assigns_contiguous_global_seq() -> None:
    from loop.core import EnvContext

    ctx = EnvContext(_trial())
    a = ctx.emit("a", {"x": 1})
    b = ctx.emit("b", {"x": 2}, vis="kernel")
    c = ctx.emit("c", {"x": 3}, vis=("seat_1",), seat="seat_1")
    assert [e.seq for e in (a, b, c)] == [0, 1, 2]
    assert list(ctx.events) == [a, b, c]
    assert c.vis == ("seat_1",) and c.seat == "seat_1"


# ------------------------------------------------------------------------ redact

_vis = st.one_of(
    st.just("public"),
    st.just("kernel"),
    st.lists(st.sampled_from(SEAT_POOL), max_size=3, unique=True).map(tuple),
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


@RED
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


@RED
@pytest.mark.parametrize(
    "lens", ["kernel", "", "seat:", "seat", "Public", "seat_0", "public ", "seat:seat_0:x", None]
)
def test_redact_rejects_invalid_lens(lens: Any) -> None:
    from loop.core import redact

    with pytest.raises(ValueError):
        redact(_fixture_events(), lens)


@RED
def test_redact_seat_prefix_is_not_substring_match() -> None:
    from loop.core import Event, redact

    events = [Event(seq=0, kind="p", data={"who": "seat_10"}, vis=("seat_10",))]
    assert redact(events, "seat:seat_1") == []
    assert len(redact(events, "seat:seat_10")) == 1


@RED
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


@RED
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


@RED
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


@RED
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


@RED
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


@RED
def test_ctx_rng_uses_trial_seed_and_branch() -> None:
    from loop.core import EnvContext, SeatSpec, Trial, make_rng

    trial = Trial("t", 1234, (SeatSpec("seat_0", "player"),), branch="fork-a")
    got = EnvContext(trial).rng("deal", 3)
    ref = make_rng(1234, "fork-a", "deal", 3)
    assert [got.random() for _ in range(3)] == [ref.random() for _ in range(3)]


# ------------------------------------------------------------ ActionPort.act()


@RED
async def test_act_identical_replay_returns_stored_ack_without_reapplying() -> None:
    env, ctx, port = await _ported()
    obs = await port.observe("seat_0", 0)
    ack1 = await port.act("seat_0", obs.action_token, "add", {"n": 2})
    ack2 = await port.act("seat_0", obs.action_token, "add", {"n": 2})
    assert ack1.status == "accepted" and ack2 == ack1
    assert (env.applied, env.total) == (1, 2)


@RED
@pytest.mark.parametrize(("name", "payload"), [("add", {"n": 3}), ("sub", {"n": 2})])
async def test_act_same_id_different_call_is_idempotency_conflict(name: str, payload: dict) -> None:
    # Once a token is spent, the stored-ack check takes precedence over schema/name validation.
    env, ctx, port = await _ported()
    obs = await port.observe("seat_0", 0)
    assert (await port.act("seat_0", obs.action_token, "add", {"n": 2})).status == "accepted"
    ack = await port.act("seat_0", obs.action_token, name, payload)
    assert (ack.status, ack.code) == ("rejected", "idempotency_conflict")
    assert (env.applied, env.total) == (1, 2)


@RED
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


@RED
async def test_concurrent_duplicate_acts_apply_exactly_once() -> None:
    env, ctx, port = await _ported()
    obs = await port.observe("seat_0", 0)
    acks = await asyncio.gather(
        *(port.act("seat_0", obs.action_token, "add", {"n": 1}) for _ in range(8))
    )
    assert env.applied == 1
    assert all(a == acks[0] and a.status == "accepted" for a in acks)


@RED
async def test_act_rejects_foreign_or_stale_tokens() -> None:
    env, ctx, port = await _ported()
    tok0 = (await port.observe("seat_0", 0)).action_token
    foreign = await port.act("seat_1", tok0, "add", {"n": 1})
    assert foreign.status == "rejected" and env.applied == 0
    assert (await port.act("seat_0", tok0, "add", {"n": 1})).status == "accepted"
    tok1 = (await port.observe("seat_0", 0)).action_token
    assert tok1 and tok1 != tok0
    forged = await port.act("seat_0", "not-a-token", "add", {"n": 1})
    assert forged.status == "rejected" and env.applied == 1


@RED
async def test_accepted_action_event_is_seat_private() -> None:
    env, ctx, port = await _ported()
    tok = (await port.observe("seat_0", 0)).action_token
    await port.act("seat_0", tok, "add", {"n": 2})
    mine = [e for e in (await port.observe("seat_0", 0)).events if e.kind == "action"]
    theirs = [e for e in (await port.observe("seat_1", 0)).events if e.kind == "action"]
    assert theirs == []
    assert len(mine) == 1 and mine[0].vis == ("seat_0",)
    assert mine[0].data == {"action_id": tok, "name": "add", "payload": {"n": 2}}


@RED
async def test_observe_is_seat_redacted_contiguous_cursor_stream() -> None:
    env, ctx, port = await _ported()
    ctx.emit("deal", {"canary": "CANARY_S0"}, vis=("seat_0",), seat="seat_0")
    ctx.emit("meta", {"seed": 42}, vis="kernel")
    ctx.emit("board", {"n": 1})
    obs = await port.observe("seat_1", 0)
    assert obs.seat_id == "seat_1"
    assert [e.seq for e in obs.events] == list(range(len(obs.events)))
    assert obs.cursor == len(obs.events)
    assert "CANARY_S0" not in _dump(list(obs.events)) and not _contains_key(
        [e.to_dict() for e in obs.events], "seed"
    )
    again = await port.observe("seat_1", obs.cursor)
    assert list(again.events) == [] and again.cursor == obs.cursor
    ctx.emit("board", {"n": 2})
    nxt = await port.observe("seat_1", obs.cursor)
    assert [e.seq for e in nxt.events] == [obs.cursor] and nxt.events[0].data == {"n": 2}
    full = (await port.observe("seat_0", 0)).events
    assert "CANARY_S0" in _dump(list(full))


# ------------------------------------------------------------------- run_trial


@RED
async def test_run_trial_envelope_events_and_seed_only_in_kernel() -> None:
    from loop.core import run_trial

    env, events = CounterEnv(), []
    out = await run_trial(env, _trial(), {"seat_0": _act_once, "seat_1": _act_once}, events.append)
    assert out.status == "completed" and out.metrics["total"] == 2
    assert [e.seq for e in events] == list(range(len(events)))
    assert (events[0].kind, events[0].vis) == ("trial.start", "public")
    assert (events[1].kind, events[1].vis) == ("trial.meta", "kernel")
    assert events[1].data["seed"] == 42
    assert (events[-1].kind, events[-1].vis) == ("trial.end", "public")
    assert events[-1].data["status"] == "completed"
    public = [e.to_dict() for e in events if e.vis != "kernel"]
    assert not _contains_key(public, "seed")
    assert env.closed == 1


@RED
async def test_runners_start_only_after_env_start_ready_barrier() -> None:
    from loop.core import run_trial

    seen: list[str] = []

    async def runner(seat_id: str, port: Any, ctx: Any) -> None:
        obs = await port.observe(seat_id, 0)
        seen.extend(e.kind for e in obs.events)
        await port.act(seat_id, obs.action_token, "add", {"n": 1})

    env = CounterEnv(start_delay=0.4)
    out = await run_trial(env, _trial(timeout=0.25), {"seat_0": runner, "seat_1": runner})
    assert "setup.done" in seen, "runner observed before env.start() finished"
    assert out.status == "completed", "env.start() time must not count toward trial_timeout_sec"


@RED
async def test_trial_timeout_yields_timeout_fault_and_closes() -> None:
    from loop.core import run_trial

    async def hang(seat_id: str, port: Any, ctx: Any) -> None:
        await asyncio.Event().wait()

    env = CounterEnv(wait_forever=True)
    out = await asyncio.wait_for(
        run_trial(env, _trial(timeout=0.2), {"seat_0": hang, "seat_1": hang}), timeout=10
    )
    assert out.fault == "timeout" and out.status in {"error", "void"}
    assert env.closed == 1


@RED
@pytest.mark.parametrize("fail_in", ["start", "wait"])
async def test_close_always_runs_when_env_raises(fail_in: str) -> None:
    from loop.core import run_trial

    env = CounterEnv(fail_in=fail_in)
    out = await run_trial(env, _trial(), {"seat_0": _act_once, "seat_1": _act_once})
    assert (out.status, out.fault) == ("error", "env")
    assert env.closed == 1


@RED
async def test_close_always_runs_when_seat_runner_raises() -> None:
    from loop.core import run_trial

    async def boom(seat_id: str, port: Any, ctx: Any) -> None:
        raise RuntimeError("agent crashed")

    env = CounterEnv()
    out = await run_trial(env, _trial(), {"seat_0": _act_once, "seat_1": boom})
    assert out.fault == "agent" and out.status != "completed"
    assert env.closed == 1


@RED
@pytest.mark.parametrize(
    ("policy", "status", "fault"),
    [("void", "void", "agent"), ("env_managed", "completed", None)],
)
async def test_on_no_action_policy(policy: str, status: str, fault: Any) -> None:
    from loop.core import run_trial

    env = CounterEnv(idle_sec=0.2)
    trial = _trial(on_no_action=policy)
    out = await run_trial(env, trial, {"seat_0": _act_once, "seat_1": _do_nothing})
    assert (out.status, out.fault) == (status, fault)
    assert env.closed == 1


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


@RED
@settings(max_examples=200, deadline=None)
@given(schema=st.one_of(_schemas, _nested), seed=st.integers(0, 2**32))
def test_random_policy_generates_schema_valid_payloads(schema: dict, seed: int) -> None:
    import jsonschema

    from loop.core import ActionSpec, random_policy

    spec = ActionSpec("act", "generated", schema)
    payload = random_policy(spec, random.Random(seed))
    jsonschema.validate(payload, schema)
    json.dumps(payload, allow_nan=False)
    assert random_policy(spec, random.Random(seed)) == payload, "must be rng-deterministic"
