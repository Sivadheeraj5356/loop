"""S1 tests for `loop.core` — the kernel contract (SPEC-LOOP-CORE v8.0 §2).

API: `Event(seq, kind, data, vis="public"|"kernel"|non-empty tuple[seat_id,...], seat=None,
ts="", v="loop-events/1")` frozen, `.to_dict()`/`Event.from_dict(d)`; `ActionSpec(name,
description, json_schema)` (rejects unsupported JSON Schema); `ObsBatch(status, cursor,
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
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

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
    emits a public consequence; `n == 4` is an env-side reject. `paused` seats owe nothing."""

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

        self.spec_calls += 1
        if seat_id in self.paused or self.acted.get(seat_id, 0) >= self.turns:
            return ()
        return (ActionSpec("add", "Add n to the shared counter.", ADD_SCHEMA),)

    async def act(self, seat_id: str, action_id: str, name: str, payload: dict) -> Any:
        from loop.core import ActionAck

        await asyncio.sleep(0)  # yield so concurrent callers interleave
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
        return Outcome("completed", metrics={"total": self.total})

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
    assert fields(EnvContext) == ["trial", "emit", "rng"], "no raw log, no trial_dir"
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


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"x": {"anyOf": [{"type": "integer"}]}}},
        {"type": ["integer", "null"]},
        {"type": "string", "pattern": "^a+$"},
        {"type": "integer", "multipleOf": 5},
        {"type": "array"},
        {"type": "array", "items": {"$ref": "#/x"}},
        {"type": "object", "additionalProperties": {"type": "string"}},
        {"properties": {}},
        {"type": "widget"},
    ],
)
def test_actionspec_fails_loudly_on_unsupported_json_schema(schema: dict) -> None:
    from loop.core import ActionSpec

    with pytest.raises(ValueError, match="(?i)schema|additionalProperties"):
        ActionSpec("act", "x", schema)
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
