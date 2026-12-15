"""Stdlib-only kernel: events, seats, visibility lenses, named RNG and the trial runtime.

One trial is one `run_trial()` call: the kernel owns the event log, mediates every seat's
view of it through `redact()`, and funnels every action through a single-writer port.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import hashlib
import random
import re
import string
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

EVENTS_VERSION = "loop-events/1"
POLL_SEC = 0.01  # how often an idle seat re-observes
SEAT_GRACE_SEC = 0.5  # time seats get to read the final events before being cancelled

_LENS = re.compile(r"public|seat:([A-Za-z0-9_.-]+)")
_ON_NO_ACTION = ("void", "env_managed")
_STATUSES = ("completed", "void", "paused", "error")
_FAULTS = ("agent", "env", "infra", "timeout", "limit", None)

Vis = str | tuple[str, ...]  # "public" | "kernel" | (seat_id, ...)


def _require(value: Any, allowed: tuple, what: str) -> None:
    if value not in allowed:
        raise ValueError(f"{what} must be one of {allowed}, got {value!r}")


# ------------------------------------------------------------------ dataclasses


@dataclass(frozen=True)
class Event:
    """One line of `events.jsonl`. `vis` names who may see it; `seq` is its log position."""

    seq: int
    kind: str
    data: dict[str, Any]
    vis: Vis = "public"
    seat: str | None = None
    ts: str = ""
    v: str = EVENTS_VERSION

    def __post_init__(self) -> None:
        seats_only = isinstance(self.vis, tuple) and all(isinstance(s, str) for s in self.vis)
        if self.vis not in ("public", "kernel") and not seats_only:
            raise ValueError(f"vis must be 'public', 'kernel' or a tuple of seat ids: {self.vis!r}")

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["vis"] = list(self.vis) if isinstance(self.vis, tuple) else self.vis
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Event:
        vis = raw["vis"]
        return cls(**{**raw, "vis": tuple(vis) if isinstance(vis, list) else vis})


@dataclass(frozen=True)
class ActionSpec:
    """One action a seat may take; `json_schema` constrains its payload."""

    name: str
    description: str
    json_schema: dict[str, Any]


@dataclass(frozen=True)
class ObsBatch:
    """A seat's view since `cursor`. Pass `action_token` back as `action_id` to act."""

    seat_id: str
    events: tuple[Event, ...]
    cursor: int
    action_token: str | None = None
    deadline_s: float | None = None
    done: bool = False


@dataclass(frozen=True)
class ActionAck:
    status: str  # "accepted" | "rejected"
    code: str | None = None
    detail: str = ""


@dataclass(frozen=True)
class SeatSpec:
    """Public seat structure. `role` is never secret; hidden factions go through `ctx.rng`."""

    seat_id: str
    role: str
    policy: str = "policy:random"
    on_no_action: str = "void"

    def __post_init__(self) -> None:
        _require(self.on_no_action, _ON_NO_ACTION, "on_no_action")


@dataclass(frozen=True)
class Trial:
    trial_id: str
    seed: int
    seats: tuple[SeatSpec, ...]
    branch: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    trial_timeout_sec: float = 60.0


@dataclass(frozen=True)
class Outcome:
    status: str
    fault: str | None = None
    reason: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require(self.status, _STATUSES, "status")
        _require(self.fault, _FAULTS, "fault")


@dataclass
class EnvContext:
    """What an environment sees of the kernel: the event log and the named RNG."""

    trial: Trial
    trial_dir: Path | None = None
    sink: Callable[[Event], None] | None = None
    events: list[Event] = field(default_factory=list)
    done: bool = False
    deadline: float | None = None  # event-loop time at which the trial times out

    def emit(self, kind: str, data: dict[str, Any], *, vis: Vis = "public",
             seat: str | None = None) -> Event:
        ts = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        event = Event(len(self.events), kind, data, vis, seat, ts)
        self.events.append(event)
        if self.sink is not None:
            self.sink(event)
        return event

    def rng(self, stream: str, key: Any) -> random.Random:
        return make_rng(self.trial.seed, self.trial.branch, stream, key)


# -------------------------------------------------------------------- protocols


@runtime_checkable
class ActionPort(Protocol):
    """The only surface a seat touches: its specs, its redacted view, its actions."""

    def action_specs(self, seat_id: str) -> list[ActionSpec]: ...
    async def observe(self, seat_id: str, cursor: int) -> ObsBatch: ...
    async def act(self, seat_id: str, action_id: str, name: str,
                  payload: dict[str, Any]) -> ActionAck: ...


@runtime_checkable
class Environment(Protocol):
    """A contract. `action_specs` returns [] while a seat has no legal move."""

    def seats(self) -> list[SeatSpec]: ...
    async def start(self, ctx: EnvContext) -> None: ...
    def action_specs(self, seat_id: str) -> list[ActionSpec]: ...
    async def act(self, seat_id: str, action_id: str, name: str,
                  payload: dict[str, Any]) -> ActionAck: ...
    async def wait(self, ctx: EnvContext) -> Outcome: ...
    async def close(self, ctx: EnvContext) -> None: ...


SeatRunner = Callable[[str, ActionPort, EnvContext], Awaitable[None]]


# ---------------------------------------------------------------- redact + rng


def redact(events: Iterable[Event], lens: str) -> list[Event]:
    """Project a log onto `lens` ("public" | "seat:<id>") with `seq` renumbered 0..N-1."""
    match = _LENS.fullmatch(lens) if isinstance(lens, str) else None
    if match is None:
        raise ValueError(f"lens must be 'public' or 'seat:<id>', got {lens!r}")
    seat_id = match.group(1)
    visible = (e for e in events
               if e.vis == "public" or (isinstance(e.vis, tuple) and seat_id in e.vis))
    return [dataclasses.replace(e, seq=i) for i, e in enumerate(visible)]


def make_rng(seed: int, branch: str, stream: str, key: Any) -> random.Random:
    """An independent deterministic stream per (seed, branch, stream, key)."""
    digest = hashlib.sha256(f"{seed}:{branch}:{stream}:{key}".encode()).digest()
    return random.Random(int.from_bytes(digest, "big"))


# ------------------------------------------- JSON-schema subset: check + sample
# Supported keywords: type, enum, minimum, maximum, minLength, maxLength, items, minItems,
# maxItems, properties, required, additionalProperties=false. Others are ignored.

_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,), "array": (list,), "string": (str,), "boolean": (bool,),
    "integer": (int,), "number": (int, float), "null": (type(None),),
}
_SIZE_BOUNDS = {"string": ("minLength", "maxLength"), "array": ("minItems", "maxItems")}


def schema_error(value: Any, schema: dict[str, Any], path: str = "$") -> str | None:
    """Return why `value` violates `schema`, or None when it conforms."""
    kind = schema.get("type")
    if kind in _TYPES and not _is_type(value, kind):
        return f"{path}: expected {kind}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{path}: not one of {schema['enum']}"
    lo_key, hi_key = _SIZE_BOUNDS.get(kind, ("minimum", "maximum"))
    measure = len(value) if kind in _SIZE_BOUNDS else value
    if kind in _SIZE_BOUNDS or kind in ("integer", "number"):
        if measure < schema.get(lo_key, measure) or measure > schema.get(hi_key, measure):
            return f"{path}: outside {lo_key}/{hi_key}"
    if kind == "array" and "items" in schema:
        return _first(schema_error(v, schema["items"], f"{path}[{i}]")
                      for i, v in enumerate(value))
    if kind == "object":
        return _object_error(value, schema, path)
    return None


def _is_type(value: Any, kind: str) -> bool:
    is_bool = isinstance(value, bool)
    return isinstance(value, _TYPES[kind]) and (kind == "boolean" or not is_bool)


def _first(errors: Iterable[str | None]) -> str | None:
    return next((e for e in errors if e), None)


def _object_error(value: dict[str, Any], schema: dict[str, Any], path: str) -> str | None:
    props = schema.get("properties", {})
    missing = [k for k in schema.get("required", ()) if k not in value]
    if missing:
        return f"{path}: missing {missing}"
    extra = [k for k in value if k not in props]
    if extra and schema.get("additionalProperties") is False:
        return f"{path}: unexpected {extra}"
    return _first(schema_error(v, props[k], f"{path}.{k}") for k, v in value.items()
                  if k in props)


def random_policy(spec: ActionSpec, rng: random.Random) -> dict[str, Any]:
    """Draw a payload that satisfies `spec.json_schema` (same keyword subset as above)."""
    return _sample(spec.json_schema, rng)


def _sample(schema: dict[str, Any], rng: random.Random) -> Any:
    kind = schema.get("type", "object")
    if "enum" in schema:
        return rng.choice(schema["enum"])
    if kind == "object":
        return {k: _sample(sub, rng) for k, sub in schema.get("properties", {}).items()}
    if kind == "boolean":
        return rng.random() < 0.5
    if kind == "null":
        return None
    lo_key, hi_key = _SIZE_BOUNDS.get(kind, ("minimum", "maximum"))
    lo = schema.get(lo_key, 0)
    hi = schema.get(hi_key, lo + (8 if kind in _SIZE_BOUNDS else 100))
    if kind == "number":
        return min(max(rng.uniform(lo, hi), lo), hi)
    n = rng.randint(lo, hi)
    if kind == "string":
        return "".join(rng.choice(string.ascii_lowercase) for _ in range(n))
    if kind == "array":
        return [_sample(schema.get("items", {}), rng) for _ in range(n)]
    return n


async def random_seat(seat_id: str, port: ActionPort, ctx: EnvContext) -> None:
    """`policy:random`: whenever the seat may act, take a uniformly sampled legal action."""
    rng, cursor = ctx.rng("policy:random", seat_id), 0
    while True:
        obs = await port.observe(seat_id, cursor)
        cursor = obs.cursor
        if obs.done:
            return
        if obs.action_token:
            spec = rng.choice(port.action_specs(seat_id))
            await port.act(seat_id, obs.action_token, spec.name, random_policy(spec, rng))
        await asyncio.sleep(0 if obs.action_token else POLL_SEC)


# ------------------------------------------------------------------- the port


def _rejected(code: str, detail: str = "") -> ActionAck:
    return ActionAck("rejected", code, detail)


class MediatedPort:
    """The kernel's `ActionPort`: seat-redacted observation, single-writer idempotent `act`.

    A seat's token is `t<n>:<seat_id>` where n counts its accepted actions, so a token is
    spent exactly when an action is accepted and rejected attempts may be retried with it.
    """

    def __init__(self, env: Environment, ctx: EnvContext) -> None:
        self.env, self.ctx = env, ctx
        self.accepted: dict[str, int] = {}
        self._spent: dict[tuple[str, str], tuple[str, dict[str, Any], ActionAck]] = {}
        self._lock = asyncio.Lock()

    def action_specs(self, seat_id: str) -> list[ActionSpec]:
        return self.env.action_specs(seat_id)

    def _token(self, seat_id: str) -> str:
        return f"t{self.accepted.get(seat_id, 0)}:{seat_id}"

    async def observe(self, seat_id: str, cursor: int) -> ObsBatch:
        ctx = self.ctx
        view = redact(ctx.events, f"seat:{seat_id}")
        can_act = not ctx.done and bool(self.env.action_specs(seat_id))
        left = None
        if ctx.deadline is not None:
            left = max(0.0, ctx.deadline - asyncio.get_running_loop().time())
        return ObsBatch(seat_id, tuple(view[cursor:]), len(view),
                        self._token(seat_id) if can_act else None, left, ctx.done)

    async def act(self, seat_id: str, action_id: str, name: str,
                  payload: dict[str, Any]) -> ActionAck:
        async with self._lock:
            if (seat_id, action_id) in self._spent:
                spent_name, spent_payload, ack = self._spent[seat_id, action_id]
                same = (spent_name, spent_payload) == (name, payload)
                return ack if same else _rejected("idempotency_conflict")
            if self.ctx.done or action_id != self._token(seat_id):
                return _rejected("stale_token")
            spec = next((s for s in self.env.action_specs(seat_id) if s.name == name), None)
            if spec is None:
                return _rejected("unknown_action", name)
            error = schema_error(payload, spec.json_schema)
            if error:
                return _rejected("schema_invalid", error)
            payload = copy.deepcopy(payload)
            ack = await self.env.act(seat_id, action_id, name, payload)
            if ack.status == "accepted":
                self._spent[seat_id, action_id] = (name, payload, ack)
                self.accepted[seat_id] = self.accepted.get(seat_id, 0) + 1
                self.ctx.emit("action", {"action_id": action_id, "name": name,
                                         "payload": payload}, vis=(seat_id,), seat=seat_id)
            return ack


# ------------------------------------------------------------------- runtime


async def run_trial(env: Environment, trial: Trial, runners: dict[str, SeatRunner],
                    sink: Callable[[Event], None] | None = None, *,
                    trial_dir: Path | None = None) -> Outcome:
    """Run one trial to a sealed `Outcome`; `env.close()` runs however the trial ends."""
    ctx = EnvContext(trial, trial_dir, sink)
    seats = [s.seat_id for s in trial.seats]
    ctx.emit("trial.start", {"contract": getattr(env, "name", type(env).__name__),
                             "roles": {s.seat_id: s.role for s in trial.seats}, "seats": seats})
    ctx.emit("trial.meta", {"branch": trial.branch, "from_state": None, "params": trial.params,
                            "seed": trial.seed}, vis="kernel")
    try:
        try:
            outcome = await _play(env, ctx, runners)
        finally:
            await env.close(ctx)
    except Exception as exc:
        outcome = Outcome("error", "env", f"{type(exc).__name__}: {exc}")
    ctx.emit("trial.end", dataclasses.asdict(outcome))
    return outcome


async def _play(env: Environment, ctx: EnvContext, runners: dict[str, SeatRunner]) -> Outcome:
    await env.start(ctx)  # ready barrier: seats and the trial clock start only after this
    port = MediatedPort(env, ctx)
    loop = asyncio.get_running_loop()
    ctx.deadline = loop.time() + ctx.trial.trial_timeout_sec
    seats = asyncio.gather(*(runners[s.seat_id](s.seat_id, port, ctx) for s in ctx.trial.seats))
    waiter = asyncio.ensure_future(env.wait(ctx))
    try:
        outcome = await _referee(waiter, seats, ctx.deadline - loop.time())
        ctx.done = True
        await asyncio.wait({seats}, timeout=SEAT_GRACE_SEC)
    finally:
        for task in (waiter, seats):
            task.cancel()
        await asyncio.gather(waiter, seats, return_exceptions=True)
    idle = [s.seat_id for s in ctx.trial.seats
            if s.on_no_action == "void" and not port.accepted.get(s.seat_id)]
    if outcome.status == "completed" and idle:
        return Outcome("void", "agent", f"no action from {', '.join(idle)}")
    return outcome


async def _referee(waiter: asyncio.Future, seats: asyncio.Future, budget: float) -> Outcome:
    """Wait for the environment's verdict; a seat crash or the trial clock pre-empts it."""
    loop = asyncio.get_running_loop()
    deadline, pending = loop.time() + budget, {waiter, seats}
    while waiter in pending:
        done, pending = await asyncio.wait(pending, timeout=max(0.0, deadline - loop.time()),
                                           return_when=asyncio.FIRST_COMPLETED)
        if not done:
            return Outcome("void", "timeout", f"no outcome within {budget:.3g}s")
        if seats in done and seats.exception() is not None:
            return Outcome("error", "agent", f"seat runner crashed: {seats.exception()!r}")
    return waiter.result()
