"""Stdlib-only kernel: events, seats, visibility lenses, named RNG and the trial runtime.

One trial is one `run_trial()` call: the kernel owns the event log, hands every seat a port
scoped to its own redacted view, and funnels every action through a single-writer lock.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import random
import re
import string
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

EVENTS_VERSION = "loop-events/1"
OBSERVE_SEC = 30.0  # how long an idle driven seat long-polls `observe()`
SEAT_GRACE_SEC = 0.5  # time seats get to see "ended" before being cancelled

_SEAT_ID = r"[a-z0-9][a-z0-9_-]{0,47}"  # also a safe path component: no "/", no ".."
_LENS = re.compile(rf"public|seat:({_SEAT_ID})")
_ON_NO_ACTION = ("void", "env_managed")
_STATUSES = ("completed", "void", "paused", "error")
_FAULTS = ("agent", "env", "infra", "timeout", "limit", None)

Vis = str | tuple[str, ...]  # "public" | "kernel" | non-empty (seat_id, ...)
Status = Literal["completed", "void", "paused", "error"]
Fault = Literal["agent", "env", "infra", "timeout", "limit"] | None


class InfraError(Exception):
    """The harness failed, not the agent or the contract: the trial is retried."""


def _require(value: Any, allowed: tuple, what: str) -> None:
    if value not in allowed:
        raise ValueError(f"{what} must be one of {allowed}, got {value!r}")


# ------------------------------------------------------------------ dataclasses


@dataclass(frozen=True, slots=True)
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
        seats = isinstance(self.vis, tuple) and all(isinstance(s, str) for s in self.vis)
        if self.vis not in ("public", "kernel") and not (seats and self.vis):
            raise ValueError(f"vis must be 'public', 'kernel' or a seat tuple: {self.vis!r}")

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["vis"] = list(self.vis) if isinstance(self.vis, tuple) else self.vis
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Event:
        vis = raw["vis"]
        return cls(**{**raw, "vis": tuple(vis) if isinstance(vis, list) else vis})


@dataclass(frozen=True, slots=True)
class ActionSpec:
    """One action a seat may take; `json_schema` constrains its payload."""

    name: str
    description: str
    json_schema: dict[str, Any]

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z0-9_]{1,48}", self.name):
            raise ValueError(f"action name must match [a-z0-9_]{{1,48}}: {self.name!r}")
        _check_schema(self.json_schema, f"{self.name}:$")


@dataclass(frozen=True, slots=True)
class ObsBatch:
    """A seat's view since its cursor. Pass `action_token` back as `action_id` to act."""

    status: Literal["waiting", "ready", "ended"]
    cursor: int
    action_token: str | None
    events: tuple[Event, ...]
    deadline_s: float | None = None


@dataclass(frozen=True, slots=True)
class ActionAck:
    status: Literal["accepted", "rejected"]
    code: str | None = None
    reason: str | None = None
    next_obs: ObsBatch | None = None


@dataclass(frozen=True, slots=True)
class SeatSpec:
    """Public seat structure. `role` is never secret; hidden factions go through `ctx.rng`."""

    seat_id: str
    role: str
    on_no_action: Literal["void", "env_managed"] = "void"

    def __post_init__(self) -> None:
        if not isinstance(self.seat_id, str) or not re.fullmatch(_SEAT_ID, self.seat_id):
            raise ValueError(f"seat_id must match ^{_SEAT_ID}$: {self.seat_id!r}")
        _require(self.on_no_action, _ON_NO_ACTION, "on_no_action")


@dataclass(frozen=True, slots=True)
class Trial:
    """One run of a contract. `seats` binds each seat id to the agent that drives it."""

    trial_id: str
    contract: str
    params: dict[str, Any]
    seed: int
    branch: str
    seats: tuple[tuple[str, str], ...]
    from_state: str | None = None
    tags: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Outcome:
    """How a trial ended. `metrics` and any non-error `reason` are public (see `public()`);
    per-seat secrets belong in `vis`-scoped `metric` events instead."""

    status: Status
    fault: Fault = None
    metrics: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def __post_init__(self) -> None:
        _require(self.status, _STATUSES, "status")
        _require(self.fault, _FAULTS, "fault")

    def public(self) -> dict[str, Any]:
        """The projection every lens may see: error reasons (raw exception text) are dropped."""
        reason = f"{self.fault} error" if self.status == "error" else self.reason
        return {"status": self.status, "fault": self.fault, "metrics": self.metrics,
                "reason": reason}


@dataclass(slots=True)
class EnvContext:
    """What an environment holds of the kernel. Seats never receive one."""

    trial: Trial
    emit: Callable[..., Event]
    rng: Callable[[str, Any], random.Random]


# -------------------------------------------------------------------- protocols


class ActionPort(Protocol):
    """The only surface a seat touches: its specs, its redacted view, its actions."""

    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]: ...
    async def observe(self, seat_id: str, cursor: int, timeout_s: float = 0.0) -> ObsBatch: ...
    async def act(self, seat_id: str, action_id: str, name: str,
                  payload: dict[str, Any]) -> ActionAck: ...


class Environment(Protocol):
    """A contract. `action_specs` is empty while a seat owes no decision."""

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]: ...
    async def start(self, ctx: EnvContext) -> None: ...
    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]: ...
    async def act(self, seat_id: str, action_id: str, name: str,
                  payload: dict[str, Any]) -> ActionAck: ...
    async def wait(self, ctx: EnvContext) -> Outcome: ...
    async def close(self, ctx: EnvContext) -> None: ...


# A seat runs until it observes `status == "ended"`; it gets its own port and RNG, nothing else.
SeatRunner = Callable[[str, ActionPort, random.Random], Awaitable[None]]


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
# Exactly these keywords are understood; `ActionSpec` rejects any schema using another.

_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,), "array": (list,), "string": (str,), "boolean": (bool,),
    "integer": (int,), "number": (int, float), "null": (type(None),),
}
_SIZE_BOUNDS = {"string": ("minLength", "maxLength"), "array": ("minItems", "maxItems")}
_KEYWORDS = {"type", "enum", "minimum", "maximum", "minLength", "maxLength", "items", "minItems",
             "maxItems", "properties", "required", "additionalProperties", "title", "description"}


def _check_schema(schema: Any, path: str) -> None:
    """Raise on any schema the validator and sampler below would silently misread."""
    if not isinstance(schema, dict):
        raise ValueError(f"{path}: schema must be an object, got {schema!r}")
    kind, unknown = schema.get("type"), sorted(set(schema) - _KEYWORDS)
    typed = isinstance(kind, str) and kind in _TYPES and (kind != "array" or "items" in schema)
    if unknown or not (typed or "enum" in schema):
        raise ValueError(f"{path}: unsupported JSON Schema (keywords {unknown}, type {kind!r});"
                         f" supported: {sorted(_KEYWORDS)}, typed arrays need `items`")
    if not isinstance(schema.get("additionalProperties", False), bool):
        raise ValueError(f"{path}: additionalProperties must be a boolean")
    for key, sub in schema.get("properties", {}).items():
        _check_schema(sub, f"{path}.{key}")
    if "items" in schema:
        _check_schema(schema["items"], f"{path}[]")


def schema_error(value: Any, schema: dict[str, Any], path: str = "$") -> str | None:
    """Return why `value` violates `schema`, or None when it conforms."""
    kind, is_bool = schema.get("type"), isinstance(value, bool)
    if kind in _TYPES and not (isinstance(value, _TYPES[kind]) and is_bool == (kind == "boolean")):
        return f"{path}: expected {kind}"  # bool is an int in Python, never in JSON
    if "enum" in schema and value not in schema["enum"]:
        return f"{path}: not one of {schema['enum']}"
    lo_key, hi_key = _SIZE_BOUNDS.get(kind, ("minimum", "maximum"))
    measure = len(value) if kind in _SIZE_BOUNDS else value
    if kind in _SIZE_BOUNDS or kind in ("integer", "number"):
        if measure < schema.get(lo_key, measure) or measure > schema.get(hi_key, measure):
            return f"{path}: outside {lo_key}/{hi_key}"
    if kind == "array":
        return _first(schema_error(v, schema["items"], f"{path}[{i}]")
                      for i, v in enumerate(value))
    if kind == "object":
        return _object_error(value, schema, path)
    return None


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


def random_payload(schema: dict[str, Any], rng: random.Random) -> Any:
    """Draw a value that satisfies `schema` (same keyword subset as above)."""
    if "enum" in schema:
        return rng.choice(schema["enum"])
    kind = schema["type"]
    if kind == "object":
        return {k: random_payload(sub, rng) for k, sub in schema.get("properties", {}).items()}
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
        return [random_payload(schema["items"], rng) for _ in range(n)]
    return n


async def random_seat(seat_id: str, port: ActionPort, rng: random.Random) -> None:
    """`policy:random`: whenever the seat owes a decision, take a uniformly sampled action."""
    cursor = 0
    while True:
        obs = await port.observe(seat_id, cursor, OBSERVE_SEC)
        cursor = obs.cursor
        if obs.status == "ended":
            return
        if obs.action_token:
            spec = rng.choice(port.action_specs(seat_id))
            await port.act(seat_id, obs.action_token, spec.name,
                           random_payload(spec.json_schema, rng))
            await asyncio.sleep(0)  # a contract that keeps rejecting must not starve the loop


# ------------------------------------------------------------------- the port


class MediatedPort:
    """One trial's kernel state: the event log, each seat's redacted stream, the act lock.

    `emit` appends to the raw log and to the incremental stream of every authorized seat, so
    `observe` is a slice, never a re-redaction. A seat's token is `<seat_id>:<n>` where n
    counts the decisions opened for it: it goes stale when the decision is acted on or the
    contract moves on, and a rejected attempt may be retried with the same token.
    Seats are handed `seat_port()` views, never this object.
    """

    def __init__(self, env: Environment, trial: Trial,
                 sink: Callable[[Event], None] | None = None) -> None:
        self.env, self.events, self._sink = env, [], sink
        self.specs = {s.seat_id: s for s in env.seats(trial.params)}
        if not self.specs or set(self.specs) != {seat_id for seat_id, _ in trial.seats}:
            raise ValueError(f"trial binds seats {[s for s, _ in trial.seats]} but the contract"
                             f" declares {list(self.specs)}")
        self.ctx = EnvContext(trial, self.emit, lambda stream, key: make_rng(
            trial.seed, trial.branch, stream, key))
        self._views: dict[str, list[Event]] = {s: [] for s in self.specs}
        self._turn = dict.fromkeys(self.specs, 0)  # decisions opened so far, per seat
        self._open: set[str] = set()  # seats whose latest decision is still open
        self._accepted = dict.fromkeys(self.specs, 0)
        self._spent: dict[tuple[str, str], tuple[str, ActionAck]] = {}
        self._lock = asyncio.Lock()
        self._deadline: float | None = None  # None until the ready barrier lifts
        self.connected: set[str] = set()
        self.changed = asyncio.Event()  # replaced on every wake-up, so waiters never poll
        self.ended = False

    def _wake(self) -> None:
        self.changed.set()
        self.changed = asyncio.Event()

    def emit(self, kind: str, data: dict[str, Any], *, vis: Vis = "public",
             seat: str | None = None) -> Event:
        ts = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        event = Event(len(self.events), kind, data, vis, seat, ts)
        seats = () if vis == "kernel" else tuple(self._views) if vis == "public" else vis
        if not set(seats) <= set(self._views):
            raise ValueError(f"vis names seats outside this trial: {vis!r}")
        if self._sink is not None:
            self._sink(event)  # first: an event the store rejects leaves no trace anywhere
        self.events.append(event)
        for seat_id in dict.fromkeys(seats):
            view = self._views[seat_id]
            view.append(dataclasses.replace(event, seq=len(view)))
        self._wake()
        return event

    def begin(self, trial_timeout_sec: float) -> float:
        """Lift the ready barrier: seats may act and the trial clock starts now."""
        self._deadline = asyncio.get_running_loop().time() + trial_timeout_sec
        self._wake()
        return self._deadline

    def end(self) -> None:
        self.ended = True
        self._wake()

    def token(self, seat_id: str) -> str | None:
        """The seat's action token if it owes a decision now, opening a new one if needed."""
        owed = (self._deadline is not None and not self.ended
                and bool(self.env.action_specs(seat_id)))
        if owed and seat_id not in self._open:
            self._turn[seat_id] += 1
        (self._open.add if owed else self._open.discard)(seat_id)
        return f"{seat_id}:{self._turn[seat_id]}" if owed else None

    def absent(self) -> list[str]:
        """`on_no_action="void"` seats that were owed a decision yet never acted at all."""
        return [s for s, spec in self.specs.items()
                if spec.on_no_action == "void" and self._turn[s] and not self._accepted[s]]

    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]:
        return tuple(self.env.action_specs(seat_id))

    async def observe(self, seat_id: str, cursor: int, timeout_s: float = 0.0) -> ObsBatch:
        """Return at once if there is news past `cursor`, a decision owed or the trial ended;
        otherwise sleep until the kernel changes or `timeout_s` passes ("waiting")."""
        if seat_id not in self._views or cursor < 0:
            raise ValueError(f"bad observe({seat_id!r}, cursor={cursor!r})")
        if seat_id not in self.connected:
            self.connected.add(seat_id)
            self._wake()
        await asyncio.sleep(0)  # always yield: a seat re-observing in a loop can't starve clocks
        loop, view = asyncio.get_running_loop(), self._views[seat_id]
        give_up = loop.time() + timeout_s
        while True:
            token = self.token(seat_id)
            left = give_up - loop.time()
            if len(view) > cursor or token or self.ended or left <= 0:
                break
            try:
                async with asyncio.timeout(left):
                    await self.changed.wait()
            except TimeoutError:
                pass
        status = "ended" if self.ended else "ready" if token else "waiting"
        remaining = None if self._deadline is None else max(0.0, self._deadline - loop.time())
        return ObsBatch(status, len(view), token, tuple(view[cursor:]), remaining)

    async def act(self, seat_id: str, action_id: str, name: str,
                  payload: dict[str, Any]) -> ActionAck:
        try:  # canonical JSON is the idempotency key (so 1 != True) and the payload snapshot
            call = json.dumps([name, payload], sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            return ActionAck("rejected", "schema_invalid", f"payload is not JSON: {exc}")
        async with self._lock:
            if (seat_id, action_id) in self._spent:
                spent, ack = self._spent[seat_id, action_id]
                return ack if spent == call else ActionAck("rejected", "idempotency_conflict")
            token = self.token(seat_id) if seat_id in self._views else None
            if token is None or action_id != token:  # None: nothing is owed (or it ended)
                return ActionAck("rejected", "stale_token")
            spec = next((s for s in self.env.action_specs(seat_id) if s.name == name), None)
            if spec is None:
                return ActionAck("rejected", "unknown_action", name)
            error = schema_error(payload, spec.json_schema)
            if error:
                return ActionAck("rejected", "schema_invalid", error)
            # Logged before the contract applies it, so its consequences follow it in the log.
            self.emit("action", {"action_id": action_id, "name": name,
                                 "payload": json.loads(call)[1]}, vis=(seat_id,), seat=seat_id)
            ack = await self.env.act(seat_id, action_id, name, json.loads(call)[1])
            if ack.status == "accepted":
                self._spent[seat_id, action_id] = (call, ack)
                self._accepted[seat_id] += 1
                self._open.discard(seat_id)
            else:
                self.emit("action.rejected", {"action_id": action_id, "code": ack.code},
                          vis=(seat_id,), seat=seat_id)
            for other in self._views:  # the move may have opened or closed others' decisions
                self.token(other)
            self._wake()
            return ack


def seat_port(port: MediatedPort, seat_id: str) -> ActionPort:
    """`port` narrowed to one seat: no log, no `emit`, no other seat's view or actions."""

    def own(asked: str) -> None:
        if asked != seat_id:
            raise PermissionError(f"{seat_id} may not use the port as {asked!r}")

    class SeatPort:
        __slots__ = ()

        def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]:
            own(seat_id)
            return port.action_specs(seat_id)

        async def observe(self, seat_id: str, cursor: int, timeout_s: float = 0.0) -> ObsBatch:
            own(seat_id)
            return await port.observe(seat_id, cursor, timeout_s)

        async def act(self, seat_id: str, action_id: str, name: str,
                      payload: dict[str, Any]) -> ActionAck:
            own(seat_id)
            return await port.act(seat_id, action_id, name, payload)

    return SeatPort()


# ------------------------------------------------------------------- runtime


def _error(fault: Fault, what: str, exc: BaseException) -> Outcome:
    return Outcome("error", fault, reason=f"{what}: {type(exc).__name__}: {exc}")


async def run_trial(env: Environment, trial: Trial, runners: dict[str, SeatRunner],
                    sink: Callable[[Event], None] | None = None, *,
                    trial_timeout_sec: float = 60.0, connect_timeout_sec: float = 30.0) -> Outcome:
    """Run one trial to an `Outcome`. On return no seat task survives and `env.close()` ran."""
    port = MediatedPort(env, trial, sink)
    if set(port.specs) - set(runners):
        raise ValueError(f"no runner for seats {sorted(set(port.specs) - set(runners))}")
    port.emit("trial.start", {"contract": trial.contract, "seats": list(port.specs),
                              "roles": {s: spec.role for s, spec in port.specs.items()}})
    port.emit("trial.meta", {"branch": trial.branch, "from_state": trial.from_state,
                             "params": trial.params, "seed": trial.seed}, vis="kernel")
    try:
        try:
            outcome = await _play(port, runners, trial_timeout_sec, connect_timeout_sec)
        finally:
            await env.close(port.ctx)
    except InfraError as exc:
        outcome = _error("infra", "harness", exc)
    except Exception as exc:
        outcome = _error("env", "contract", exc)
    port.emit("trial.end", outcome.public())
    return outcome


async def _play(port: MediatedPort, runners: dict[str, SeatRunner], trial_timeout_sec: float,
                connect_timeout_sec: float) -> Outcome:
    trial = port.ctx.trial
    await port.env.start(port.ctx)  # seats start only once the contract has dealt
    tasks = {s: asyncio.ensure_future(runners[s](
        s, seat_port(port, s), make_rng(trial.seed, trial.branch, "seat", s))) for s in port.specs}
    try:
        outcome = await _referee(port, tasks, trial_timeout_sec, connect_timeout_sec)
        port.end()
        await asyncio.wait(tasks.values(), timeout=SEAT_GRACE_SEC)
    finally:  # however the trial ended, no seat outlives it
        port.end()
        for task in tasks.values():
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
    if outcome.status == "completed" and port.absent():
        return Outcome("void", "agent", reason=f"no action from {', '.join(port.absent())}")
    return outcome


async def _referee(port: MediatedPort, tasks: dict[str, asyncio.Future],
                   trial_timeout_sec: float, connect_timeout_sec: float) -> Outcome:
    """Hold the ready barrier, then wait for the contract's verdict; a seat fault or a clock
    pre-empts it. The trial clock starts only when every seat has connected or returned."""
    loop = asyncio.get_running_loop()
    deadline, waiter = loop.time() + connect_timeout_sec, None
    try:
        while True:
            if waiter is None and all(s in port.connected or t.done() for s, t in tasks.items()):
                deadline = port.begin(trial_timeout_sec)
                waiter = asyncio.ensure_future(port.env.wait(port.ctx))
            if waiter is not None and waiter.done():
                return waiter.result()
            verdict = _seat_verdict(port, tasks)
            if verdict is not None:
                return verdict
            watched = [t for t in (waiter, *tasks.values()) if t is not None and not t.done()]
            if not await _any_news(port, watched, deadline - loop.time()):
                if waiter is not None:
                    return Outcome("void", "timeout",
                                   reason=f"no outcome within {trial_timeout_sec:.3g}s")
                late = sorted(set(tasks) - port.connected)
                return Outcome("error", "infra", reason=f"seats never connected: {late}")
    finally:
        if waiter is not None:
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)


async def _any_news(port: MediatedPort, watched: list[asyncio.Future], timeout: float) -> bool:
    """Sleep until a watched future finishes or the kernel changes; False on timeout."""
    changed = asyncio.ensure_future(port.changed.wait())
    try:
        done, _ = await asyncio.wait([changed, *watched], timeout=max(0.0, timeout),
                                     return_when=asyncio.FIRST_COMPLETED)
        return bool(done)
    finally:
        changed.cancel()


def _seat_verdict(port: MediatedPort, tasks: dict[str, asyncio.Future]) -> Outcome | None:
    """A crashed seat is an error; a `void` seat that returned while owed a decision voids."""
    for seat_id, task in tasks.items():
        if not task.done():
            continue
        exc = task.exception()
        if exc is not None:
            fault = "infra" if isinstance(exc, InfraError) else "agent"
            return _error(fault, f"{seat_id} runner", exc)
        if port.specs[seat_id].on_no_action == "void" and port.token(seat_id):
            return Outcome("void", "agent", reason=f"{seat_id} returned while owed a decision")
    return None
