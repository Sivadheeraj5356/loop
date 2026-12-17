"""Stdlib-only kernel: events, seats, visibility lenses, named RNG and the trial runtime. One
trial is one `run_trial()` call: the kernel owns the event log, hands every seat a port scoped
to its own redacted view, and funnels every action through a single-writer lock."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import hashlib
import importlib.util
import json
import math
import random
import re
import string
import sys
from collections.abc import Awaitable, Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, get_args

EVENTS_VERSION = "loop-events/1"
OBSERVE_SEC = 30.0  # how long an idle driven seat long-polls `observe()`
SEAT_GRACE_SEC = 3.0  # max wait for seats (MCP, claude -p) to see "ended" and exit cleanly
ENV_METHODS = ("seats", "start", "action_specs", "awaiting", "act", "wait", "close")

_SEAT_ID = r"[a-z0-9][a-z0-9_-]{0,47}"  # also a safe path component: no "/", no ".."
_LENS = re.compile(rf"public|seat:({_SEAT_ID})")

Vis = str | tuple[str, ...]  # "public" | "kernel" | non-empty (seat_id, ...)
Status = Literal["completed", "void", "paused", "error"]
Fault = Literal["agent", "env", "infra", "timeout", "limit", None]
OnNoAction = Literal["void", "env_managed"]


class InfraError(Exception):
    """The harness failed, not the agent or the contract: the trial is retried."""


class _EnvError(Exception):
    """The contract crashed mid-trial; `MediatedPort.env_error` keeps the real exception."""


def _require(value: Any, literal: Any, what: str) -> None:
    allowed = get_args(literal)
    if value not in allowed:
        raise ValueError(f"{what} must be one of {allowed}, got {value!r}")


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
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", self.name):
            raise ValueError(f"action name must match [a-zA-Z0-9_-]{{1,64}}: {self.name!r}")
        schema = self.json_schema
        extra = schema.get("additionalProperties", True) if isinstance(schema, dict) else None
        if not isinstance(extra, bool | dict) or not json.dumps(schema, allow_nan=False):
            raise ValueError(f"{self.name}: json_schema must be a JSON object whose"
                             f" additionalProperties is a boolean or a schema: {schema!r}")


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
    on_no_action: OnNoAction = "void"

    def __post_init__(self) -> None:
        if not isinstance(self.seat_id, str) or not re.fullmatch(_SEAT_ID, self.seat_id):
            raise ValueError(f"seat_id must match ^{_SEAT_ID}$: {self.seat_id!r}")
        _require(self.on_no_action, OnNoAction, "on_no_action")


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
        _require(self.status, Status, "status")
        _require(self.fault, Fault, "fault")

    def public(self) -> dict[str, Any]:
        """The projection every lens may see: error reasons (raw exception text) are dropped."""
        reason = f"{self.fault} error" if self.status == "error" else self.reason
        return {"status": self.status, "fault": self.fault, "metrics": self.metrics,
                "reason": reason}


def _no_boundary(_label: str, _value: Any) -> bool:
    return False


@dataclass(slots=True)
class EnvContext:
    """What an environment holds of the kernel. Seats never receive one."""

    trial: Trial
    emit: Callable[..., Event]
    rng: Callable[[str, Any], random.Random]
    boundary: Callable[[str, Any], bool] = _no_boundary

    @property
    def params(self) -> dict[str, Any]:  # `ctx.params` is `ctx.trial.params`
        return self.trial.params


class ActionPort(Protocol):
    """The only surface a seat touches: its specs, its redacted view, its actions."""

    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]: ...
    async def observe(self, seat_id: str, cursor: int, timeout_s: float = 0.0) -> ObsBatch: ...
    async def act(self, seat_id: str, action_id: str, name: str,
                  payload: dict[str, Any]) -> ActionAck: ...


class Environment(Protocol):
    """A contract. `action_specs` is a seat's frozen tool catalog for the whole trial;
    `awaiting` says whether that seat owes a decision right now."""

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]: ...
    async def start(self, ctx: EnvContext) -> None: ...
    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]: ...
    def awaiting(self, seat_id: str) -> bool: ...
    async def act(self, seat_id: str, action_id: str, name: str,
                  payload: dict[str, Any]) -> ActionAck: ...
    async def wait(self, ctx: EnvContext) -> Outcome: ...
    async def close(self, ctx: EnvContext) -> None: ...


# A seat runs until it observes `status == "ended"`; it gets its own port and RNG, nothing else.
SeatRunner = Callable[[str, ActionPort, random.Random], Awaitable[None]]


def load_contract(path: str | Path) -> type:
    """Import a contract (a `.py` file or a directory's `contract.py`) and return its one
    Environment class; `ValueError` otherwise. Its directory joins `sys.path` for siblings."""
    path = Path(path)
    file = (path / "contract.py" if path.is_dir() else path).resolve()
    tag = hashlib.sha256(str(file).encode()).hexdigest()[:8]  # two dirs' contract.py stay apart
    spec = importlib.util.spec_from_file_location(f"loop_contract_{file.stem}_{tag}", file)
    if not file.is_file() or spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}: expected a .py file or a dir with contract.py")
    sys.path.insert(0, str(file.parent))  # sibling modules import (`loop run` undoes it)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # @dataclass and Pydantic resolve annotations through it
    spec.loader.exec_module(module)
    found = [obj for obj in vars(module).values()
             if isinstance(obj, type) and obj.__module__ == module.__name__
             and all(callable(getattr(obj, m, None)) for m in ENV_METHODS)]
    if len(found) != 1:
        raise ValueError(f"{path} must define exactly one Environment class, found {len(found)}")
    return found[0]


_CAPABILITY_URL = re.compile(r"/mcp/[A-Za-z0-9_-]{32,}")


def scrub_tokens(text: str) -> str:
    """Replace every capability URL path in `text` with `/mcp/<REDACTED>`."""
    return _CAPABILITY_URL.sub("/mcp/<REDACTED>", text)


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
# Understood: type (name or list), enum, const, anyOf/oneOf, local $ref, numeric and size
# bounds, items, prefixItems, properties, required, additionalProperties. Anything else is ignored.

_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,), "array": (list,), "string": (str,), "boolean": (bool,),
    "integer": (int,), "number": (int, float), "null": (type(None),)}
_SIZE_BOUNDS = {"string": ("minLength", "maxLength"), "array": ("minItems", "maxItems")}
_BOUNDED = (*_SIZE_BOUNDS, "integer", "number")


def _deref(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    """Follow local `$ref`s (`#/$defs/X`, `#/definitions/X`) from the root schema."""
    while "$ref" in schema:
        schema = functools.reduce(lambda node, key: node[key], schema["$ref"][2:].split("/"), root)
    return schema


def _bounds(schema: dict[str, Any], kind: str) -> tuple[Any, Any]:
    """Inclusive (lo, hi) of a sized or numeric `kind`: exclusive bounds move one float in."""
    if kind in _SIZE_BOUNDS:
        return schema.get(_SIZE_BOUNDS[kind][0], 0), schema.get(_SIZE_BOUNDS[kind][1], math.inf)
    lo, hi = schema.get("minimum", -math.inf), schema.get("maximum", math.inf)
    if "exclusiveMinimum" in schema:
        lo = max(lo, math.nextafter(schema["exclusiveMinimum"], math.inf))
    if "exclusiveMaximum" in schema:
        hi = min(hi, math.nextafter(schema["exclusiveMaximum"], -math.inf))
    return lo, hi


def schema_error(value: Any, schema: dict[str, Any], path: str = "$",
                 root: dict[str, Any] | None = None) -> str | None:
    """Return why `value` violates `schema`, or None when it conforms."""
    root = root or schema
    schema = _deref(schema, root)
    for key in ("anyOf", "oneOf"):
        if key in schema and all(schema_error(value, s, path, root) for s in schema[key]):
            return f"{path}: matches no {key} branch"
    kinds = schema.get("type", ())
    kinds = (kinds,) if isinstance(kinds, str) else kinds
    kind = next((k for k in kinds or _TYPES if isinstance(value, _TYPES.get(k, ()))
                 and isinstance(value, bool) == (k == "boolean")), None)  # bool is no JSON int
    if kinds and kind is None:
        return f"{path}: expected {' or '.join(kinds)}"
    allowed = [schema["const"]] if "const" in schema else schema.get("enum")
    if allowed is not None and not any(  # 1 == True in Python, never in JSON
            value == a and isinstance(value, bool) == isinstance(a, bool) for a in allowed):
        return f"{path}: not one of {allowed}"
    if kind in _BOUNDED:
        lo, hi = _bounds(schema, kind)
        if not lo <= (len(value) if kind in _SIZE_BOUNDS else value) <= hi:
            return f"{path}: outside [{lo}, {hi}]"
    if kind == "array":
        prefix, extra = schema.get("prefixItems", ()), schema.get("items", {})
        if extra is False and len(value) > len(prefix):
            return f"{path}: expected at most {len(prefix)} items"
        return _first(schema_error(v, prefix[i] if i < len(prefix) else extra,
                                   f"{path}[{i}]", root) for i, v in enumerate(value))
    if kind == "object":
        return _object_error(value, schema, path, root)
    return None


def _first(errors: Iterable[str | None]) -> str | None:
    return next((e for e in errors if e), None)


def _object_error(value: dict[str, Any], schema: dict[str, Any], path: str,
                  root: dict[str, Any]) -> str | None:
    props, extra = schema.get("properties", {}), schema.get("additionalProperties", True)
    missing = [k for k in schema.get("required", ()) if k not in value]
    unexpected = [k for k in value if k not in props] if extra is False else []
    if missing or unexpected:
        return f"{path}: missing {missing}, unexpected {unexpected}"
    return _first(schema_error(v, sub, f"{path}.{k}", root) for k, v in value.items()
                  if isinstance(sub := props.get(k, extra), dict))


def random_payload(schema: dict[str, Any], rng: random.Random,
                   root: dict[str, Any] | None = None) -> Any:
    """Draw a value that satisfies `schema` (same keyword subset as above)."""
    root = root or schema
    schema = _deref(schema, root)
    for key in ("anyOf", "oneOf"):
        if key in schema:
            return random_payload(rng.choice(schema[key]), rng, root)
    if "const" in schema or "enum" in schema:
        return schema["const"] if "const" in schema else rng.choice(schema["enum"])
    kind = schema.get("type") or ("object" if "properties" in schema else "null")
    kind = kind if isinstance(kind, str) else rng.choice(kind)
    if kind == "object":
        return {k: random_payload(sub, rng, root)
                for k, sub in schema.get("properties", {}).items()}
    if kind not in _BOUNDED:
        return rng.random() < 0.5 if kind == "boolean" else None
    lo, hi = _bounds(schema, kind)
    lo = lo if lo != -math.inf else 0 if hi >= 0 else hi - 100
    hi = hi if hi != math.inf else lo + (8 if kind in _SIZE_BOUNDS else 100)
    if kind == "number":
        return min(max(rng.uniform(lo, hi), lo), hi)
    n = rng.randint(math.ceil(lo), math.floor(hi))
    if kind == "string":
        return "".join(rng.choice(string.ascii_lowercase) for _ in range(n))
    if kind == "array":  # with no `items` any element would do: emit as few as allowed
        prefix, extra = schema.get("prefixItems", ()), schema.get("items", {})
        cap = min(len(prefix), math.floor(hi)) if extra is False else math.floor(hi)
        has_elems = bool(prefix) or ("items" in schema and extra is not False)
        n = min(max(n, len(prefix)) if has_elems else math.ceil(lo), cap)
        return [random_payload(prefix[i] if i < len(prefix) else extra, rng, root)
                for i in range(int(n))]
    return n


async def random_seat(seat_id: str, port: ActionPort, rng: random.Random) -> None:
    """`policy:random`: whenever the seat owes a decision, take a uniformly sampled action.
    The `py=<mod>:<fn>` seat contract: `observe` until `obs.status == "ended"`, `act` on a token."""
    cursor = rejects = 0
    while True:
        obs = await port.observe(seat_id, cursor, OBSERVE_SEC)
        cursor = obs.cursor
        if obs.status == "ended":
            return
        if obs.action_token:
            spec = rng.choice(port.action_specs(seat_id))
            ack = await port.act(seat_id, obs.action_token, spec.name,
                                 random_payload(spec.json_schema, rng))
            rejects = 0 if ack.status == "accepted" else rejects + 1  # yield on normal misses,
            await asyncio.sleep(0 if rejects <= 20 else 0.005)  # back off only once truly stuck


class MediatedPort:
    """One trial's kernel state: the event log, each seat's redacted stream, the act lock.
    `emit` appends to every authorized seat's stream, so `observe` is a slice, never a
    re-redaction. A token `<seat_id>:<n>` (n = decisions opened) goes stale once acted on or
    when the contract moves on; a rejected attempt may retry it. Seats get `seat_port()` views."""

    def __init__(self, env: Environment, trial: Trial,
                 sink: Callable[[Event], None] | None = None, *,
                 stop_at: tuple[str, Any] | None = None) -> None:
        self.env, self.events, self._sink, self._stop_at = env, [], sink, stop_at
        self.specs = {s.seat_id: s for s in env.seats(trial.params)}
        if not self.specs or set(self.specs) != {seat_id for seat_id, _ in trial.seats}:
            raise ValueError(f"trial binds seats {[s for s, _ in trial.seats]} but the contract"
                             f" declares {list(self.specs)}")
        self.ctx = EnvContext(trial, self.emit, lambda stream, key: make_rng(
            trial.seed, trial.branch, stream, key), self._boundary)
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
        self.env_error: Exception | None = None  # set by the first contract crash
        self.paused_state: dict[str, Any] | None = None

    def _boundary(self, label: str, value: Any) -> bool:
        stop = self._stop_at  # 1 == True in Python, never as a boundary
        if stop is None or (label, value) != tuple(stop) or (
                isinstance(value, bool) != isinstance(stop[1], bool)):
            return False
        if not callable(save := getattr(self.env, "save_state", None)):
            raise TypeError(f"{type(self.env).__name__} does not implement save_state()")
        state = save()
        if not isinstance(state, dict):
            raise TypeError(f"save_state() must return a dict, got {type(state).__name__}")
        self.paused_state = json.loads(json.dumps(state, sort_keys=True, allow_nan=False))
        return True

    def _wake(self) -> None:
        self.changed.set()
        self.changed = asyncio.Event()

    @contextlib.contextmanager
    def _contract(self) -> Iterator[None]:
        """Blame a crash in the contract on the env, whichever task happened to call it."""
        try:
            yield
        except InfraError:
            raise
        except Exception as exc:
            self.env_error = self.env_error or exc
            self._wake()
            raise _EnvError() from exc

    def emit(self, kind: str, data: dict[str, Any], *, vis: Vis = "public",
             seat: str | None = None) -> Event:
        raw = json.dumps(data, sort_keys=True, allow_nan=False)  # non-JSON data fails here
        ts = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        event = Event(len(self.events), kind, json.loads(raw), vis, seat, ts)
        seats = () if vis == "kernel" else tuple(self._views) if vis == "public" else vis
        if not set(seats) <= set(self._views):
            raise ValueError(f"vis names seats outside this trial: {vis!r}")
        if self._sink is not None:
            self._sink(event)  # first: an event the store rejects leaves no trace anywhere
        self.events.append(event)
        for seat_id in dict.fromkeys(seats):
            view = self._views[seat_id]
            # Every holder gets its own copy: nobody's later mutation reaches another's.
            view.append(dataclasses.replace(event, seq=len(view), data=json.loads(raw)))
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
        with self._contract():
            owed = (self._deadline is not None and not self.ended
                    and self.env.awaiting(seat_id) and bool(self.env.action_specs(seat_id)))
        if owed and seat_id not in self._open:
            self._turn[seat_id] += 1
        (self._open.add if owed else self._open.discard)(seat_id)
        return f"{seat_id}:{self._turn[seat_id]}" if owed else None

    def absent(self) -> list[str]:
        """`on_no_action="void"` seats that were owed a decision yet never acted at all."""
        return [s for s, spec in self.specs.items()
                if spec.on_no_action == "void" and self._turn[s] and not self._accepted[s]]

    def action_specs(self, seat_id: str, *, full: bool = False) -> tuple[ActionSpec, ...]:
        with self._contract():
            return tuple(self.env.catalog() if full and hasattr(self.env, "catalog")
                         else self.env.action_specs(seat_id))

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
            spec = next((s for s in self.action_specs(seat_id) if s.name == name), None)
            if spec is None:
                return ActionAck("rejected", "unknown_action", name)
            with self._contract():
                error = schema_error(payload, spec.json_schema)
            if error:
                return ActionAck("rejected", "schema_invalid", error)
            # Logged before the contract applies it, so its consequences follow it in the log.
            # The log and the contract each get their own copy: neither can alter the other's.
            self.emit("action", {"action_id": action_id, "name": name,
                                 "payload": json.loads(call)[1]}, vis=(seat_id,), seat=seat_id)
            with self._contract():
                ack = await self.env.act(seat_id, action_id, name, json.loads(call)[1])
            if ack.status == "accepted":
                self._spent[seat_id, action_id] = (call, ack)
                self._accepted[seat_id] += 1
                self._open.discard(seat_id)
            else:
                self.emit("action.rejected", {"action_id": action_id, "code": ack.code, **(
                    {"reason": ack.reason} if ack.reason else {})}, vis=(seat_id,), seat=seat_id)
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

        def action_specs(self, seat_id: str, *, full: bool = False) -> tuple[ActionSpec, ...]:
            own(seat_id)
            return port.action_specs(seat_id, full=full)

        async def observe(self, seat_id: str, cursor: int, timeout_s: float = 0.0) -> ObsBatch:
            own(seat_id)
            return await port.observe(seat_id, cursor, timeout_s)

        async def act(self, seat_id: str, action_id: str, name: str,
                      payload: dict[str, Any]) -> ActionAck:
            own(seat_id)
            return await port.act(seat_id, action_id, name, payload)

    return SeatPort()


def _error(fault: Fault, what: str, exc: BaseException) -> Outcome:
    where, tb = "", exc.__traceback__
    while fault == "env" and tb is not None:  # kernel lens: innermost (file:line); public: no
        name = re.split(r"[/\\]", tb.tb_frame.f_code.co_filename)[-1]
        where, tb = f" ({name}:{tb.tb_lineno})", tb.tb_next
    return Outcome("error", fault, reason=f"{what}: {type(exc).__name__}: {exc}{where}")


async def run_trial(env: Environment, trial: Trial, runners: dict[str, SeatRunner],
                    sink: Callable[[Event], None] | None = None, *,
                    trial_timeout_sec: float = 60.0, connect_timeout_sec: float = 30.0,
                    stop_at: tuple[str, Any] | None = None,
                    initial_state: dict[str, Any] | None = None,
                    on_pause: Callable[[dict[str, Any]], None] | None = None) -> Outcome:
    """Run one trial to an `Outcome`. On return no seat task survives and `env.close()` ran."""
    port = MediatedPort(env, trial, sink, stop_at=stop_at)
    if set(port.specs) - set(runners):
        raise ValueError(f"no runner for seats {sorted(set(port.specs) - set(runners))}")
    restored: dict[str, Any] | None = None
    if initial_state is not None:
        if not isinstance(initial_state, dict):
            raise TypeError(f"initial_state must be a dict, got {type(initial_state).__name__}")
        restored = json.loads(json.dumps(initial_state, allow_nan=False))
    port.emit("trial.start", {"contract": trial.contract, "seats": list(port.specs),
                              "roles": {s: spec.role for s, spec in port.specs.items()}})
    port.emit("trial.meta", {"branch": trial.branch, "from_state": trial.from_state,
                             "params": trial.params, "seed": trial.seed}, vis="kernel")
    try:
        try:
            outcome = await _play(port, runners, trial_timeout_sec, connect_timeout_sec, restored)
        finally:
            await env.close(port.ctx)
    except InfraError as exc:
        outcome = _error("infra", "harness", exc)
    except Exception as exc:
        outcome = _error("env", "contract", port.env_error or exc)
    try:
        json.dumps(outcome.public(), sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:  # the contract's metrics are not JSON
        outcome = _error("env", "contract", exc)
    if outcome.status == "paused" and port.paused_state is not None and on_pause is not None:
        on_pause(port.paused_state)
    port.emit("trial.end", outcome.public())
    return outcome


async def _play(port: MediatedPort, runners: dict[str, SeatRunner], trial_timeout_sec: float,
                connect_timeout_sec: float, initial_state: dict[str, Any] | None) -> Outcome:
    trial = port.ctx.trial
    if initial_state is not None:
        restore = getattr(port.env, "restore_state", None)
        if not callable(restore):
            raise TypeError(f"{type(port.env).__name__} does not implement restore_state()")
        restore(initial_state)
    await port.env.start(port.ctx)  # seats start only once the contract has dealt
    st = initial_state.get("state") if isinstance(initial_state, dict) else None
    step_tag = st.get("tick") if isinstance(st, dict) and "tick" in st else "resumed"
    salt = "" if initial_state is None else f"@r:{step_tag}"  # advances RNG, keeps edits paired
    tasks = {s: asyncio.ensure_future(runners[s](s, seat_port(port, s), make_rng(
        trial.seed, trial.branch, "seat", s + salt))) for s in port.specs}
    try:
        outcome = await _referee(port, tasks, trial_timeout_sec, connect_timeout_sec)
        port.end()  # wakes every waiting observe() with status "ended"
        if pending := [t for t in tasks.values() if not t.done()]:  # fast seats exit in <1ms
            await asyncio.wait(pending, timeout=SEAT_GRACE_SEC)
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
            if port.env_error is not None:  # wherever it crashed, even outside a seat task
                return _error("env", "contract", port.env_error)
            if waiter is not None and waiter.done():
                return waiter.result()
            verdict = _seat_verdict(port, tasks)
            if verdict is not None:
                return verdict
            watched = [t for t in (waiter, *tasks.values()) if t is not None and not t.done()]
            rem = deadline - loop.time()
            if rem <= 0 or not await _any_news(port, watched, rem):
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
        if task.cancelled():
            return Outcome("error", "agent", reason=f"{seat_id} runner cancelled")
        exc = task.exception()
        if exc is not None:
            fault = "infra" if isinstance(exc, InfraError) else "agent"
            return _error(fault, f"{seat_id} runner", exc)
        if port.specs[seat_id].on_no_action == "void" and port.token(seat_id):
            return Outcome("void", "agent", reason=f"{seat_id} returned while owed a decision")
    return None
