"""S3 adversarial red tests — Risk Turn 10 (mid-game pause, edit & branch).

Public surface tested:
1. `loop.core`:
   - `EnvContext.boundary: Callable[[str, Any], bool]` (defaults to no-op returning `False`).
   - `run_trial(..., stop_at=None, initial_state=None, on_pause=None)`:
     - `ctx.boundary(label, value)` checks exact `(label, value)` match including bool != int;
       on match calls `env.save_state()`, validates JSON (`allow_nan=False`) dict snapshot,
       and returns `True`; `on_pause(snapshot)` runs ONLY if trial ends `status == "paused"`.
     - Missing/raising/non-dict/non-JSON/NaN `save_state()` -> `Outcome("error", "env", ...)`.
     - `initial_state` (including `{}`) calls `env.restore_state(copy)` BEFORE `env.start(ctx)`
       with a fresh JSON copy; missing/raising `restore_state()` -> `Outcome("error", "env", ...)`.
     - Resumed seats start `state_only` from `start()` opening events; restored secrets stay
       strictly isolated by `vis`.
2. `loop.store`:
   - `STATE_FILE = "state.json"`, atomic `write_state(...)` (rejects NaN/Inf/non-JSON),
     `read_state(path)` (accepts `state.json`, custom file, or `<trial_dir>`, validates keys).
3. `loop.cli`:
   - `loop run --stop-at <label>=<val>` and `--from <state_or_trial_dir>`, flag budget <= 12,
     continuous vs paused+resumed equivalence, hand-edited counterfactual divergence,
     `G`-way RLVR rollouts (`-n 4 --from` -> `branch` `g0..g3` sharing `seed`), error hygiene.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

LOOP = Path(sys.executable).parent / "loop"
SEATS = ("seat_0", "seat_1")
_UNSET = object()
BID_SCHEMA = {
    "type": "object",
    "properties": {"amount": {"type": "integer", "minimum": 0, "maximum": 100}},
    "required": ["amount"],
    "additionalProperties": False,
}


# ------------------------------------------------------------------- fixtures & helpers


MULTI_ROUND_CONTRACT = '''
"""Three-round simultaneous sealed-bid auction with pause/restore support."""

from __future__ import annotations

import asyncio
from typing import Any

from loop.core import ActionAck, ActionSpec, EnvContext, Outcome, SeatSpec

SEATS = ("seat_0", "seat_1")
NUM_ROUNDS = 3
BID = ActionSpec(
    "bid",
    "Submit your sealed bid for the current round.",
    {
        "type": "object",
        "properties": {"amount": {"type": "integer", "minimum": 0, "maximum": 100}},
        "required": ["amount"],
        "additionalProperties": False,
    },
)


class MultiRoundSealedBidEnv:
    name = "multi_round_sealed_bid"

    def __init__(self) -> None:
        self.round = 1
        self.balances: dict[str, int] = {"seat_0": 100, "seat_1": 100}
        self.secrets: dict[str, str] = {}
        self.round_winners: list[str] = []
        self.round_prices: list[int] = []
        self.valuations: dict[str, int] = {}
        self.bids: dict[str, int] = {}
        self.accepting = False
        self.restored = False
        self.all_bids_in = asyncio.Event()

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return tuple(SeatSpec(s, "bidder") for s in SEATS)

    def save_state(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "balances": dict(self.balances),
            "secrets": dict(self.secrets),
            "round_winners": list(self.round_winners),
            "round_prices": list(self.round_prices),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.round = int(state["round"])
        self.balances = {s: int(state["balances"][s]) for s in SEATS}
        self.secrets = {s: str(state["secrets"][s]) for s in SEATS}
        self.round_winners = list(state["round_winners"])
        self.round_prices = list(state["round_prices"])
        self.restored = True

    async def start(self, ctx: EnvContext) -> None:
        if not self.restored:
            for s in SEATS:
                rng = ctx.rng("secret", s)
                self.secrets[s] = f"VAULT_{s}_{rng.getrandbits(48):012x}"
        ctx.emit(
            "game.state",
            {
                "round": self.round,
                "round_winners": list(self.round_winners),
                "round_prices": list(self.round_prices),
            },
            vis="public",
        )
        for s in SEATS:
            ctx.emit(
                "private.state",
                {"round": self.round, "balance": self.balances[s], "secret": self.secrets[s]},
                vis=(s,),
                seat=s,
            )

    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]:
        return (BID,)

    def awaiting(self, seat_id: str) -> bool:
        return self.accepting and seat_id not in self.bids

    async def act(self, seat_id: str, action_id: str, name: str,
                  payload: dict[str, Any]) -> ActionAck:
        self.bids[seat_id] = int(payload["amount"])
        if len(self.bids) == len(SEATS):
            self.all_bids_in.set()
        return ActionAck("accepted")

    async def wait(self, ctx: EnvContext) -> Outcome:
        while self.round <= NUM_ROUNDS:
            if ctx.boundary("round", self.round):
                return Outcome(
                    "paused",
                    None,
                    {
                        "paused_at_round": self.round,
                        "balances": dict(self.balances),
                        "round_winners": list(self.round_winners),
                        "round_prices": list(self.round_prices),
                    },
                    f"paused at round {self.round}",
                )
            self.valuations = {}
            self.bids = {}
            self.all_bids_in = asyncio.Event()
            for s in SEATS:
                rng = ctx.rng("deal", f"round_{self.round}:{s}")
                val = rng.randint(20, 100)
                canary = f"CANARY_R{self.round}_{s}_{rng.getrandbits(48):012x}"
                self.valuations[s] = val
                ctx.emit(
                    "private.valuation",
                    {"round": self.round, "valuation": val, "balance": self.balances[s],
                     "canary": canary},
                    vis=(s,),
                    seat=s,
                )
            self.accepting = True
            ctx.emit("round.open", {"round": self.round}, vis="public")
            await self.all_bids_in.wait()
            self.accepting = False
            effective = {s: min(self.bids[s], max(0, self.balances[s])) for s in SEATS}
            price = max(effective.values())
            tied = sorted(s for s, b in effective.items() if b == price)
            winner = ctx.rng("tiebreak", f"round_{self.round}").choice(tied)
            self.balances[winner] += self.valuations[winner] - price
            self.round_winners.append(winner)
            self.round_prices.append(price)
            ctx.emit("round.cleared", {"round": self.round, "winner": winner, "price": price},
                     vis="public")
            self.round += 1
        return Outcome(
            "completed",
            None,
            {
                "balances": dict(self.balances),
                "round_winners": list(self.round_winners),
                "round_prices": list(self.round_prices),
            },
            "normal",
        )

    async def close(self, ctx: EnvContext) -> None:
        return None
'''


MARKOV_SEATS = '''
"""Deterministic state-only seat: bids min(balance, valuation // 2) from observed events."""


async def bid_half_val(seat_id, port, rng):
    cursor = 0
    latest_val = 10
    latest_bal = 100
    while True:
        obs = await port.observe(seat_id, cursor, 5.0)
        cursor = obs.cursor
        for ev in obs.events:
            if ev.kind == "private.valuation":
                latest_val = ev.data["valuation"]
                latest_bal = ev.data["balance"]
            elif ev.kind == "private.state":
                latest_bal = ev.data["balance"]
        if obs.status == "ended":
            return
        if obs.action_token:
            bid = max(0, min(100, min(latest_bal, latest_val // 2)))
            await port.act(seat_id, obs.action_token, "bid", {"amount": bid})
'''


def _trial(*, seed: int = 42, branch: str = "main", from_state: str | None = None,
           n_seats: int = 2) -> Any:
    from loop.core import Trial

    seats = tuple((f"seat_{i}", "test") for i in range(n_seats))
    return Trial("trial-000", "pause_test", {}, seed, branch, seats, from_state=from_state)


async def _bid_fixed(seat_id: str, port: Any, rng: Any) -> None:
    cursor = 0
    while True:
        obs = await port.observe(seat_id, cursor, 5.0)
        cursor = obs.cursor
        if obs.status == "ended":
            return
        if obs.action_token:
            await port.act(seat_id, obs.action_token, "bid", {"amount": 10})


def _dump(events: list[Any]) -> str:
    return json.dumps([e.to_dict() for e in events], sort_keys=True)


def _contains_key(obj: Any, key: str) -> bool:
    if isinstance(obj, dict):
        return key in obj or any(_contains_key(v, key) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_key(v, key) for v in obj)
    return False


class _BaseNoHooksEnv:
    """Minimal 2-seat environment with NO save_state / restore_state hooks."""

    def __init__(self, *, probes: list[tuple[str, Any]] | None = None) -> None:
        self.probes = probes or [("round", 2)]
        self.probe_results: list[tuple[str, Any, bool]] = []
        self.calls: list[str] = []
        self.bids: dict[str, int] = {}
        self.accepting = False
        self.started = False
        self.closed = 0
        self.done = asyncio.Event()

    def seats(self, params: dict[str, Any]) -> tuple:
        from loop.core import SeatSpec

        return tuple(SeatSpec(s, "bidder") for s in SEATS)

    async def start(self, ctx: Any) -> None:
        self.started = True
        self.calls.append("start")
        ctx.emit("setup", {"ok": True})

    def action_specs(self, seat_id: str) -> tuple:
        from loop.core import ActionSpec

        return (ActionSpec("bid", "Bid.", BID_SCHEMA),)

    def awaiting(self, seat_id: str) -> bool:
        return self.accepting and seat_id not in self.bids

    async def act(self, seat_id: str, action_id: str, name: str,
                  payload: dict[str, Any]) -> Any:
        from loop.core import ActionAck

        self.bids[seat_id] = payload["amount"]
        if len(self.bids) == len(SEATS):
            self.done.set()
        return ActionAck("accepted")

    async def wait(self, ctx: Any) -> Any:
        from loop.core import Outcome

        self.calls.append("wait")
        for label, value in self.probes:
            hit = ctx.boundary(label, value)
            self.probe_results.append((label, value, hit))
            if hit:
                return Outcome("paused", None, {"paused_at": value}, "paused")
        self.accepting = True
        ctx.emit("round.open", {"round": 1})
        await self.done.wait()
        self.accepting = False
        return Outcome("completed", None, {"bids": dict(self.bids)}, "normal")

    async def close(self, ctx: Any) -> None:
        self.closed += 1
        self.calls.append("close")


class _PauseableEnv(_BaseNoHooksEnv):
    """Configurable env with save_state/restore_state for testing every kernel boundary rule."""

    def __init__(
        self,
        *,
        probes: list[tuple[str, Any]] | None = None,
        saved_payload: Any = _UNSET,
        save_raises: Exception | None = None,
        restore_raises: Exception | None = None,
        mutate_after_boundary: bool = False,
        mutate_in_restore: bool = False,
        after_boundary: str = "pause",
    ) -> None:
        super().__init__(probes=probes)
        self.saved_payload = saved_payload
        self.save_raises = save_raises
        self.restore_raises = restore_raises
        self.mutate_after_boundary = mutate_after_boundary
        self.mutate_in_restore = mutate_in_restore
        self.after_boundary = after_boundary
        self.save_calls = 0
        self.restore_calls = 0
        self.restored_state: dict[str, Any] | None = None
        self._live_state: dict[str, Any] = {
            "round": 2,
            "balances": {"seat_0": 120, "seat_1": 80},
            "log": ["r1"],
        }

    def save_state(self) -> Any:
        self.save_calls += 1
        if self.save_raises is not None:
            raise self.save_raises
        if self.saved_payload is not _UNSET:
            return self.saved_payload
        return self._live_state

    def restore_state(self, state: dict[str, Any]) -> None:
        self.restore_calls += 1
        self.calls.append("restore_state")
        if self.restore_raises is not None:
            raise self.restore_raises
        self.restored_state = copy.deepcopy(state)
        if self.mutate_in_restore:
            state["mutated_top"] = True
            if isinstance(state.get("balances"), dict):
                state["balances"]["seat_0"] = -9999
            if isinstance(state.get("log"), list):
                state["log"].append("corrupted")

    async def start(self, ctx: Any) -> None:
        await super().start(ctx)
        secrets = (self.restored_state or {}).get("secrets", {})
        for s in SEATS:
            if s in secrets:
                ctx.emit("private.state", {"secret": secrets[s]}, vis=(s,), seat=s)

    async def wait(self, ctx: Any) -> Any:
        from loop.core import Outcome

        self.calls.append("wait")
        for label, value in self.probes:
            hit = ctx.boundary(label, value)
            self.probe_results.append((label, value, hit))
            if hit:
                if self.mutate_after_boundary:
                    self._live_state["round"] = 999
                    self._live_state["balances"]["seat_0"] = -1
                    self._live_state["log"].append("post_boundary_mutation")
                if self.after_boundary == "crash":
                    raise RuntimeError("boom-secret-after-boundary")
                if self.after_boundary == "ignore":
                    break
                return Outcome("paused", None, {"paused_at_round": 2}, "paused")
        self.accepting = True
        ctx.emit("round.open", {"round": 2})
        await self.done.wait()
        self.accepting = False
        return Outcome("completed", None, {"bids": dict(self.bids)}, "normal")

    async def close(self, ctx: Any) -> None:
        if self.mutate_after_boundary:
            self._live_state["closed_mutation"] = True
        await super().close(ctx)


def _loop(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([str(LOOP), *args], cwd=cwd, capture_output=True, text=True,
                          timeout=120)
    if check:
        assert proc.returncode == 0, f"loop {args} failed:\n{proc.stdout}\n{proc.stderr}"
    return proc


def _single_trial_dir(cwd: Path) -> Path:
    dirs = [p.parent for p in (cwd / "runs").glob("*/*/events.jsonl")]
    assert len(dirs) == 1, f"expected 1 trial dir under {cwd / 'runs'}, got {dirs}"
    return dirs[0]


def _inspect(cwd: Path, target: str, lens: str) -> tuple[dict[str, Any], str]:
    out = _loop(cwd, "inspect", target, "--lens", lens, "--json").stdout
    return json.loads(out), out


def _valuations_by_round(events: list[dict[str, Any]]) -> dict[int, dict[str, dict[str, Any]]]:
    deals: dict[int, dict[str, dict[str, Any]]] = {}
    for ev in events:
        if ev["kind"] == "private.valuation":
            r = ev["data"]["round"]
            deals.setdefault(r, {})[ev["seat"]] = {
                "valuation": ev["data"]["valuation"],
                "canary": ev["data"]["canary"],
            }
    return deals


# ------------------------------------------------------------------- 1. core.py


def test_env_context_boundary_defaults_to_noop_false() -> None:
    from loop.core import EnvContext, MediatedPort, make_rng

    trial = _trial()
    ctx = EnvContext(trial, lambda *a, **kw: None, lambda s, k: make_rng(42, "main", s, k))
    assert ctx.boundary("round", 2) is False
    assert ctx.boundary("flag", True) is False
    custom = EnvContext(trial, ctx.emit, ctx.rng, lambda label, val: label == "go" and val == 1)
    assert custom.boundary("go", 1) is True and custom.boundary("go", 2) is False
    port = MediatedPort(_BaseNoHooksEnv(), trial)
    assert port.ctx.boundary("round", 1) is False


@pytest.mark.parametrize(
    ("stop_at", "non_matches", "match"),
    [
        (("round", 1), [("turn", 1), ("round", 2), ("round", "1"), ("round", True)], ("round", 1)),
        (("round", 0), [("round", False), ("round", "0"), ("turn", 0)], ("round", 0)),
        (("flag", True), [("flag", 1), ("flag", False), ("flag", "true")], ("flag", True)),
        (("flag", False), [("flag", 0), ("flag", True), ("flag", "")], ("flag", False)),
        (("phase", "negotiate"), [("phase", "open"), ("stage", "negotiate")],
         ("phase", "negotiate")),
    ],
)
async def test_boundary_matches_exact_label_and_typed_value_including_bool_vs_int(
    stop_at: tuple[str, Any], non_matches: list[tuple[str, Any]], match: tuple[str, Any]
) -> None:
    from loop.core import run_trial

    env = _PauseableEnv(probes=[*non_matches, match])
    captured: list[dict[str, Any]] = []
    runners = {s: _bid_fixed for s in SEATS}
    out = await run_trial(env, _trial(), runners, stop_at=stop_at, on_pause=captured.append)
    assert (out.status, out.fault) == ("paused", None)
    assert env.probe_results == [(*p, False) for p in non_matches] + [(*match, True)]
    assert env.save_calls == 1 and len(captured) == 1


async def test_boundary_returns_false_when_stop_at_is_none_or_unmatched() -> None:
    from loop.core import run_trial

    runners = {s: _bid_fixed for s in SEATS}
    for stop_at in (None, ("round", 99)):
        env = _PauseableEnv(probes=[("round", 1), ("round", 2)])
        paused: list[dict[str, Any]] = []
        out = await run_trial(env, _trial(), runners, stop_at=stop_at, on_pause=paused.append)
        assert (out.status, out.fault) == ("completed", None)
        assert env.probe_results == [("round", 1, False), ("round", 2, False)]
        assert env.save_calls == 0 and paused == []


async def test_pause_snapshots_state_isolates_later_mutations_and_closes_cleanly() -> None:
    from loop.core import run_trial

    before_tasks = asyncio.all_tasks()
    env = _PauseableEnv(probes=[("round", 2)], mutate_after_boundary=True)
    events: list[Any] = []
    captured: list[dict[str, Any]] = []
    runners = {s: _bid_fixed for s in SEATS}
    out = await run_trial(
        env, _trial(), runners, events.append, stop_at=("round", 2), on_pause=captured.append
    )
    assert (out.status, out.fault) == ("paused", None)
    assert out.metrics == {"paused_at_round": 2}
    assert captured == [{"round": 2, "balances": {"seat_0": 120, "seat_1": 80}, "log": ["r1"]}]
    assert events[-1].kind == "trial.end"
    assert events[-1].data["status"] == "paused" and events[-1].data["fault"] is None
    assert env.closed == 1 and asyncio.all_tasks() == before_tasks

    # on_pause=None also pauses cleanly
    env2 = _PauseableEnv(probes=[("round", 2)])
    out2 = await run_trial(env2, _trial(), runners, stop_at=("round", 2), on_pause=None)
    assert (out2.status, out2.fault) == ("paused", None) and env2.closed == 1


async def test_on_pause_not_called_when_contract_crashes_or_ignores_boundary() -> None:
    from loop.core import run_trial

    runners = {s: _bid_fixed for s in SEATS}

    crashed_env = _PauseableEnv(probes=[("round", 2)], after_boundary="crash")
    crashed_events: list[Any] = []
    crashed_paused: list[dict[str, Any]] = []
    out_crash = await run_trial(
        crashed_env,
        _trial(),
        runners,
        crashed_events.append,
        stop_at=("round", 2),
        on_pause=crashed_paused.append,
    )
    assert (out_crash.status, out_crash.fault) == ("error", "env")
    assert crashed_paused == [] and crashed_env.closed == 1
    assert "boom-secret" not in json.dumps(crashed_events[-1].to_dict())

    ignored_env = _PauseableEnv(probes=[("round", 2)], after_boundary="ignore")
    ignored_paused: list[dict[str, Any]] = []
    out_ignore = await run_trial(
        ignored_env,
        _trial(),
        runners,
        stop_at=("round", 2),
        on_pause=ignored_paused.append,
    )
    assert (out_ignore.status, out_ignore.fault) == ("completed", None)
    assert ignored_paused == [] and ignored_env.closed == 1


@pytest.mark.parametrize(
    "env_factory",
    [
        lambda: _BaseNoHooksEnv(probes=[("round", 2)]),
        lambda: _PauseableEnv(probes=[("round", 2)], saved_payload=None),
        lambda: _PauseableEnv(probes=[("round", 2)], saved_payload=[1, 2, 3]),
        lambda: _PauseableEnv(probes=[("round", 2)], saved_payload="not-a-dict"),
        lambda: _PauseableEnv(probes=[("round", 2)], saved_payload=42),
        lambda: _PauseableEnv(probes=[("round", 2)], saved_payload={"x": float("nan")}),
        lambda: _PauseableEnv(probes=[("round", 2)], saved_payload={"x": float("inf")}),
        lambda: _PauseableEnv(probes=[("round", 2)], saved_payload={"x": float("-inf")}),
        lambda: _PauseableEnv(probes=[("round", 2)], saved_payload={"bad": {1, 2}}),
        lambda: _PauseableEnv(probes=[("round", 2)],
                              save_raises=RuntimeError("secret-save-failure")),
    ],
)
async def test_save_state_missing_invalid_or_crashing_is_env_error_not_infra(
    env_factory: Any,
) -> None:
    from loop.core import run_trial

    env = env_factory()
    events: list[Any] = []
    captured: list[dict[str, Any]] = []
    out = await run_trial(
        env,
        _trial(),
        {s: _bid_fixed for s in SEATS},
        events.append,
        stop_at=("round", 2),
        on_pause=captured.append,
    )
    assert (out.status, out.fault) == ("error", "env")
    assert captured == [] and env.closed == 1
    assert events[-1].kind == "trial.end"
    assert events[-1].data["status"] == "error" and events[-1].data["fault"] == "env"
    assert "secret-save-failure" not in json.dumps(events[-1].to_dict())


async def test_env_without_save_state_runs_normally_when_stop_at_does_not_match() -> None:
    from loop.core import run_trial

    env = _BaseNoHooksEnv(probes=[("round", 1)])
    out = await run_trial(
        env, _trial(), {s: _bid_fixed for s in SEATS}, stop_at=("round", 99)
    )
    assert (out.status, out.fault) == ("completed", None)


async def test_initial_state_restores_before_start_with_fresh_copy_and_empty_dict_support() -> None:
    from loop.core import run_trial

    runners = {s: _bid_fixed for s in SEATS}
    caller_state = {"round": 2, "balances": {"seat_0": 150, "seat_1": 90}, "log": ["r1"]}
    original = copy.deepcopy(caller_state)
    env = _PauseableEnv(probes=[], mutate_in_restore=True)
    out = await run_trial(env, _trial(), runners, initial_state=caller_state)
    assert (out.status, out.fault) == ("completed", None)
    assert env.calls == ["restore_state", "start", "wait", "close"]
    assert env.restored_state == original
    assert caller_state == original, "restore_state mutation must not leak to caller's dict"

    # Empty dict {} is not None -> restore_state({}) MUST still run; None -> MUST NOT run
    env_empty = _PauseableEnv(probes=[])
    assert (await run_trial(env_empty, _trial(), runners, initial_state={})).status == "completed"
    assert env_empty.restore_calls == 1 and env_empty.restored_state == {}

    env_none = _PauseableEnv(probes=[])
    assert (await run_trial(env_none, _trial(), runners, initial_state=None)).status == "completed"
    assert env_none.restore_calls == 0


@pytest.mark.parametrize(
    "env_factory",
    [
        lambda: _BaseNoHooksEnv(probes=[]),
        lambda: _PauseableEnv(probes=[], restore_raises=RuntimeError("secret-restore-boom")),
    ],
)
async def test_restore_state_missing_or_raising_is_env_error_before_start(
    env_factory: Any,
) -> None:
    from loop.core import run_trial

    env = env_factory()
    events: list[Any] = []
    out = await run_trial(
        env,
        _trial(),
        {s: _bid_fixed for s in SEATS},
        events.append,
        initial_state={"round": 2},
    )
    assert (out.status, out.fault) == ("error", "env")
    assert env.started is False and env.closed == 1
    assert events[-1].kind == "trial.end"
    assert events[-1].data["fault"] == "env"
    assert "secret-restore-boom" not in json.dumps(events[-1].to_dict())


async def test_resume_state_only_opening_events_and_canary_isolation() -> None:
    from loop.core import redact, run_trial

    watched: dict[str, list[Any]] = {s: [] for s in SEATS}

    async def recording_seat(seat_id: str, port: Any, rng: Any) -> None:
        cursor = 0
        while True:
            obs = await port.observe(seat_id, cursor, 5.0)
            watched[seat_id].extend(obs.events)
            cursor = obs.cursor
            if obs.status == "ended":
                return
            if obs.action_token:
                await port.act(seat_id, obs.action_token, "bid", {"amount": 15})

    snapshot = {
        "round": 2,
        "secrets": {"seat_0": "CANARY_S0_RESUMED", "seat_1": "CANARY_S1_RESUMED"},
    }
    env = _PauseableEnv(probes=[])
    events: list[Any] = []
    trial = _trial(seed=42, branch="main", from_state="/paused/trial-000/state.json")
    out = await run_trial(
        env, trial, {s: recording_seat for s in SEATS}, events.append, initial_state=snapshot
    )
    assert (out.status, out.fault) == ("completed", None)

    meta = [e for e in events if e.kind == "trial.meta"]
    assert len(meta) == 1 and meta[0].vis == "kernel"
    assert meta[0].data["from_state"] == "/paused/trial-000/state.json"

    for own, foreign in (("seat_0", "seat_1"), ("seat_1", "seat_0")):
        live = watched[own]
        assert [e.seq for e in live] == list(range(len(live)))
        assert live[0].kind == "trial.start"
        text = _dump(live)
        assert f"CANARY_{own.upper().replace('SEAT_', 'S')}_RESUMED" in text
        assert f"CANARY_{foreign.upper().replace('SEAT_', 'S')}_RESUMED" not in text
        assert not _contains_key([e.to_dict() for e in live], "seed")
        assert not _contains_key([e.to_dict() for e in live], "from_state")

    pub_text = _dump(redact(events, "public"))
    assert "CANARY_S0_RESUMED" not in pub_text and "CANARY_S1_RESUMED" not in pub_text
    assert "from_state" not in pub_text and "seed" not in pub_text


# ------------------------------------------------------------------- 2. store.py


def test_write_state_is_atomic_and_roundtrips_with_or_without_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from loop.core import Outcome
    from loop.store import STATE_FILE, read_state, write_result, write_state

    assert STATE_FILE == "state.json"
    trial_dir = tmp_path / "trial-000"
    trial_dir.mkdir()

    replaces: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def spy_replace(src: Any, dst: Any) -> None:
        assert not (trial_dir / STATE_FILE).exists(), "state.json visible before os.replace"
        assert Path(src).parent == trial_dir, "temp file must live in trial_dir"
        replaces.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    written = write_state(
        trial_dir,
        contract="multi_round_sealed_bid",
        params={"rounds": 3},
        seed=42,
        env_state={"round": 2, "balances": {"seat_0": 110, "seat_1": 90}},
    )
    assert written == trial_dir / STATE_FILE
    assert [dst.name for _, dst in replaces] == [STATE_FILE]
    assert sorted(p.name for p in trial_dir.iterdir()) == [STATE_FILE]

    expected = {
        "contract": "multi_round_sealed_bid",
        "params": {"rounds": 3},
        "seed": 42,
        "env_state": {"round": 2, "balances": {"seat_0": 110, "seat_1": 90}},
    }
    from_file = read_state(written)
    from_dir = read_state(trial_dir)
    for loaded in (from_file, from_dir):
        for k, v in expected.items():
            assert loaded[k] == v

    renamed = tmp_path / "edited_state.json"
    renamed.write_text(written.read_text(encoding="utf-8"), encoding="utf-8")
    assert read_state(renamed) == from_file

    # With explicit boundary metadata
    monkeypatch.setattr(os, "replace", real_replace)
    bdir = tmp_path / "trial-001"
    bdir.mkdir()
    bpath = write_state(
        bdir,
        contract="multi_round_sealed_bid",
        params={},
        seed=7,
        env_state={"round": 2},
        boundary={"label": "round", "value": 2},
    )
    assert read_state(bpath)["boundary"] == {"label": "round", "value": 2}
    write_result(bdir, Outcome("paused", None, {"paused_at_round": 2}))
    sealed = json.loads((bdir / "result.json").read_text(encoding="utf-8"))
    assert STATE_FILE in sealed["artifacts"]

    # Interrupted os.replace leaves no state.json
    cdir = tmp_path / "trial-002"
    cdir.mkdir()

    def die(src: Any, dst: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", die)
    with pytest.raises(KeyboardInterrupt):
        write_state(cdir, contract="c", params={}, seed=1, env_state={"round": 2})
    assert not (cdir / STATE_FILE).exists()
    assert not list(cdir.glob("*.tmp"))


@pytest.mark.parametrize(
    ("params", "env_state"),
    [
        ({}, {"score": float("nan")}),
        ({}, {"score": float("inf")}),
        ({}, {"score": float("-inf")}),
        ({"bad": float("nan")}, {"round": 2}),
        ({}, {"bad": {1, 2}}),
    ],
)
def test_write_state_rejects_nan_inf_and_non_json_without_writing(
    tmp_path: Path, params: dict[str, Any], env_state: dict[str, Any]
) -> None:
    from loop.store import STATE_FILE, write_state

    with pytest.raises((ValueError, TypeError)):
        write_state(tmp_path, contract="c", params=params, seed=1, env_state=env_state)
    assert not (tmp_path / STATE_FILE).exists()
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize(
    "raw_text",
    [
        "{not valid json",
        "[1, 2, 3]",
        "42",
        "null",
        json.dumps({"params": {}, "seed": 1, "env_state": {}}),
        json.dumps({"contract": "c", "seed": 1, "env_state": {}}),
        json.dumps({"contract": "c", "params": {}, "env_state": {}}),
        json.dumps({"contract": "c", "params": {}, "seed": 1}),
        json.dumps({"contract": "c", "params": {}, "seed": 1, "env_state": [1, 2]}),
    ],
)
def test_read_state_rejects_missing_malformed_and_incomplete_files(
    tmp_path: Path, raw_text: str
) -> None:
    from loop.store import read_state

    bad = tmp_path / "bad.json"
    bad.write_text(raw_text, encoding="utf-8")
    with pytest.raises(ValueError):
        read_state(bad)


def test_read_state_rejects_missing_path_and_empty_dir(tmp_path: Path) -> None:
    from loop.store import read_state

    with pytest.raises(ValueError):
        read_state(tmp_path / "does_not_exist.json")
    empty_dir = tmp_path / "empty_trial"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        read_state(empty_dir)


async def test_run_with_retry_does_not_retry_paused_and_preserves_state_json(
    tmp_path: Path,
) -> None:
    from loop.core import Outcome
    from loop.store import STATE_FILE, read_state, run_with_retry, write_state

    trial_dir = tmp_path / "job" / "trial-000"
    attempts = 0

    async def attempt(d: Path) -> Outcome:
        nonlocal attempts
        attempts += 1
        d.mkdir(parents=True, exist_ok=True)
        write_state(d, contract="c", params={}, seed=9, env_state={"round": 2})
        return Outcome("paused", None, {"paused_at_round": 2})

    out = await run_with_retry(attempt, trial_dir, max_attempts=3)
    assert attempts == 1 and (out.status, out.fault) == ("paused", None)
    assert read_state(trial_dir)["env_state"] == {"round": 2}
    assert (trial_dir / STATE_FILE).exists()
    assert not (tmp_path / "job" / "job.log").exists()


# ------------------------------------------------------------------- 3. CLI E2E


@pytest.fixture()
def multi_round_contract(tmp_path: Path) -> Path:
    path = tmp_path / "multi_round_auction.py"
    path.write_text(MULTI_ROUND_CONTRACT, encoding="utf-8")
    return path


def _prep_dir(tmp_path: Path, name: str, *, with_markov: bool = False) -> Path:
    d = tmp_path / name
    d.mkdir()
    if with_markov:
        (d / "markov_seats.py").write_text(MARKOV_SEATS, encoding="utf-8")
    return d


def test_cli_continuous_vs_paused_and_resumed_equivalence_markov(
    tmp_path: Path, multi_round_contract: Path
) -> None:
    from loop.store import STATE_FILE, read_state

    seat_flag = "2@py=markov_seats:bid_half_val"

    # 1. Continuous 3-round run
    cont_dir = _prep_dir(tmp_path, "cont", with_markov=True)
    _loop(cont_dir, "run", str(multi_round_contract), "-s", seat_flag, "--seed", "42", "--quiet")
    cont_trial = _single_trial_dir(cont_dir)
    cont_result = json.loads((cont_trial / "result.json").read_text(encoding="utf-8"))
    assert (cont_result["status"], cont_result["fault"]) == ("completed", None)
    cont_kernel, _ = _inspect(cont_dir, "latest", "kernel")
    cont_deals = _valuations_by_round(cont_kernel["trials"][0]["events"])

    # 2. Pause at round 2
    pause_dir = _prep_dir(tmp_path, "pause", with_markov=True)
    proc = _loop(
        pause_dir,
        "run",
        str(multi_round_contract),
        "-s",
        seat_flag,
        "--stop-at",
        "round=2",
        "--seed",
        "42",
        "--quiet",
    )
    assert proc.returncode == 0
    paused_trial = _single_trial_dir(pause_dir)
    paused_result = json.loads((paused_trial / "result.json").read_text(encoding="utf-8"))
    assert (paused_result["status"], paused_result["fault"]) == ("paused", None)
    assert (paused_trial / STATE_FILE).exists()
    assert STATE_FILE in paused_result["artifacts"]
    saved = read_state(paused_trial)
    assert saved["contract"] == "multi_round_sealed_bid" and saved["seed"] == 42
    assert saved["env_state"]["round"] == 2
    assert saved["env_state"]["round_winners"] == cont_result["metrics"]["round_winners"][:1]
    assert saved["env_state"]["round_prices"] == cont_result["metrics"]["round_prices"][:1]

    # 3. Resume unedited from <paused_trial_dir> (seed inherited, branch=="main")
    resume_dir = _prep_dir(tmp_path, "resume", with_markov=True)
    _loop(
        resume_dir,
        "run",
        str(multi_round_contract),
        "--from",
        str(paused_trial),
        "-s",
        seat_flag,
        "--quiet",
    )
    resumed_trial = _single_trial_dir(resume_dir)
    resumed_result = json.loads((resumed_trial / "result.json").read_text(encoding="utf-8"))
    assert (resumed_result["status"], resumed_result["fault"]) == ("completed", None)
    assert resumed_result["metrics"] == cont_result["metrics"]

    resumed_cfg = json.loads((resumed_trial.parent / "config.json").read_text(encoding="utf-8"))
    planned = resumed_cfg["trials"][0]
    assert planned["seed"] == 42 and planned["branch"] == "main" and planned["from_state"]

    resumed_kernel, _ = _inspect(resume_dir, "latest", "kernel")
    resumed_events = resumed_kernel["trials"][0]["events"]
    (meta,) = [e for e in resumed_events if e["kind"] == "trial.meta"]
    assert meta["vis"] == "kernel" and meta["data"]["seed"] == 42
    assert meta["data"]["branch"] == "main" and meta["data"]["from_state"] == planned["from_state"]
    resumed_deals = _valuations_by_round(resumed_events)
    assert set(resumed_deals) == {2, 3}
    assert resumed_deals[2] == cont_deals[2] and resumed_deals[3] == cont_deals[3]


def test_cli_policy_random_pause_and_resume_from_dir_or_file(
    tmp_path: Path, multi_round_contract: Path
) -> None:
    from loop.store import STATE_FILE, read_state

    cont_dir = _prep_dir(tmp_path, "cont_rand")
    _loop(cont_dir, "run", str(multi_round_contract), "-s", "2@policy:random", "--seed", "42",
          "--quiet")
    cont_trial = _single_trial_dir(cont_dir)
    cont_result = json.loads((cont_trial / "result.json").read_text(encoding="utf-8"))
    cont_kernel, _ = _inspect(cont_dir, "latest", "kernel")
    cont_deals = _valuations_by_round(cont_kernel["trials"][0]["events"])

    pause_dir = _prep_dir(tmp_path, "pause_rand")
    _loop(pause_dir, "run", str(multi_round_contract), "-s", "2@policy:random",
          "--stop-at", "round=2", "--seed", "42", "--quiet")
    paused_trial = _single_trial_dir(pause_dir)
    paused_result = json.loads((paused_trial / "result.json").read_text(encoding="utf-8"))
    assert (paused_result["status"], paused_result["fault"]) == ("paused", None)
    assert STATE_FILE in paused_result["artifacts"]
    saved = read_state(paused_trial)
    assert saved["env_state"]["round_winners"] == cont_result["metrics"]["round_winners"][:1]
    assert saved["env_state"]["round_prices"] == cont_result["metrics"]["round_prices"][:1]

    # Resume via BOTH paused_trial directory and explicit state.json file path
    outcomes = []
    for label, source in (("from_dir", paused_trial), ("from_file", paused_trial / STATE_FILE)):
        rdir = _prep_dir(tmp_path, label)
        _loop(rdir, "run", str(multi_round_contract), "--from", str(source),
              "-s", "2@policy:random", "--quiet")
        rtrial = _single_trial_dir(rdir)
        res = json.loads((rtrial / "result.json").read_text(encoding="utf-8"))
        assert (res["status"], res["fault"]) == ("completed", None)
        kernel, _ = _inspect(rdir, "latest", "kernel")
        deals = _valuations_by_round(kernel["trials"][0]["events"])
        assert deals[2] == cont_deals[2] and deals[3] == cont_deals[3]
        outcomes.append(res["metrics"])
    assert outcomes[0] == outcomes[1]


def test_cli_hand_edited_state_diverges_and_isolates_resumed_canaries(
    tmp_path: Path, multi_round_contract: Path
) -> None:
    from loop.store import STATE_FILE

    pause_dir = _prep_dir(tmp_path, "pause_cf")
    _loop(pause_dir, "run", str(multi_round_contract), "-s", "2@policy:random",
          "--stop-at", "round=2", "--seed", "42", "--quiet")
    state_path = _single_trial_dir(pause_dir) / STATE_FILE

    # Unedited twin
    twin_dir = _prep_dir(tmp_path, "twin")
    _loop(twin_dir, "run", str(multi_round_contract), "--from", str(state_path),
          "-s", "2@policy:random", "--quiet")
    twin_metrics = json.loads(
        (_single_trial_dir(twin_dir) / "result.json").read_text(encoding="utf-8")
    )["metrics"]

    # Hand-edited counterfactual state on disk
    edited = json.loads(state_path.read_text(encoding="utf-8"))
    edited["params"] = {"note": "counterfactual"}
    edited["env_state"]["balances"] = {"seat_0": 1000, "seat_1": 0}
    edited["env_state"]["secrets"] = {
        "seat_0": "EDITED_SECRET_S0_CANARY",
        "seat_1": "EDITED_SECRET_S1_CANARY",
    }
    edited_path = tmp_path / "edited_state.json"
    edited_path.write_text(json.dumps(edited), encoding="utf-8")

    cf_dir = _prep_dir(tmp_path, "cf")
    proc = _loop(cf_dir, "run", str(multi_round_contract), "--from", str(edited_path),
                 "-s", "2@policy:random")
    cf_trial = _single_trial_dir(cf_dir)
    cf_result = json.loads((cf_trial / "result.json").read_text(encoding="utf-8"))
    assert (cf_result["status"], cf_result["fault"]) == ("completed", None)
    assert cf_result["metrics"] != twin_metrics
    assert cf_result["metrics"]["balances"]["seat_0"] != twin_metrics["balances"]["seat_0"]
    assert cf_result["metrics"]["balances"]["seat_1"] != twin_metrics["balances"]["seat_1"]

    # Live stream must never print restored or new private canaries
    live_out = proc.stdout + proc.stderr
    assert "EDITED_SECRET_S0_CANARY" not in live_out
    assert "EDITED_SECRET_S1_CANARY" not in live_out
    assert "CANARY_R" not in live_out

    # Lens isolation + params/from_state inheritance
    kernel, kernel_raw = _inspect(cf_dir, "latest", "kernel")
    assert "EDITED_SECRET_S0_CANARY" in kernel_raw and "EDITED_SECRET_S1_CANARY" in kernel_raw
    (meta,) = [e for e in kernel["trials"][0]["events"] if e["kind"] == "trial.meta"]
    assert meta["data"]["params"] == {"note": "counterfactual"}
    assert meta["data"]["seed"] == 42 and meta["data"]["from_state"]

    pub, pub_raw = _inspect(cf_dir, "latest", "public")
    assert "EDITED_SECRET_S0_CANARY" not in pub_raw and "EDITED_SECRET_S1_CANARY" not in pub_raw
    assert "CANARY_R" not in pub_raw and not _contains_key(pub["trials"][0]["events"], "seed")

    s0, s0_raw = _inspect(cf_dir, "latest", "seat:seat_0")
    s1, s1_raw = _inspect(cf_dir, "latest", "seat:seat_1")
    assert "EDITED_SECRET_S0_CANARY" in s0_raw and "EDITED_SECRET_S1_CANARY" not in s0_raw
    assert "EDITED_SECRET_S1_CANARY" in s1_raw and "EDITED_SECRET_S0_CANARY" not in s1_raw
    assert not _contains_key(s0["trials"][0]["events"], "from_state")
    assert not _contains_key(s1["trials"][0]["events"], "from_state")


def test_cli_fork_g_rollouts_from_state_varies_branch_and_trajectories(
    tmp_path: Path, multi_round_contract: Path
) -> None:
    from loop.store import STATE_FILE, read_state

    pause_dir = _prep_dir(tmp_path, "pause_fork")
    _loop(pause_dir, "run", str(multi_round_contract), "-s", "2@policy:random",
          "--stop-at", "round=2", "--seed", "42", "--quiet")
    state_path = _single_trial_dir(pause_dir) / STATE_FILE
    saved = read_state(state_path)

    fork_dir = _prep_dir(tmp_path, "fork")
    _loop(fork_dir, "run", str(multi_round_contract), "--from", str(state_path),
          "-n", "4", "-s", "2@policy:random", "--quiet")
    (job_dir,) = [p for p in (fork_dir / "runs").iterdir() if p.is_dir()]
    config = json.loads((job_dir / "config.json").read_text(encoding="utf-8"))
    assert [t["branch"] for t in config["trials"]] == ["g0", "g1", "g2", "g3"]
    assert [t["seed"] for t in config["trials"]] == [42, 42, 42, 42]
    assert all(t["from_state"] for t in config["trials"])

    kernel, _ = _inspect(fork_dir, "latest", "kernel")
    assert len(kernel["trials"]) == 4
    round2_deals: set[str] = set()
    final_metrics: set[str] = set()
    for idx, tview in enumerate(kernel["trials"]):
        assert tview["result"]["status"] == "completed" and tview["result"]["fault"] is None
        (meta,) = [e for e in tview["events"] if e["kind"] == "trial.meta"]
        assert meta["data"]["branch"] == f"g{idx}" and meta["data"]["seed"] == 42
        assert meta["data"]["from_state"]
        metrics = tview["result"]["metrics"]
        assert metrics["round_winners"][:1] == saved["env_state"]["round_winners"]
        assert metrics["round_prices"][:1] == saved["env_state"]["round_prices"]
        deals = _valuations_by_round(tview["events"])
        round2_deals.add(json.dumps(deals[2], sort_keys=True))
        final_metrics.add(json.dumps(metrics, sort_keys=True))

    assert len(round2_deals) == 4, "each fork branch g0..g3 must draw distinct round-2 deals"
    assert len(final_metrics) >= 2, "forked rollouts must explore different trajectories"


def test_cli_from_wrong_contract_and_bad_stop_at_fail_cleanly_up_front(
    tmp_path: Path, multi_round_contract: Path
) -> None:
    from loop.store import write_state

    # 1. Mismatched contract in state.json
    wrong_dir = tmp_path / "wrong_state"
    wrong_dir.mkdir()
    wrong_state = write_state(
        wrong_dir, contract="different_contract", params={}, seed=42, env_state={"round": 2}
    )
    run_dir = _prep_dir(tmp_path, "err_runs")
    proc = _loop(run_dir, "run", str(multi_round_contract), "--from", str(wrong_state),
                 "-s", "2@policy:random", check=False)
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr and "no such option" not in proc.stderr.lower()
    assert "different_contract" in proc.stderr or "contract" in proc.stderr.lower()
    assert not (run_dir / "runs").exists(), "mismatched --from must fail before creating a job"

    # 2. Bad --stop-at syntax (missing '=', empty label, empty value)
    for bad in ("round", "=2", "round="):
        proc = _loop(run_dir, "run", str(multi_round_contract), "--stop-at", bad,
                     "-s", "2@policy:random", check=False)
        assert proc.returncode != 0
        assert "Traceback" not in proc.stderr and "no such option" not in proc.stderr.lower()
        assert not (run_dir / "runs").exists(), f"bad --stop-at {bad!r} must not start a job"

    # 3. Missing or corrupt --from path
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{broken", encoding="utf-8")
    for bad_path in (tmp_path / "no_such_state.json", corrupt):
        proc = _loop(run_dir, "run", str(multi_round_contract), "--from", str(bad_path),
                     "-s", "2@policy:random", check=False)
        assert proc.returncode != 0
        assert "Traceback" not in proc.stderr and "no such option" not in proc.stderr.lower()
        assert not (run_dir / "runs").exists()


def test_cli_run_flag_budget_and_pause_options() -> None:
    import typer

    from loop.cli import app

    run_cmd = typer.main.get_command(app).commands["run"]
    options = [p for p in run_cmd.params if p.param_type_name == "option" and p.name != "help"
               and not getattr(p, "hidden", False)]  # the cloud-worker flags are hidden
    assert len(options) <= 12, [p.name for p in options]
    all_opts = {opt for p in options for opt in p.opts}
    assert "--stop-at" in all_opts and "--from" in all_opts


async def test_on_pause_not_called_when_paused_outcome_metrics_are_nan() -> None:
    from loop.core import Outcome, run_trial

    class _NanPausedEnv(_PauseableEnv):
        async def wait(self, ctx: Any) -> Any:
            if ctx.boundary("round", 2):
                return Outcome("paused", None, metrics={"bad": float("nan")})
            return Outcome("completed")

    called: list[dict[str, Any]] = []
    out = await run_trial(
        _NanPausedEnv(probes=[]), _trial(), {s: _bid_fixed for s in SEATS},
        stop_at=("round", 2), on_pause=called.append,
    )
    assert out.status == "error" and out.fault == "env"
    assert called == []


def test_read_state_rejects_nan_and_infinity(tmp_path: Path) -> None:
    from loop.store import read_state

    for token in ("NaN", "Infinity", "-Infinity"):
        p = tmp_path / f"bad_{token}.json"
        p.write_text(
            f'{{"contract":"c","params":{{}},"seed":1,"env_state":{{"x":{token}}}}}',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="non-JSON"):
            read_state(p)


async def test_run_trial_rejects_bad_initial_state_up_front() -> None:
    from loop.core import run_trial

    with pytest.raises(TypeError):
        await run_trial(_PauseableEnv(probes=[]), _trial(), {s: _bid_fixed for s in SEATS},
                        initial_state=["not-a-dict"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await run_trial(_PauseableEnv(probes=[]), _trial(), {s: _bid_fixed for s in SEATS},
                        initial_state={"x": float("nan")})
