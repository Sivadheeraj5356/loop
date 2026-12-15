"""Outpost — Many-vs-World cooperative social survival contract (4 Crew vs escalating hazards).

Terminology: in `loop`, executable multi-agent games/mechanisms are **contracts** (never "sims"
or "simulations"). Each run executes sealed **trials** across **seats** with lens-enforced privacy.

Showcases team-vs-contract survival play on `loop`:
- 4 crew seats (`seat_0` hull_officer, `seat_1` life_officer, `seat_2` reactor_officer, `seat_3`
  ops_officer) trying to keep Hull, Oxygen, and Power strictly above 0 for `cycles` crisis cycles
  (default 6 cycles; override via `[params]`: `cycles = 6`, `difficulty = "normal" | "hard"`).
- **Asymmetric private sensors (`vis=(seat,)`)**: each cycle, each officer receives ONLY their own
  sensor reading (hull damage, oxygen drain, power drain, OR which single system faces a critical
  cascade requiring >=2 crew to contain + wreckage cache yield). No single seat has the full view.
- **PublicBoard** + **PrivateDMs** (`free_text = True`): each cycle runs `brief` (share sensor
  intel & divide labor) -> `act` (simultaneous crew tasks).
- **AtomicLedger**: tracks conserved spare parts across `depot`, `wreckage`, and `used`.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import Field

from loop.core import Outcome, SeatSpec
from loop.kit import Action, AtomicLedger, PrivateDMs, PublicBoard, TickKit, TickState

SeatId = Literal["seat_0", "seat_1", "seat_2", "seat_3"]
SEATS: tuple[SeatId, ...] = ("seat_0", "seat_1", "seat_2", "seat_3")
ROLES = ("hull_officer", "life_officer", "reactor_officer", "ops_officer")
SYSTEMS = ("hull", "oxygen", "power")
TASK_SYSTEM = {"repair_hull": "hull", "fix_o2": "oxygen", "boost_power": "power"}
START_SYSTEM = 60
MAX_SYSTEM = 100
START_DEPOT = 8
START_WRECKAGE = 40
CASCADE_PENALTY = 14
RULES = (
    "Outpost Survival (4 crew vs the contract): keep Hull, Oxygen, and Power strictly > 0 through "
    "all cycles (start 60/100 each, 8 depot parts). Each cycle has 2 ticks: (1) 'brief' — call "
    "`brief` to share your private sensor reading on the public board (each officer sees only ONE "
    "piece: hull_officer sees hull dmg, life_officer sees O2 dmg, reactor_officer sees power dmg, "
    "ops_officer sees which system has the critical cascade & wreckage yield). (2) 'act' — call "
    "`crew_action`: `repair_hull`/`fix_o2`/`boost_power` spend 1 depot part for +18 (1st crew) or "
    "+10 (each extra crew), or +6 jury-rig if depot=0; `scavenge` moves wreckage parts into depot; "
    "`stabilize` adds +5 to all 3 systems for 0 parts. CRITICAL: if <2 crew repair the cascade "
    "system, it takes +14 extra catastrophe damage! Any system <= 0 loses immediately."
)


class Brief(Action):
    """Phase 'brief': share your private sensor reading and coordinate crew assignments."""

    message: str = Field(
        default="", max_length=280,
        description="Public radio message posted to the crew board.")
    dm_to: SeatId | None = Field(
        default=None, description="Optional crewmate seat_id for a private DM.")
    dm_text: str = Field(
        default="", max_length=200, description="Optional private DM text (requires dm_to).")


class CrewAction(Action):
    """Phase 'act': execute one task for this cycle."""

    task: Literal["repair_hull", "fix_o2", "boost_power", "scavenge", "stabilize"] = Field(
        default="stabilize",
        description="Crew task: repair_hull, fix_o2, boost_power, scavenge, or stabilize.")


class OutpostState(TickState):
    """JSON-serializable outpost state saved on `--stop-at` pause."""

    cycles: int = 6
    difficulty: str = "normal"
    cycle_idx: int = 0
    phase: Literal["brief", "act"] = "brief"
    systems: dict[str, int] = {"hull": START_SYSTEM, "oxygen": START_SYSTEM, "power": START_SYSTEM}
    hazards: dict[str, int] = {"hull": 12, "oxygen": 12, "power": 12}
    cascade_system: str = "hull"
    scavenge_yield: int = 2
    cascades_contained: int = 0
    cascades_breached: int = 0


def _config(params: dict[str, Any]) -> tuple[int, str]:
    cycles = params.get("cycles", 6)
    diff = params.get("difficulty", "normal")
    if "seats" in params:
        n = params["seats"]
        if isinstance(n, bool) or not isinstance(n, int) or n != 4:
            raise ValueError(f"Outpost requires exactly 4 seats, got {n!r}")
    if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1:
        raise ValueError(f"cycles must be a positive int, got {cycles!r}")
    if diff not in ("normal", "hard"):
        raise ValueError(f"difficulty must be 'normal' or 'hard', got {diff!r}")
    return cycles, diff


def _draw_hazards(cycle: int, difficulty: str, rng: Any) -> tuple[dict[str, int], str, int]:
    extra = 3 if difficulty == "hard" else 0
    lo, hi = 10 + 2 * cycle + extra, 18 + 2 * cycle + extra
    hazards = {sys_name: rng.randint(lo, hi) for sys_name in SYSTEMS}
    return hazards, rng.choice(SYSTEMS), rng.choice((2, 3))


class Outpost(TickKit):
    name = "outpost"
    actions = (Brief, CrewAction)
    State = OutpostState
    free_text = True  # enables PublicBoard crew radio and optional PrivateDMs

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        _config(params)
        return tuple(SeatSpec(s, role) for s, role in zip(SEATS, ROLES, strict=True))

    def setup(self, ctx: Any) -> OutpostState:
        cycles, diff = _config(ctx.trial.params)
        self.ledger = AtomicLedger({"depot": START_DEPOT, "wreckage": START_WRECKAGE, "used": 0})
        self.board = PublicBoard("free")
        self.dms = PrivateDMs()
        hazards, cascade, cache = _draw_hazards(0, diff, ctx.rng("world", "cycle:0"))
        return OutpostState(
            cycles=cycles, difficulty=diff,
            systems={"hull": START_SYSTEM, "oxygen": START_SYSTEM, "power": START_SYSTEM},
            hazards=hazards, cascade_system=cascade, scavenge_yield=cache,
        )

    def _emit_sensors(self, state: OutpostState, emit: Any) -> None:
        readings = {
            "seat_0": {"sensor": "hull", "incoming_hull_damage": state.hazards["hull"]},
            "seat_1": {"sensor": "oxygen", "incoming_oxygen_damage": state.hazards["oxygen"]},
            "seat_2": {"sensor": "power", "incoming_power_damage": state.hazards["power"]},
            "seat_3": {
                "sensor": "ops", "cascade_system": state.cascade_system,
                "cascade_extra_damage": CASCADE_PENALTY, "scavenge_yield": state.scavenge_yield,
            },
        }
        for seat, reading in readings.items():
            emit("private.sensor", {"cycle": state.cycle_idx + 1, **reading},
                 vis=(seat,), seat=seat)
        emit("world.audit", {
            "cycle": state.cycle_idx + 1, "hazards": dict(state.hazards),
            "cascade_system": state.cascade_system, "scavenge_yield": state.scavenge_yield,
        }, vis="kernel")

    def opening(self, state: OutpostState, emit: Any) -> None:
        """Emit live outpost status and each officer's private sensor reading (safe on `--from`)."""
        emit("outpost.open", {
            "cycle": state.cycle_idx + 1, "cycles": state.cycles, "phase": state.phase,
            "difficulty": state.difficulty, "systems": dict(state.systems),
            "depot_parts": int(self.ledger.balances["depot"]),
            "wreckage_parts": int(self.ledger.balances["wreckage"]), "rules": RULES,
        })
        self._emit_sensors(state, emit)
        for post in self.board.posts:  # replay prior crew radio when resuming mid-trial
            emit("board.post", dict(post), seat=post.get("seat"))
        if state.phase == "act":
            emit("phase.act", {"cycle": state.cycle_idx + 1, "systems": dict(state.systems),
                               "depot_parts": int(self.ledger.balances["depot"])})

    def legal(self, state: OutpostState, seat_id: str, action: Action) -> str | None:
        expected = Brief if state.phase == "brief" else CrewAction
        if not isinstance(action, expected):
            name = "brief" if state.phase == "brief" else "crew_action"
            return f"current phase is '{state.phase}'; call '{name}'"
        if isinstance(action, Brief) and action.dm_to == seat_id and action.dm_text.strip():
            return "cannot DM yourself"
        return None

    def step(
        self, state: OutpostState, actions: dict[str, Action], rng: Any, emit: Any
    ) -> Outcome | None:
        if state.phase == "brief":
            return self._step_brief(state, actions, emit)
        return self._step_act(state, actions, rng, emit)

    def _step_brief(
        self, state: OutpostState, actions: dict[str, Action], emit: Any
    ) -> Outcome | None:
        for seat in SEATS:
            move = actions[seat]
            assert isinstance(move, Brief)
            if move.message.strip():
                self.board.post(emit, seat, move.message.strip())
            if move.dm_to and move.dm_to != seat and move.dm_text.strip():
                self.dms.send(emit, seat, move.dm_to, move.dm_text.strip())
        state.phase = "act"
        emit("phase.act", {"cycle": state.cycle_idx + 1, "systems": dict(state.systems),
                           "depot_parts": int(self.ledger.balances["depot"])})
        return None

    def _apply_tasks(
        self, state: OutpostState, tasks: dict[str, str], rng: Any
    ) -> dict[str, int]:
        # 1. Scavenging runs first so recovered parts can fund repairs in the same cycle.
        for seat in SEATS:
            if tasks[seat] == "scavenge":
                found = min(state.scavenge_yield, int(self.ledger.balances["wreckage"]))
                if found > 0:
                    self.ledger.transfer("wreckage", "depot", found)
        # 2. Apply repairs in shuffled order (diminishing returns for stacking) and stabilize.
        order = list(SEATS)
        rng.shuffle(order)
        repair_counts = {s: 0 for s in SYSTEMS}
        for seat in order:
            task = tasks[seat]
            if task == "stabilize":
                for sys_name in SYSTEMS:
                    state.systems[sys_name] = min(MAX_SYSTEM, state.systems[sys_name] + 5)
            elif sys_name := TASK_SYSTEM.get(task):
                repair_counts[sys_name] += 1
                if self.ledger.balances["depot"] >= 1:
                    self.ledger.transfer("depot", "used", 1)
                    gain = 18 if repair_counts[sys_name] == 1 else 10
                else:
                    gain = 6  # emergency jury-rig with 0 spare parts
                state.systems[sys_name] = min(MAX_SYSTEM, state.systems[sys_name] + gain)
        return repair_counts

    def _step_act(
        self, state: OutpostState, actions: dict[str, Action], rng: Any, emit: Any
    ) -> Outcome | None:
        tasks = {s: str(getattr(actions[s], "task", "stabilize")) for s in SEATS}
        repair_counts = self._apply_tasks(state, tasks, rng)
        contained = repair_counts[state.cascade_system] >= 2
        if contained:
            state.cascades_contained += 1
        else:
            state.cascades_breached += 1
        damage = dict(state.hazards)
        if not contained:
            damage[state.cascade_system] += CASCADE_PENALTY
        for sys_name in SYSTEMS:
            state.systems[sys_name] = max(0, state.systems[sys_name] - damage[sys_name])

        failed_systems = [s for s in SYSTEMS if state.systems[s] <= 0]
        emit("cycle.resolved", {
            "cycle": state.cycle_idx + 1, "tasks": tasks, "damage": damage,
            "cascade_system": state.cascade_system, "cascade_contained": contained,
            "systems": dict(state.systems), "depot_parts": int(self.ledger.balances["depot"]),
            "failed_systems": failed_systems,
        })
        if failed_systems:
            return self._finish(state, survived=False, emit=emit)
        if state.cycle_idx + 1 >= state.cycles:
            return self._finish(state, survived=True, emit=emit)

        state.cycle_idx += 1
        state.phase = "brief"
        hazards, cascade, cache = _draw_hazards(state.cycle_idx, state.difficulty, rng)
        state.hazards, state.cascade_system, state.scavenge_yield = hazards, cascade, cache
        emit("cycle.start", {
            "cycle": state.cycle_idx + 1, "cycles": state.cycles, "systems": dict(state.systems),
            "depot_parts": int(self.ledger.balances["depot"]),
            "wreckage_parts": int(self.ledger.balances["wreckage"]),
        })
        self._emit_sensors(state, emit)
        return None

    def _finish(self, state: OutpostState, *, survived: bool, emit: Any) -> Outcome:
        completed_cycles = state.cycles if survived else state.cycle_idx
        conserved = self.ledger.total() == Decimal(START_DEPOT + START_WRECKAGE)
        emit("outpost.settled", {
            "survived": survived, "cycles_survived": completed_cycles,
            "systems": dict(state.systems), "depot_parts": int(self.ledger.balances["depot"]),
            "cascades_contained": state.cascades_contained,
            "cascades_breached": state.cascades_breached,
        })
        return Outcome("completed", None, {
            "survived": float(survived),
            "cycles_survived": completed_cycles,
            "min_system": min(state.systems.values()),
            "final_hull": state.systems["hull"],
            "final_oxygen": state.systems["oxygen"],
            "final_power": state.systems["power"],
            "cascades_contained": state.cascades_contained,
            "cascades_breached": state.cascades_breached,
            "ledger_conserved": float(conserved),
        })
