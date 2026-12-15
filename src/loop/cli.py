"""`loop` command line: run contracts into `./runs/<job_id>/<trial_id>/`, inspect them by lens."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib
import importlib.util
import json
import os
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from loop import __version__
from loop.core import Event, Outcome, SeatRunner, Trial, random_seat, redact, run_trial
from loop.store import (
    EVENTS_FILE,
    EventWriter,
    log_line,
    read_events,
    read_jsonl,
    read_result,
    read_state,
    run_with_retry,
    write_json,
    write_result,
    write_state,
)

RUNS = Path("runs")
LIMITS = {"trial_timeout_sec": float, "connect_timeout_sec": float, "max_turns": int}
ENV_METHODS = ("seats", "start", "action_specs", "awaiting", "act", "wait", "close")

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Run and inspect multi-agent economic contracts.")


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(2)


def _version(show: bool) -> None:
    if show:
        typer.echo(f"loop {__version__} (package: loops-cli)")
        raise typer.Exit()


@app.callback()
def _root(
    _version: Annotated[bool, typer.Option("--version", "-V", callback=_version, is_eager=True,
                                           help="Show the version and exit.")] = False,
) -> None:
    """Options handled eagerly by their callbacks."""


def _load_env_class(path: Path) -> type:
    """Import a contract file and return the one Environment class it defines."""
    if not path.is_file():
        raise _fail(f"cannot load contract file {path}")
    spec = importlib.util.spec_from_file_location(f"loop_contract_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise _fail(f"cannot load contract file {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # @dataclass and Pydantic resolve annotations through it
    spec.loader.exec_module(module)
    found = [obj for obj in vars(module).values()
             if isinstance(obj, type) and obj.__module__ == module.__name__
             and all(callable(getattr(obj, m, None)) for m in ENV_METHODS)]
    if len(found) != 1:
        raise _fail(f"{path} must define exactly one Environment class, found {len(found)}")
    return found[0]


def _bind_seats(seat_ids: list[str], flags: list[str]) -> tuple[tuple[str, str], ...]:
    """Expand `-s [N@]AGENT` flags, in order, onto the contract's seats as `Trial.seats`."""
    agents: list[str] = []
    for flag in flags:
        count, agent = re.fullmatch(r"(?:(\d+)[@=])?(.*)", flag).groups()
        if not agent:
            raise _fail(f"bad seat flag {flag!r}; expected [N@]AGENT")
        for prefix in ("py=", "exec=", "harbor="):
            if agent.startswith(prefix):
                agent = f"{prefix[:-1]}:{agent[len(prefix):]}"
                break
        agents += [agent] * int(count or 1)
    if len(agents) != len(seat_ids):
        raise _fail(f"contract has {len(seat_ids)} seats but -s assigns {len(agents)}")
    return tuple(zip(seat_ids, agents, strict=True))


def _parse_limits(pairs: list[str]) -> dict[str, Any]:
    limits: dict[str, Any] = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        if key not in LIMITS or not value:
            raise _fail(f"bad --limit {pair!r}; expected one of {sorted(LIMITS)} as k=v")
        limits[key] = LIMITS[key](value)
    return limits


def _parse_harbor(spec: str) -> tuple[str, str, str | None]:
    """Parse `harbor:<agent>[@<env>][=<model>]` into `(agent, env, model)`."""
    head, _, model = spec[7:].partition("=")
    agent, _, env = head.partition("@")
    if not agent:
        raise ValueError(f"bad harbor seat {spec!r}; expected harbor:<agent>[@<env>][=<model>]")
    return agent, env or "docker", model or None


def _runner(agent: str, trial_dir: Path, limits: dict[str, Any], *, bridge: Any = None,
            free_text: bool = False, unsafe_host_seats: bool = False) -> SeatRunner:
    """Resolve a seat: `policy:random`, `py:<mod>:<fn>`, `exec:<path>`, `harbor:...` or LLM."""
    if agent == "policy:random":
        return random_seat
    try:
        if agent.startswith("py:"):
            module, _, attr = agent[3:].partition(":")
            if os.getcwd() not in sys.path:
                sys.path.insert(0, os.getcwd())  # like `python -m`: local seat modules import
            return getattr(importlib.import_module(module), attr)
        if agent.startswith("exec:"):
            from loop.harbor import make_exec_seat

            return make_exec_seat(bridge, [agent[5:]], trial_dir=trial_dir,
                                  free_text_contract=free_text,
                                  unsafe_host_seats=unsafe_host_seats)
        if agent.startswith("harbor:"):
            from loop.harbor import make_harbor_seat

            h_agent, h_env, model = _parse_harbor(agent)
            return make_harbor_seat(bridge, agent=h_agent, env=h_env, model=model,
                                    trial_dir=trial_dir)
        from loop.llm import make_llm_seat  # lazy: pulls in httpx (and litellm on use)

        return make_llm_seat(agent, trial_dir=trial_dir, max_turns=limits.get("max_turns", 8))
    except (ImportError, AttributeError, ValueError, TypeError) as exc:
        raise _fail(f"unknown seat agent {agent!r}: {exc}") from exc


def _parse_stop_at(raw: str | None) -> tuple[str, Any] | None:
    if raw is None:
        return None
    label, sep, val = raw.partition("=")
    if not sep or not label or not val:
        raise _fail(f"bad --stop-at {raw!r}; expected label=value")
    try:
        return label, json.loads(val)
    except ValueError:
        return label, val


def _plan_trials(env_cls: type, seat_flags: list[str], n: int, seed: int | None,
                 from_state: Path | None) -> tuple[str, list[Trial], dict[str, Any] | None]:
    name, params, initial = getattr(env_cls, "name", env_cls.__name__), {}, None
    from_ref = None
    if from_state is not None:
        try:
            saved = read_state(from_state)
        except ValueError as exc:
            raise _fail(str(exc)) from exc
        if saved["contract"] != name:
            raise _fail(f"state contract {saved['contract']!r} does not match {name!r}")
        params, initial, from_ref = saved["params"], saved["env_state"], str(from_state)
        base_seed = saved["seed"] if seed is None else seed
    else:
        base_seed = 0 if seed is None else seed
    try:
        seats = _bind_seats([s.seat_id for s in env_cls().seats(params)], seat_flags)
    except ValueError as exc:  # e.g. a seat_id that is not a safe path component
        raise _fail(str(exc)) from exc
    trials = [Trial(f"trial-{i:03d}", name, params,
                    base_seed if from_ref is not None else base_seed + i,
                    "main" if (from_ref is None or n == 1) else f"g{i}",
                    seats, from_state=from_ref)
              for i in range(n)]
    return name, trials, initial


async def _run_one(env_cls: type, trial: Trial, trial_dir: Path, limits: dict[str, Any],
                   quiet: bool, unsafe_host_seats: bool,
                   stop_at: tuple[str, Any] | None = None,
                   initial_state: dict[str, Any] | None = None) -> Outcome:
    """Run one trial (with infra retry) and seal its directory."""
    clocks = {k: v for k, v in limits.items() if k != "max_turns"}
    free_text = bool(getattr(env_cls, "free_text", False))
    needs_mcp = any(a.startswith(("exec:", "harbor:")) for _, a in trial.seats)
    has_harbor = any(a.startswith("harbor:") for _, a in trial.seats)
    if has_harbor:
        clocks.setdefault("connect_timeout_sec", 300.0)
    boundary_meta = {"label": stop_at[0], "value": stop_at[1]} if stop_at is not None else None

    async def play_with(directory: Path, bridge: Any) -> Outcome:
        for seat_id, _ in trial.seats:
            (directory / "seats" / seat_id).mkdir(parents=True)
        runners = {s: _runner(agent, directory, limits, bridge=bridge, free_text=free_text,
                              unsafe_host_seats=unsafe_host_seats)
                   for s, agent in trial.seats}
        with EventWriter(directory / EVENTS_FILE) as writer:

            def sink(event: Event) -> None:
                writer.append(event)
                if not quiet and event.vis == "public":  # the live stream is public-lens only
                    data = json.dumps(event.data, sort_keys=True)
                    typer.echo(f"[{trial.trial_id}] {event.kind} {data}")

            def on_pause(state: dict[str, Any]) -> None:
                write_state(directory, contract=trial.contract, params=trial.params,
                            seed=trial.seed, env_state=state, boundary=boundary_meta)

            return await run_trial(env_cls(), trial, runners, sink, stop_at=stop_at,
                                   initial_state=initial_state, on_pause=on_pause, **clocks)

    async def attempt(directory: Path) -> Outcome:
        if not needs_mcp:
            return await play_with(directory, None)
        from loop.mcp import MCPBridge

        host = os.environ.get("LOOP_MCP_HOST", "0.0.0.0" if has_harbor else "127.0.0.1")
        async with MCPBridge(host=host) as bridge:
            return await play_with(directory, bridge)

    outcome = await run_with_retry(attempt, trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    write_result(trial_dir, outcome, {"loop_version": __version__,
                                      "trial": dataclasses.asdict(trial)})
    return outcome


async def _run_job(env_cls: type, trials: list[Trial], job_dir: Path, limits: dict[str, Any],
                   n_concurrent: int, quiet: bool, unsafe_host_seats: bool,
                   stop_at: tuple[str, Any] | None = None,
                   initial_state: dict[str, Any] | None = None) -> list[Outcome]:
    gate = asyncio.Semaphore(n_concurrent)

    async def gated(trial: Trial) -> Outcome:
        async with gate:
            return await _run_one(env_cls, trial, job_dir / trial.trial_id, limits, quiet,
                                  unsafe_host_seats, stop_at, initial_state)

    return list(await asyncio.gather(*(gated(t) for t in trials)))


@app.command()
def run(
    path: Annotated[Path, typer.Argument(help="Contract file defining one Environment class.")],
    seat: Annotated[list[str], typer.Option(
        "--seat", "-s",
        help="[N@]AGENT, in seat order: policy:random | py=<mod>:<fn> | exec:<path> | "
             "harbor:<agent>[@<env>][=<model>] | anthropic/<m> | openai/<m> | litellm/<m>.",
    )],
    n: Annotated[int, typer.Option("-n", min=1, help="Number of trials.")] = 1,
    n_concurrent: Annotated[int, typer.Option(min=1, help="Trials run at once.")] = 1,
    seed: Annotated[int | None, typer.Option(
        help="Base seed; inherits saved seed with --from, else 0.")] = None,
    stop_at: Annotated[str | None, typer.Option(
        "--stop-at", help="Pause at boundary label=value and write state.json.")] = None,
    from_state: Annotated[Path | None, typer.Option(
        "--from", help="Resume or branch from a paused trial dir or state.json.")] = None,
    limit: Annotated[list[str] | None, typer.Option(
        help="k=v; keys: trial_timeout_sec, connect_timeout_sec, max_turns.")] = None,
    unsafe_host_seats: Annotated[bool, typer.Option(
        "--unsafe-host-seats",
        help="Allow unsandboxed exec: seats on contracts with free-text comms.")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", help="No live event stream.")] = False,
    plan_only: Annotated[bool, typer.Option("--plan-only", help="Print the plan; run nothing."
                                            )] = False,
) -> None:
    """Run a contract into `./runs/<job_id>/`, one sealed trial directory per trial."""
    env_cls = _load_env_class(path)
    limits, parsed_stop = _parse_limits(limit or []), _parse_stop_at(stop_at)
    name, trials, initial_state = _plan_trials(env_cls, seat, n, seed, from_state)
    free_text = bool(getattr(env_cls, "free_text", False))
    job_dir = RUNS / f"{datetime.now(UTC):%Y%m%d-%H%M%S-%f}-{name}"
    config = {"job_id": job_dir.name, "loop_version": __version__, "limits": limits,
              "contract": {"name": name, "path": str(path)}, "n_concurrent": n_concurrent,
              "trials": [dataclasses.asdict(t) for t in trials]}
    if plan_only:
        typer.echo(json.dumps(config, indent=2))
        return
    for agent in {agent for _, agent in trials[0].seats}:  # fail up front on bad bindings
        _runner(agent, job_dir, limits, free_text=free_text, unsafe_host_seats=unsafe_host_seats)
    job_dir.mkdir(parents=True)
    write_json(job_dir / "config.json", config)
    log_line(job_dir, f"job start: {n} trial(s) of {name}")
    outcomes = asyncio.run(_run_job(env_cls, trials, job_dir, limits, n_concurrent, quiet,
                                    unsafe_host_seats, parsed_stop, initial_state))
    counts = dict(Counter(o.status for o in outcomes))
    log_line(job_dir, f"job end: {counts}")
    write_json(job_dir / "result.json", {
        "job_id": job_dir.name, "counts": counts,
        "trials": {t.trial_id: {"status": o.status, "fault": o.fault}
                   for t, o in zip(trials, outcomes, strict=True)}})
    if not quiet:
        for trial, outcome in zip(trials, outcomes, strict=True):
            fault = f" fault={outcome.fault}" if outcome.fault else ""
            reason = outcome.public()["reason"]  # raw error text stays in result.json
            typer.echo(f"{trial.trial_id}: {outcome.status}{fault} {reason}".rstrip())
        typer.echo(f"Next: loop inspect {job_dir.name} --lens public")
    if any(o.status == "error" for o in outcomes):
        raise typer.Exit(1)


def _trial_dirs(target: str) -> tuple[str, list[Path]]:
    """Resolve a job name, job directory, trial directory or `latest` to (job, trial dirs)."""
    if target == "latest":  # job ids start with a UTC timestamp, so the last is the latest
        target = max((p.name for p in RUNS.glob("*") if p.is_dir()), default="")
    found = next((p for p in (RUNS / target, Path(target)) if target and p.is_dir()), None)
    if found is None:
        raise _fail(f"no such job or trial under ./{RUNS}: {target or 'latest'}")
    if (found / EVENTS_FILE).exists():
        return found.resolve().parent.name, [found]
    return found.resolve().name, sorted(p.parent for p in found.glob(f"*/{EVENTS_FILE}"))


def _trial_view(trial_dir: Path, lens: str) -> dict[str, Any]:
    """One trial as seen through `lens`. Seat call logs appear only to that seat or kernel,
    and only the kernel lens sees the unprojected outcome."""
    events = read_events(trial_dir / EVENTS_FILE)
    if lens != "kernel":
        events = redact(events, lens)
    seat_dirs = sorted((trial_dir / "seats").glob("*/calls.jsonl"))
    calls = {p.parent.name: read_jsonl(p) for p in seat_dirs
             if lens in ("kernel", f"seat:{p.parent.name}")}
    result = read_result(trial_dir)
    if result is not None:
        result = dataclasses.asdict(result) if lens == "kernel" else result.public()
    return {"trial_id": trial_dir.name, "result": result,
            "events": [e.to_dict() for e in events], "calls": calls}


@app.command()
def inspect(
    target: Annotated[str, typer.Argument(help="Job id, job or trial directory, or 'latest'.")],
    lens: Annotated[str, typer.Option(help="public | seat:<id> | kernel")] = "public",
    as_json: Annotated[bool, typer.Option("--json", help="Print one JSON object.")] = False,
) -> None:
    """Show a job's trials (or one trial) through a visibility lens."""
    job, trial_dirs = _trial_dirs(target)
    try:
        trials = [_trial_view(d, lens) for d in trial_dirs]
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    if as_json:
        typer.echo(json.dumps({"job": job, "lens": lens, "trials": trials}))
        return
    for trial in trials:
        result = trial["result"] or {"status": "unsealed"}
        typer.echo(f"{trial['trial_id']}: {result['status']} ({lens} lens)")
        for event in trial["events"]:
            data = json.dumps(event["data"], sort_keys=True)
            typer.echo(f"  {event['seq']:>4} {event['kind']} {data}")
        for seat_id, rows in trial["calls"].items():
            typer.echo(f"  {seat_id}: {len(rows)} model call(s) in seats/{seat_id}/calls.jsonl")


@app.command()
def doctor(
    target: Annotated[str, typer.Argument(help="Subsystem to check ('harbor').")] = "harbor",
    no_l1: Annotated[bool, typer.Option("--no-l1", help="Skip the live L1 sandbox probe.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print one JSON object.")] = False,
) -> None:
    """Verify local prerequisites for running external seat harnesses."""
    if target != "harbor":
        raise _fail(f"unknown doctor target {target!r}; expected 'harbor'")
    from loop.harbor import doctor_harbor

    report = asyncio.run(doctor_harbor(l1=not no_l1))
    if as_json:
        typer.echo(json.dumps(report))
    else:
        for check in report["checks"]:
            mark = "ok" if check["ok"] else "FAIL"
            typer.echo(f"[{mark}] {check['name']}: {check['detail']}")
    if not report["ok"]:
        raise typer.Exit(1)


def main() -> None:
    app()
