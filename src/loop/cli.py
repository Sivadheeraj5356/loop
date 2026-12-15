"""`loop` command line: run contracts into `./jobs/<job>/<trial>/` and inspect them by lens."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from loop import __version__
from loop.core import Event, Outcome, SeatRunner, SeatSpec, Trial, random_seat, redact, run_trial
from loop.store import (
    EVENTS_FILE,
    EventWriter,
    read_events,
    read_jsonl,
    read_result,
    run_with_retry,
    write_result,
)

JOBS = Path("jobs")
LIMITS = {"trial_timeout_sec": float, "max_turns": int}
ENV_METHODS = ("seats", "start", "action_specs", "act", "wait", "close")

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
    version: Annotated[bool, typer.Option("--version", "-V", callback=_version, is_eager=True,
                                          help="Show the version and exit.")] = False,
) -> None:
    del version  # handled eagerly by the callback


# ------------------------------------------------------------------- loop run


def _load_env_class(path: Path) -> type:
    """Import a contract file and return the one Environment class it defines."""
    spec = importlib.util.spec_from_file_location(f"loop_contract_{path.stem}", path)
    if spec is None or spec.loader is None or not path.is_file():
        raise _fail(f"cannot load contract file {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    found = [obj for obj in vars(module).values()
             if isinstance(obj, type) and obj.__module__ == module.__name__
             and all(callable(getattr(obj, m, None)) for m in ENV_METHODS)]
    if len(found) != 1:
        raise _fail(f"{path} must define exactly one Environment class, found {len(found)}")
    return found[0]


def _assign_policies(seats: list[SeatSpec], specs: list[str]) -> tuple[SeatSpec, ...]:
    """Expand `-s [N@]policy` flags, in order, onto the contract's seats."""
    policies: list[str] = []
    for spec in specs:
        match = re.fullmatch(r"(?:(\d+)@)?(.+)", spec)
        if match is None:
            raise _fail(f"bad seat spec {spec!r}; expected [N@]policy")
        policies += [match.group(2)] * int(match.group(1) or 1)
    if len(policies) != len(seats):
        raise _fail(f"contract has {len(seats)} seats but -s assigns {len(policies)}")
    return tuple(dataclasses.replace(s, policy=p) for s, p in zip(seats, policies, strict=True))


def _parse_limits(pairs: list[str]) -> dict[str, Any]:
    limits: dict[str, Any] = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        if key not in LIMITS or not value:
            raise _fail(f"bad --limit {pair!r}; expected one of {sorted(LIMITS)} as k=v")
        limits[key] = LIMITS[key](value)
    return limits


def _runner(policy: str, trial_dir: Path, limits: dict[str, Any]) -> SeatRunner:
    if policy == "policy:random":
        return random_seat
    from loop.llm import make_llm_seat  # lazy: pulls in httpx (and litellm on use)

    try:
        return make_llm_seat(policy, trial_dir=trial_dir, max_turns=limits.get("max_turns", 8))
    except ValueError as exc:
        raise _fail(f"unknown seat policy {policy!r}: {exc}") from exc


async def _run_one(env_cls: type, trial: Trial, trial_dir: Path, limits: dict[str, Any],
                   quiet: bool) -> Outcome:
    """Run one trial (with infra retry) and seal its directory."""

    async def attempt(directory: Path) -> Outcome:
        for seat in trial.seats:
            (directory / "seats" / seat.seat_id).mkdir(parents=True)
        runners = {s.seat_id: _runner(s.policy, directory, limits) for s in trial.seats}
        with EventWriter(directory / EVENTS_FILE) as writer:

            def sink(event: Event) -> None:
                writer.append(event)
                if not quiet and event.vis == "public":  # the live stream is public-lens only
                    data = json.dumps(event.data, sort_keys=True)
                    typer.echo(f"[{trial.trial_id}] {event.kind} {data}")

            return await run_trial(env_cls(), trial, runners, sink, trial_dir=directory)

    outcome = await run_with_retry(attempt, trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    write_result(trial_dir, outcome)
    return outcome


async def _run_job(env_cls: type, trials: list[Trial], job_dir: Path, limits: dict[str, Any],
                   n_concurrent: int, quiet: bool) -> list[Outcome]:
    gate = asyncio.Semaphore(n_concurrent)

    async def gated(trial: Trial) -> Outcome:
        async with gate:
            return await _run_one(env_cls, trial, job_dir / trial.trial_id, limits, quiet)

    return list(await asyncio.gather(*(gated(t) for t in trials)))


@app.command()
def run(
    path: Annotated[Path, typer.Argument(help="Contract file defining one Environment class.")],
    seat: Annotated[list[str], typer.Option("--seat", "-s", help="[N@]policy, in seat order: "
                    "policy:random | anthropic/<m> | openai/<m> | litellm/<m>.")],
    n: Annotated[int, typer.Option("-n", min=1, help="Number of trials.")] = 1,
    n_concurrent: Annotated[int, typer.Option(min=1, help="Trials run at once.")] = 1,
    seed: Annotated[int, typer.Option(help="Base seed; trial i uses seed+i.")] = 0,
    limit: Annotated[list[str] | None, typer.Option(
        help="k=v; keys: trial_timeout_sec, max_turns.")] = None,
    quiet: Annotated[bool, typer.Option("--quiet", help="No live event stream.")] = False,
    plan_only: Annotated[bool, typer.Option("--plan-only", help="Print the plan; run nothing."
                                            )] = False,
) -> None:
    """Run a contract and write one sealed trial directory per trial."""
    env_cls = _load_env_class(path)
    limits = _parse_limits(limit or [])
    seats = _assign_policies(list(env_cls().seats()), seat)
    timeout = {k: limits[k] for k in ("trial_timeout_sec",) if k in limits}
    trials = [Trial(f"trial-{i:03d}", seed + i, seats, **timeout) for i in range(n)]
    name = getattr(env_cls, "name", env_cls.__name__)
    job_dir = JOBS / f"{datetime.now(UTC):%Y%m%d-%H%M%S-%f}-{name}"
    if plan_only:
        plan = {"job": job_dir.name, "trials": [t.trial_id for t in trials],
                "seeds": [t.seed for t in trials], "limits": limits,
                "seats": {s.seat_id: s.policy for s in seats}}
        typer.echo(json.dumps(plan, indent=2))
        return
    for seat_spec in seats:  # fail on an unknown policy before any trial starts
        _runner(seat_spec.policy, job_dir, limits)
    outcomes = asyncio.run(_run_job(env_cls, trials, job_dir, limits, n_concurrent, quiet))
    if not quiet:
        for trial, outcome in zip(trials, outcomes, strict=True):
            fault = f" fault={outcome.fault}" if outcome.fault else ""
            typer.echo(f"{trial.trial_id}: {outcome.status}{fault} {outcome.reason}".rstrip())
        typer.echo(f"Next: loop inspect {job_dir.name} --lens public")
    if any(o.status == "error" for o in outcomes):
        raise typer.Exit(1)


# --------------------------------------------------------------- loop inspect


def _job_dir(job: str) -> Path:
    if job == "latest":
        names = sorted(p.name for p in JOBS.iterdir() if p.is_dir()) if JOBS.is_dir() else []
        if not names:
            raise _fail(f"no jobs under ./{JOBS}")
        job = names[-1]  # job names start with a UTC timestamp, so the last is the latest
    found = next((p for p in (JOBS / job, Path(job)) if p.is_dir()), None)
    if found is None:
        raise _fail(f"no such job: {job}")
    return found


def _trial_view(trial_dir: Path, lens: str) -> dict[str, Any]:
    """One trial as seen through `lens`. Seat call logs appear only to that seat or kernel."""
    events = read_events(trial_dir / EVENTS_FILE)
    if lens != "kernel":
        events = redact(events, lens)
    seat_dirs = sorted((trial_dir / "seats").glob("*/calls.jsonl"))
    calls = {p.parent.name: read_jsonl(p) for p in seat_dirs
             if lens in ("kernel", f"seat:{p.parent.name}")}
    result = read_result(trial_dir)
    return {"trial_id": trial_dir.name, "result": result and dataclasses.asdict(result),
            "events": [e.to_dict() for e in events], "calls": calls}


@app.command()
def inspect(
    job: Annotated[str, typer.Argument(help="Job name, job directory, or 'latest'.")],
    lens: Annotated[str, typer.Option(help="public | seat:<id> | kernel")] = "public",
    as_json: Annotated[bool, typer.Option("--json", help="Print one JSON object.")] = False,
) -> None:
    """Show a job's trials through a visibility lens."""
    job_dir = _job_dir(job)
    trial_dirs = sorted(p.parent for p in job_dir.glob(f"*/{EVENTS_FILE}"))
    try:
        trials = [_trial_view(d, lens) for d in trial_dirs]
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    if as_json:
        typer.echo(json.dumps({"job": job_dir.name, "lens": lens, "trials": trials}))
        return
    for trial in trials:
        result = trial["result"] or {"status": "unsealed"}
        typer.echo(f"{trial['trial_id']}: {result['status']} ({lens} lens)")
        for event in trial["events"]:
            data = json.dumps(event["data"], sort_keys=True)
            typer.echo(f"  {event['seq']:>4} {event['kind']} {data}")
        for seat_id, rows in trial["calls"].items():
            typer.echo(f"  {seat_id}: {len(rows)} model call(s) in seats/{seat_id}/calls.jsonl")


def main() -> None:
    app()
