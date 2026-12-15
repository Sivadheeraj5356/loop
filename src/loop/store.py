"""On-disk state under `runs/<job_id>/`: `config.json`, `result.json` and `job.log` per job;
append-only `events.jsonl`, sealing `result.json` and `seats/<seat_id>/` per trial; plus the
read side: resolving a run directory and viewing a trial through a lens.

A trial directory without `result.json` is by definition unfinished: the seal is written
last, via a temp file and `os.replace`, so a crash can never leave a half-written result.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import re
import shutil
import tomllib
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loop.core import Event, Outcome, redact, scrub_tokens

EVENTS_FILE = "events.jsonl"
RESULT_FILE = "result.json"
STATE_FILE = "state.json"
_STATE_KEYS = ("contract", "params", "seed", "env_state")


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


class EventWriter:
    """Append events one flushed line at a time; a rejected event writes zero bytes."""

    def __init__(self, path: Path) -> None:
        self._file = open(path, "a", encoding="utf-8")

    def append(self, event: Event) -> None:
        line = _dumps(event.to_dict()) + "\n"  # serialize fully before touching the file
        self._file.write(line)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> EventWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read complete lines; a torn final line (no newline: killed mid-write) is dropped."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines.pop()
    return [json.loads(line) for line in lines]


def read_events(path: Path) -> list[Event]:
    try:
        return [Event.from_dict(row) for row in read_jsonl(path)]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path}: line is not a loop event ({exc})") from exc


def write_json(path: Path, obj: Any) -> None:
    """Write `obj` atomically: temp file in the same directory, fsync, `os.replace`."""
    text = _dumps(obj)  # serialize fully before touching the disk
    tmp = path.with_name(f"{path.name}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    with contextlib.suppress(OSError):  # make the rename durable where directories can fsync
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def write_result(trial_dir: Path, outcome: Outcome,
                 provenance: dict[str, Any] | None = None) -> None:
    """Seal the trial: its outcome, where it came from and the files it left behind.

    Always the last write into `trial_dir`, and only once nothing else is writing there.
    """
    artifacts = sorted(p.relative_to(trial_dir).as_posix() for p in trial_dir.rglob("*")
                       if p.is_file() and not p.name.startswith(RESULT_FILE))
    write_json(trial_dir / RESULT_FILE, {**dataclasses.asdict(outcome), "artifacts": artifacts,
                                         "provenance": provenance or {}})


def read_result(trial_dir: Path) -> Outcome | None:
    path = trial_dir / RESULT_FILE
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Outcome(raw["status"], raw["fault"], raw["metrics"], raw["reason"])


def find_run(runs: Path, target: str) -> Path:
    """Resolve a job name, job directory, trial directory or `latest` to that directory."""
    if target == "latest":  # job ids start with a UTC timestamp, so the last is the latest
        target = max((p.name for p in runs.glob("*") if p.is_dir()), default="")
    found = next((p for p in (runs / target, Path(target)) if target and p.is_dir()), None)
    if found is None:
        raise ValueError(f"no such job or trial under ./{runs}: {target or 'latest'}")
    return found.resolve()


def job_slug(name: str) -> str:
    """A contract name as one safe job-dir component (`a/b` -> `a-b`); the name itself is kept."""
    return re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")[:80] or "contract"


def trial_dirs(target: Path) -> tuple[str, list[Path]]:
    """(job id, trial dirs) for a job directory or a single trial directory."""
    target = Path(target).resolve()
    if (target / EVENTS_FILE).is_file() or (
            (target / RESULT_FILE).is_file() and not (target / "config.json").is_file()):
        return target.parent.name, [target]
    found = {p.parent for p in target.glob(f"*/{EVENTS_FILE}")} | {
        p.parent for p in target.glob(f"*/{RESULT_FILE}")}
    return target.name, sorted(found)


def trial_view(trial_dir: Path, lens: str) -> dict[str, Any]:
    """One trial as seen through `lens`. Seat call logs appear only to that seat or kernel,
    and only the kernel lens sees the raw log, the unprojected outcome and capability URLs."""
    events = read_events(trial_dir / EVENTS_FILE) if (trial_dir / EVENTS_FILE).is_file() else []
    if lens != "kernel":
        events = redact(events, lens)
    calls = {p.parent.name: read_jsonl(p) for p in sorted(trial_dir.glob("seats/*/calls.jsonl"))
             if lens in ("kernel", f"seat:{p.parent.name}")}
    result = read_result(trial_dir)
    if result is not None:
        result = dataclasses.asdict(result) if lens == "kernel" else result.public()
    view = {"trial_id": trial_dir.name, "result": result,
            "events": [e.to_dict() for e in events], "calls": calls}
    return view if lens == "kernel" else json.loads(scrub_tokens(json.dumps(view)))


def write_state(trial_dir: Path, *, contract: str, params: dict[str, Any], seed: int,
                env_state: dict[str, Any], boundary: dict[str, Any] | None = None) -> Path:
    """Write a paused trial's `state.json` atomically (`allow_nan=False`)."""
    if not isinstance(params, dict) or not isinstance(env_state, dict):
        raise ValueError("params and env_state must be JSON objects")
    payload: dict[str, Any] = {"contract": contract, "params": params, "seed": seed,
                               "env_state": env_state}
    if boundary is not None:
        payload["boundary"] = boundary
    path = Path(trial_dir) / STATE_FILE
    write_json(path, payload)
    return path


def _no_nan(token: str) -> Any:
    raise ValueError(f"non-JSON constant: {token}")


def read_state(path: Path) -> dict[str, Any]:
    """Load and validate `state.json` from a file path or a paused trial directory."""
    p = Path(path)
    target = p / STATE_FILE if p.is_dir() else p
    if not target.is_file():
        raise ValueError(f"state file not found: {target}")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"), parse_constant=_no_nan)
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid state file {target}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"state file must contain a JSON object: {target}")
    missing = [k for k in _STATE_KEYS if k not in raw]
    if missing:
        raise ValueError(f"state file missing keys {missing}: {target}")
    if (not isinstance(raw["contract"], str) or not isinstance(raw["params"], dict)
            or isinstance(raw["seed"], bool) or not isinstance(raw["seed"], int)
            or not isinstance(raw["env_state"], dict)):
        raise ValueError(f"state file has malformed fields: {target}")
    return raw


def read_contract_params(path: Path) -> dict[str, Any]:
    """Top-level `[params]` of the `contract.toml` beside a dir / `contract.py` contract, or {}."""
    path = Path(path)
    toml = path / "contract.toml" if path.is_dir() else path.with_name("contract.toml")
    if not (path.is_dir() or path.name == "contract.py") or not toml.is_file():
        return {}  # a lone `.py` contract never reads a neighbour's contract.toml
    try:
        data = tomllib.loads(toml.read_text(encoding="utf-8"))
        secs = sec if isinstance(sec := data.get("contract"), list) else [sec]
        if any(isinstance(x, dict) and "params" in x for x in secs):
            raise ValueError("put [params] at top level of contract.toml, not [contract.params]")
        if not isinstance(params := data.get("params", {}), dict):
            raise ValueError("[params] must be a table")
        _dumps(params)  # strict JSON, like state.json: no nan/inf, no TOML dates
    except (OSError, RecursionError, TypeError, ValueError) as exc:
        raise ValueError(f"{toml}: {exc}") from exc
    return params


def write_job_result(job_dir: Path, outcomes: dict[str, Outcome]) -> None:
    """Seal the job: status counts and each trial's status and fault, by trial id."""
    counts: dict[str, int] = {}
    for outcome in outcomes.values():
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
    log_line(job_dir, f"job end: {counts}")
    write_json(job_dir / RESULT_FILE, {
        "job_id": job_dir.name, "counts": counts,
        "trials": {t: {"status": o.status, "fault": o.fault} for t, o in outcomes.items()}})


def log_line(job_dir: Path, text: str) -> None:
    """Append one timestamped line to the job's `job.log`."""
    job_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with open(job_dir / "job.log", "a", encoding="utf-8") as log:
        log.write(f"{stamp} {' '.join(text.split())}\n")


async def run_with_retry(attempt: Callable[[Path], Awaitable[Outcome]], trial_dir: Path, *,
                         max_attempts: int = 2) -> Outcome:
    """Run `attempt(trial_dir)`, rerunning from a wiped directory after infra failures.

    A raised exception or a `fault="infra"` outcome is an infra failure; each one is logged
    as a line in the job's `job.log`. The last attempt's directory is kept as evidence.
    """
    for n in range(1, max_attempts + 1):
        try:
            outcome = await attempt(trial_dir)
        except Exception as exc:
            outcome = Outcome("error", "infra", reason=f"{type(exc).__name__}: {exc}")
        if outcome.fault != "infra":
            return outcome
        log_line(trial_dir.parent,
                 f"{trial_dir.name} attempt {n}/{max_attempts} infra: {outcome.reason}")
        if n < max_attempts:
            shutil.rmtree(trial_dir, ignore_errors=True)
    return outcome
