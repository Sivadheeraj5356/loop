"""On-disk state under `runs/<job_id>/` (`config.json`, `result.json`, `job.log`; per trial
`events.jsonl`, `seats/<id>/` and the `result.json` seal) and its lens-scoped read side. The
seal is written last (temp file + `os.replace`): no `result.json` means unfinished."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.resources
import json
import math
import os
import re
import shutil
import tomllib
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loop.core import Event, InfraError, Outcome, redact, scrub_tokens

EVENTS_FILE = "events.jsonl"
RESULT_FILE = "result.json"
STATE_FILE = "state.json"
_STATE_KEYS = ("contract", "params", "seed", "env_state")
MAX_RETRY_AFTER_SEC = 60.0  # a longer `Retry-After` is cut to this


def _dumps(obj: Any, sort: bool = True) -> str:
    return json.dumps(obj, sort_keys=sort, allow_nan=False, separators=(",", ":"))


class EventWriter:
    """Append events one flushed line at a time; a rejected event writes zero bytes."""

    def __init__(self, path: Path) -> None:
        self._file = open(path, "ab", buffering=0)  # raw: a failed write leaves nothing buffered

    def append(self, event: Event) -> None:
        data = memoryview((_dumps(event.to_dict()) + "\n").encode())  # serialize first
        pos = self._file.seek(0, os.SEEK_END)
        try:
            while data:  # a raw write may be partial
                data = data[self._file.write(data):]
        except OSError:  # disk full etc.: never leave a torn line for the next event to follow
            with contextlib.suppress(OSError):
                self._file.truncate(pos)
            raise

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> EventWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read complete lines; a torn final line (no newline: killed mid-write) is dropped."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")[:-1]]


def read_events(path: Path) -> list[Event]:
    try:
        return [Event.from_dict(row) for row in read_jsonl(path)]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path}: line is not a loop event ({exc})") from exc


def write_json(path: Path, obj: Any, sort: bool = True) -> None:
    """Write `obj` atomically: temp file in the same directory, fsync, `os.replace`."""
    text = _dumps(obj, sort)  # serialize fully before touching the disk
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
    """Seal the trial (outcome, provenance, files left): its last write, metric order kept."""
    artifacts = sorted(p.relative_to(trial_dir).as_posix() for p in trial_dir.rglob("*")
                       if p.is_file() and not p.name.startswith(RESULT_FILE))
    write_json(trial_dir / RESULT_FILE, {**dataclasses.asdict(outcome), "artifacts": artifacts,
                                         "provenance": provenance or {}}, sort=False)


def read_result(trial_dir: Path) -> Outcome | None:
    if not (path := trial_dir / RESULT_FILE).exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Outcome(raw["status"], raw["fault"], raw["metrics"], raw["reason"])


def bundled_text(packaged: str, in_repo: str) -> str:
    """A file shipped in the wheel as `loop/<packaged>`, else from the source checkout."""
    res = importlib.resources.files("loop").joinpath(packaged)
    src = res if res.is_file() else Path(__file__).resolve().parents[2] / in_repo
    return src.read_text(encoding="utf-8")


def find_run(runs: Path, target: str) -> Path:
    """Resolve a job name, job directory, trial directory or `latest` to that directory."""
    if target == "latest":  # newest job by mtime (its own or a direct child's), then by name
        target = max(((max(c.stat().st_mtime_ns for c in (p, *p.iterdir())), p.name)
                      for p in runs.glob("*") if p.is_dir()), default=(0, ""))[1]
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
    logs = [p for p in sorted(trial_dir.glob("seats/*/*")) if not p.is_symlink()
            and lens in ("kernel", f"seat:{p.parent.name}")]  # a seat's logs: it or kernel only
    calls = {p.parent.name: read_jsonl(p) for p in logs if p.name == "calls.jsonl"}
    stdout = {p.parent.name: p.read_text(encoding="utf-8", errors="replace").splitlines()[-2000:]
              for p in logs if p.name == "stdout.log"}
    if (result := read_result(trial_dir)) is not None:
        result = dataclasses.asdict(result) if lens == "kernel" else result.public()
    real = {"reason": result["reason"]} if result and lens == "kernel" else {}  # end: public()
    view = {"trial_id": trial_dir.name, "result": result, "calls": calls, "stdout": stdout,
            "events": [e.to_dict() | ({"data": e.data | real} if e.kind == "trial.end" else {})
                       for e in events]}
    return view if lens == "kernel" else json.loads(scrub_tokens(json.dumps(view)))


def write_state(trial_dir: Path, *, contract: str, params: dict[str, Any], seed: int,
                env_state: dict[str, Any], boundary: dict[str, Any] | None = None) -> Path:
    """Write a paused trial's `state.json` atomically (`allow_nan=False`)."""
    if not isinstance(params, dict) or not isinstance(env_state, dict):
        raise ValueError("params and env_state must be JSON objects")
    payload = {"contract": contract, "params": params, "seed": seed, "env_state": env_state,
               **({} if boundary is None else {"boundary": boundary})}
    write_json(path := Path(trial_dir) / STATE_FILE, payload)
    return path


def no_nan(token: str) -> Any:
    """`json.loads(parse_constant=...)` hook: strict JSON, so NaN/Infinity are refused."""
    raise ValueError(f"non-JSON constant: {token}")


def read_state(path: Path) -> dict[str, Any]:
    """Load and validate `state.json` from a file path or a paused trial directory."""
    target = p / STATE_FILE if (p := Path(path)).is_dir() else p
    if not target.is_file():
        raise ValueError(f"state file not found: {target}")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"), parse_constant=no_nan)
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid state file {target}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"state file must contain a JSON object: {target}")
    if missing := [k for k in _STATE_KEYS if k not in raw]:
        raise ValueError(f"state file missing keys {missing}: {target}")
    name, params, seed, env_state = (raw[k] for k in _STATE_KEYS)
    if not (isinstance(name, str) and isinstance(params, dict) and type(seed) is int
            and isinstance(env_state, dict)):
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
    counts = dict(Counter(o.status for o in outcomes.values()))
    log_line(job_dir, f"job end: {counts}")
    write_json(job_dir / RESULT_FILE, {
        "job_id": job_dir.name, "counts": counts,
        "trials": {t: {"status": o.status, "fault": o.fault} for t, o in outcomes.items()}})


def log_line(job_dir: Path, text: str) -> None:
    """Append one timestamped line to the job's `job.log`."""
    job_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with open(job_dir / "job.log", "a", encoding="utf-8") as log:
        log.write(f"{stamp} {scrub_tokens(' '.join(text.split()))}\n")


def retry_delay(exc: Exception, attempt: int) -> float | None:
    """Seconds to wait before retrying a model call: None unless it is a network error, 408/429
    or 5xx; a sane `Retry-After` wins over 2**attempt, both capped at MAX_RETRY_AFTER_SEC."""
    import httpx  # lazy: only model seats (llm, rl) retry over HTTP

    resp = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(resp, "status_code", None) or 0
    if not isinstance(exc, httpx.TransportError) and status not in (408, 429) and status < 500:
        return None
    backoff = float(2**attempt)
    try:
        asked = float(resp.headers["retry-after"])
    except (AttributeError, KeyError, TypeError, ValueError):
        asked = backoff
    return min(asked if math.isfinite(asked) and asked >= 0 else backoff, MAX_RETRY_AFTER_SEC)


async def run_with_retry(attempt: Callable[[Path], Awaitable[Outcome]], trial_dir: Path, *,
                         max_attempts: int = 2) -> Outcome:
    """Run `attempt(trial_dir)`; only `InfraError`/`fault="infra"` reruns it from a wiped dir
    (logged to `job.log`), other exceptions are `env` errors. A dir non-empty beforehand is not
    ours: one attempt, never wiped. The last attempt's directory stays as evidence."""
    max_attempts = max_attempts if not any(trial_dir.glob("*")) else 1  # never wipe what we lack
    for n in range(1, max_attempts + 1):
        try:
            outcome = await attempt(trial_dir)
        except InfraError as exc:
            outcome = Outcome("error", "infra", reason=f"{type(exc).__name__}: {exc}")
        except Exception as exc:
            return Outcome("error", "env", reason=f"{type(exc).__name__}: {exc}")
        if outcome.fault != "infra":
            return outcome
        log_line(trial_dir.parent,
                 f"{trial_dir.name} attempt {n}/{max_attempts} infra: {outcome.reason}")
        if n < max_attempts:
            shutil.rmtree(trial_dir, ignore_errors=True)
    return outcome
