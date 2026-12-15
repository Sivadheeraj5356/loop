"""On-disk trial state: append-only `events.jsonl`, atomically sealed `result.json`, retry log.

A trial directory without `result.json` is by definition unfinished: the seal is written
last, via a temp file and `os.replace`, so a crash can never leave a half-written result.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loop.core import Event, Outcome

EVENTS_FILE = "events.jsonl"
RESULT_FILE = "result.json"


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


class EventWriter:
    """Append events one flushed line at a time; a rejected event writes zero bytes."""

    def __init__(self, path: Path) -> None:
        self._file = open(path, "a", encoding="utf-8")  # noqa: SIM115 - closed by close()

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


def write_result(trial_dir: Path, outcome: Outcome) -> None:
    """Seal the trial. Always the last write into `trial_dir`."""
    text = _dumps(dataclasses.asdict(outcome))
    tmp = trial_dir / f"{RESULT_FILE}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, trial_dir / RESULT_FILE)
    finally:
        tmp.unlink(missing_ok=True)


def read_result(trial_dir: Path) -> Outcome | None:
    path = trial_dir / RESULT_FILE
    return Outcome(**json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None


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
            outcome = Outcome("error", "infra", f"{type(exc).__name__}: {exc}")
        if outcome.fault != "infra":
            return outcome
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        reason = " ".join(outcome.reason.split())
        trial_dir.parent.mkdir(parents=True, exist_ok=True)
        with open(trial_dir.parent / "job.log", "a", encoding="utf-8") as log:
            log.write(f"{stamp} {trial_dir.name} attempt {n}/{max_attempts} infra: {reason}\n")
        if n < max_attempts:
            shutil.rmtree(trial_dir, ignore_errors=True)
    return outcome
