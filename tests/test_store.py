"""S1 red tests for `loop.store` — the exact contract the S1 author implements against.

API: `EventWriter(path)` context manager (`__enter__/__exit__`, `.append(event)`, `.close()`):
opens in append mode, writes one `json.dumps(e.to_dict(), sort_keys=True, allow_nan=False,
separators=(",", ":")) + "\\n"` line per event and flushes per line; NaN/Inf -> `ValueError`
and zero bytes written. `read_events(path) -> list[Event]` drops a torn final line without
"\\n" (kill -9 mid-write) but raises `ValueError` on a corrupt complete line.
`write_result(trial_dir, outcome)` seals `<trial_dir>/result.json` via temp file in the same
dir + `os.replace` LAST; `read_result(trial_dir) -> Outcome | None`.
`async run_with_retry(attempt, trial_dir, *, max_attempts=2) -> Outcome`: an attempt that
raises or returns `fault="infra"` is logged as one line to `<trial_dir>.parent/job.log`,
`shutil.rmtree(trial_dir)` wipes it, then a clean rerun; non-infra outcomes never retry.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

RED = pytest.mark.xfail(strict=True, reason="S1 red test")
FIXTURE = Path(__file__).parent / "fixtures" / "sealed_bid.events.jsonl"


def _fixture_events() -> list[Any]:
    from loop.core import Event

    return [Event.from_dict(json.loads(line)) for line in FIXTURE.read_text().splitlines()]


# ------------------------------------------------------------------ events.jsonl


@RED
def test_event_writer_reproduces_golden_bytes_exactly(tmp_path: Path) -> None:
    from loop.store import EventWriter

    path = tmp_path / "events.jsonl"
    with EventWriter(path) as w:
        for ev in _fixture_events():
            w.append(ev)
    assert path.read_bytes() == FIXTURE.read_bytes()


@RED
def test_event_writer_flushes_each_line_before_close(tmp_path: Path) -> None:
    from loop.store import EventWriter, read_events

    path = tmp_path / "events.jsonl"
    events = _fixture_events()
    w = EventWriter(path)
    try:
        w.append(events[0])
        w.append(events[1])
        assert read_events(path) == events[:2], "an un-closed writer must already be durable"
    finally:
        w.close()


@RED
def test_event_writer_is_append_only_across_reopen(tmp_path: Path) -> None:
    from loop.store import EventWriter, read_events

    path = tmp_path / "events.jsonl"
    events = _fixture_events()
    with EventWriter(path) as w:
        for ev in events[:4]:
            w.append(ev)
    first = path.read_bytes()
    with EventWriter(path) as w:
        for ev in events[4:]:
            w.append(ev)
    assert path.read_bytes().startswith(first), "reopen must never truncate"
    assert read_events(path) == events


@RED
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_event_writer_rejects_non_finite_floats_without_partial_write(
    tmp_path: Path, bad: float
) -> None:
    from loop.core import Event
    from loop.store import EventWriter, read_events

    path = tmp_path / "events.jsonl"
    good = Event(seq=0, kind="ok", data={"x": 1.5})
    with EventWriter(path) as w:
        w.append(good)
        before = path.read_bytes()
        with pytest.raises(ValueError):
            w.append(Event(seq=1, kind="metric", data={"nested": [{"v": bad}]}))
        assert path.read_bytes() == before
    assert b"NaN" not in path.read_bytes() and b"Infinity" not in path.read_bytes()
    assert read_events(path) == [good]


@RED
def test_read_events_roundtrips_vis_tuples_and_types(tmp_path: Path) -> None:
    from loop.store import EventWriter, read_events

    path = tmp_path / "events.jsonl"
    with EventWriter(path) as w:
        for ev in _fixture_events():
            w.append(ev)
    back = read_events(path)
    assert back == _fixture_events()
    assert back[2].vis == ("seat_0",) and back[1].vis == "kernel"


@RED
def test_read_events_drops_torn_tail_but_rejects_corrupt_middle(tmp_path: Path) -> None:
    from loop.store import read_events

    lines = FIXTURE.read_text().splitlines(keepends=True)
    torn = tmp_path / "torn.jsonl"
    torn.write_text("".join(lines[:3]) + lines[3][:17])  # kill -9 mid-write: no newline
    assert [e.seq for e in read_events(torn)] == [0, 1, 2]
    corrupt = tmp_path / "corrupt.jsonl"
    corrupt.write_text(lines[0] + '{"seq": 1, "kind": \n' + lines[2])
    with pytest.raises(ValueError):
        read_events(corrupt)


# ------------------------------------------------------------------- result.json


@RED
def test_write_result_seals_via_os_replace_last(tmp_path: Path, monkeypatch) -> None:
    from loop.core import Outcome
    from loop.store import read_result, write_result

    trial_dir = tmp_path / "trial-0"
    trial_dir.mkdir()
    calls: list[tuple[str, str]] = []
    real_replace = os.replace

    def spy(src: Any, dst: Any) -> None:
        assert not (trial_dir / "result.json").exists(), "result.json visible before replace"
        assert Path(src).parent == trial_dir, "temp file must live in the same directory"
        assert json.loads(Path(src).read_text())["status"] == "completed", "temp fully written"
        calls.append((str(src), str(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    out = Outcome("completed", metrics={"winner": "seat_0", "price": 65})
    write_result(trial_dir, out)
    assert [Path(d).name for _, d in calls] == ["result.json"]
    assert read_result(trial_dir) == out
    raw = (trial_dir / "result.json").read_text()
    assert json.loads(raw) == {
        "fault": None,
        "metrics": {"price": 65, "winner": "seat_0"},
        "reason": "",
        "status": "completed",
    }
    assert sorted(p.name for p in trial_dir.iterdir()) == ["result.json"], "temp left behind"


@RED
def test_write_result_interrupted_at_replace_leaves_no_result(tmp_path: Path, monkeypatch) -> None:
    from loop.core import Outcome
    from loop.store import read_result, write_result

    def die(src: Any, dst: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", die)
    with pytest.raises(KeyboardInterrupt):
        write_result(tmp_path, Outcome("completed"))
    assert not (tmp_path / "result.json").exists()
    assert read_result(tmp_path) is None


@RED
def test_write_result_rejects_nan_metrics_and_writes_nothing(tmp_path: Path) -> None:
    from loop.core import Outcome
    from loop.store import write_result

    with pytest.raises(ValueError):
        write_result(tmp_path, Outcome("completed", metrics={"score": float("nan")}))
    assert not (tmp_path / "result.json").exists()


@RED
def test_kill_9_before_seal_leaves_events_but_zero_result_json(tmp_path: Path) -> None:
    trial_dir = tmp_path / "trial-0"
    script = textwrap.dedent(
        f"""
        import json, sys, time
        from pathlib import Path
        from loop.core import Event
        from loop.store import EventWriter
        d = Path({str(trial_dir)!r}); d.mkdir()
        with EventWriter(d / "events.jsonl") as w:
            w.append(Event(seq=0, kind="trial.start", data={{}}))
            w.append(Event(seq=1, kind="tick", data={{"n": 1}}))
            print("ready", flush=True)
            time.sleep(60)
        """
    )
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "ready"
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=10)
    finally:
        proc.kill()
    from loop.store import read_events, read_result

    assert [e.kind for e in read_events(trial_dir / "events.jsonl")] == ["trial.start", "tick"]
    assert not (trial_dir / "result.json").exists()
    assert read_result(trial_dir) is None


# ------------------------------------------------------------------- infra retry


@RED
async def test_run_with_retry_logs_wipes_and_reruns_cleanly(tmp_path: Path) -> None:
    from loop.core import Outcome
    from loop.store import run_with_retry

    job_dir = tmp_path / "job"
    trial_dir, sibling = job_dir / "trial-0", job_dir / "trial-1"
    sibling.mkdir(parents=True)
    (sibling / "keep.txt").write_text("sibling")
    seen: list[list[str]] = []

    async def attempt(d: Path) -> Any:
        d.mkdir(parents=True, exist_ok=True)
        seen.append(sorted(p.name for p in d.iterdir()))
        (d / "events.jsonl").write_text('{"partial": true}\n')
        if len(seen) == 1:
            raise ConnectionResetError("docker daemon went away")
        return Outcome("completed", metrics={"attempt": len(seen)})

    out = await run_with_retry(attempt, trial_dir, max_attempts=2)
    assert out.status == "completed" and out.metrics == {"attempt": 2}
    assert seen == [[], []], "second attempt must start from a wiped trial dir"
    log = (job_dir / "job.log").read_text()
    assert len(log.splitlines()) == 1
    assert "trial-0" in log and "docker daemon went away" in log
    assert (sibling / "keep.txt").read_text() == "sibling", "rmtree must not touch siblings"


@RED
async def test_run_with_retry_retries_infra_fault_outcomes(tmp_path: Path) -> None:
    from loop.core import Outcome
    from loop.store import run_with_retry

    trial_dir = tmp_path / "trial-0"
    n = 0

    async def attempt(d: Path) -> Any:
        nonlocal n
        n += 1
        d.mkdir(parents=True, exist_ok=True)
        (d / f"junk{n}").touch()
        return Outcome("error", fault="infra", reason=f"sandbox lost #{n}")

    out = await run_with_retry(attempt, trial_dir, max_attempts=3)
    assert n == 3 and (out.status, out.fault) == ("error", "infra")
    lines = (tmp_path / "job.log").read_text().splitlines()
    assert len(lines) == 3 and all("trial-0" in ln for ln in lines)
    assert [f"sandbox lost #{i}" in ln for i, ln in enumerate(lines, 1)] == [True] * 3


@RED
@pytest.mark.parametrize(
    ("status", "fault"),
    [("completed", None), ("error", "agent"), ("error", "env"), ("void", "timeout")],
)
async def test_run_with_retry_never_retries_non_infra(
    tmp_path: Path, status: str, fault: Any
) -> None:
    from loop.core import Outcome
    from loop.store import run_with_retry

    trial_dir = tmp_path / "trial-0"
    n = 0

    async def attempt(d: Path) -> Any:
        nonlocal n
        n += 1
        d.mkdir(parents=True, exist_ok=True)
        (d / "events.jsonl").write_text("{}\n")
        return Outcome(status, fault=fault)

    out = await run_with_retry(attempt, trial_dir, max_attempts=3)
    assert n == 1 and (out.status, out.fault) == (status, fault)
    assert (trial_dir / "events.jsonl").exists(), "non-infra outcome must keep its evidence"
    assert not (tmp_path / "job.log").exists() or (tmp_path / "job.log").read_text() == ""
