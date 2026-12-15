"""S1 tests for `loop.store` — the on-disk contract under `runs/<job_id>/`.

API: `EventWriter(path)` context manager (`.append(event)`, `.close()`): append mode, one
`json.dumps(e.to_dict(), sort_keys=True, allow_nan=False, separators=(",", ":")) + "\\n"` line
per event, flushed per line; NaN/Inf -> `ValueError` and zero bytes written.
`read_events(path) -> list[Event]` drops a torn final line but raises on a corrupt complete one.
`write_json(path, obj)`: temp file in the same dir + fsync + `os.replace` + best-effort dir fsync
(job `config.json` / `result.json`). `write_result(trial_dir, outcome, provenance=None)` seals
`<trial_dir>/result.json` LAST as Outcome + `provenance` + `artifacts` (relative file refs);
`read_result(trial_dir) -> Outcome | None`. `log_line(job_dir, text)` appends to `job.log`.
`async run_with_retry(attempt, trial_dir, *, max_attempts=2) -> Outcome`: an attempt that
raises or returns `fault="infra"` is logged to `<job_dir>/job.log`, the trial dir is wiped,
then a clean rerun; non-infra outcomes never retry.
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

FIXTURE = Path(__file__).parent / "fixtures" / "sealed_bid.events.jsonl"


def _fixture_events() -> list[Any]:
    from loop.core import Event

    return [Event.from_dict(json.loads(line)) for line in FIXTURE.read_text().splitlines()]


# ------------------------------------------------------------------ events.jsonl


def test_event_writer_reproduces_golden_bytes_exactly(tmp_path: Path) -> None:
    from loop.store import EventWriter

    path = tmp_path / "events.jsonl"
    with EventWriter(path) as w:
        for ev in _fixture_events():
            w.append(ev)
    assert path.read_bytes() == FIXTURE.read_bytes()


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


def test_read_events_roundtrips_vis_tuples_and_types(tmp_path: Path) -> None:
    from loop.store import EventWriter, read_events

    path = tmp_path / "events.jsonl"
    with EventWriter(path) as w:
        for ev in _fixture_events():
            w.append(ev)
    back = read_events(path)
    assert back == _fixture_events()
    assert back[2].vis == ("seat_0",) and back[1].vis == "kernel"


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
        "artifacts": [],
        "fault": None,
        "metrics": {"price": 65, "winner": "seat_0"},
        "provenance": {},
        "reason": "",
        "status": "completed",
    }
    assert sorted(p.name for p in trial_dir.iterdir()) == ["result.json"], "temp left behind"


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


def test_write_result_rejects_nan_metrics_and_writes_nothing(tmp_path: Path) -> None:
    from loop.core import Outcome
    from loop.store import write_result

    with pytest.raises(ValueError):
        write_result(tmp_path, Outcome("completed", metrics={"score": float("nan")}))
    assert not (tmp_path / "result.json").exists()


def test_write_result_records_provenance_and_artifact_refs(tmp_path: Path) -> None:
    from loop.core import Outcome
    from loop.store import read_result, write_result

    (tmp_path / "seats" / "seat_0").mkdir(parents=True)
    (tmp_path / "seats" / "seat_1").mkdir(parents=True)
    (tmp_path / "events.jsonl").write_text("{}\n")
    (tmp_path / "seats" / "seat_0" / "calls.jsonl").write_text("{}\n")
    out = Outcome("error", "agent", reason="seat_0 runner: boom")
    provenance = {"loop_version": "0.2.0.dev0", "trial": {"seed": 42, "trial_id": "trial-000"}}
    write_result(tmp_path, out, provenance)
    raw = json.loads((tmp_path / "result.json").read_text())
    assert raw["artifacts"] == ["events.jsonl", "seats/seat_0/calls.jsonl"]
    assert raw["provenance"] == provenance
    assert read_result(tmp_path) == out, "extra keys must not break reading the Outcome"
    write_result(tmp_path, out, provenance)  # resealing never lists the seal itself
    assert json.loads((tmp_path / "result.json").read_text())["artifacts"] == raw["artifacts"]


def test_write_json_is_atomic_and_fsyncs_file_then_parent_dir(tmp_path: Path, monkeypatch) -> None:
    import stat

    from loop.store import write_json

    synced: list[bool] = []
    real_fsync = os.fsync

    def spy(fd: int) -> None:
        synced.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy)
    write_json(tmp_path / "config.json", {"b": 1, "a": [1, 2]})
    assert synced == [False, True], "fsync the temp file, replace, then fsync the directory"
    assert (tmp_path / "config.json").read_text() == '{"a":[1,2],"b":1}'
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]

    def no_dir_fsync(fd: int) -> None:  # e.g. a filesystem that cannot fsync directories
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("EINVAL")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", no_dir_fsync)
    write_json(tmp_path / "result.json", {"ok": True})  # best-effort: must not raise
    assert json.loads((tmp_path / "result.json").read_text()) == {"ok": True}
    with pytest.raises(ValueError):
        write_json(tmp_path / "bad.json", {"x": float("inf")})
    assert not (tmp_path / "bad.json").exists() and not (tmp_path / "bad.json.tmp").exists()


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


async def test_run_with_retry_logs_wipes_and_reruns_cleanly(tmp_path: Path) -> None:
    from loop.core import InfraError, Outcome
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
            raise InfraError("docker daemon went away")
        return Outcome("completed", metrics={"attempt": len(seen)})

    out = await run_with_retry(attempt, trial_dir, max_attempts=2)
    assert out.status == "completed" and out.metrics == {"attempt": 2}
    assert seen == [[], []], "second attempt must start from a wiped trial dir"
    log = (job_dir / "job.log").read_text()
    assert len(log.splitlines()) == 1
    assert "trial-0" in log and "docker daemon went away" in log
    assert (sibling / "keep.txt").read_text() == "sibling", "rmtree must not touch siblings"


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


class OneMove:
    def __init__(self) -> None:
        import asyncio

        self.moved = asyncio.Event()

    def seats(self, params: dict) -> tuple:
        from loop.core import SeatSpec

        return (SeatSpec("seat_0", "player"),)

    async def start(self, ctx: Any) -> None:
        ctx.emit("deal", {"n": 1})

    def action_specs(self, seat_id: str) -> tuple:
        from loop.core import ActionSpec

        schema = {"type": "object", "properties": {}, "additionalProperties": False}
        return (ActionSpec("go", "Move.", schema),)

    def awaiting(self, seat_id: str) -> bool:
        return not self.moved.is_set()

    async def act(self, seat_id: str, action_id: str, name: str, payload: dict) -> Any:
        from loop.core import ActionAck

        self.moved.set()
        return ActionAck("accepted")

    async def wait(self, ctx: Any) -> Any:
        from loop.core import Outcome

        await self.moved.wait()
        return Outcome("completed")

    async def close(self, ctx: Any) -> None:
        return None


async def test_infra_error_in_a_seat_is_retried_from_a_wiped_trial_dir(tmp_path: Path) -> None:
    """End to end: seat raises InfraError -> run_trial says error/infra -> the trial is rerun."""

    from loop.core import InfraError, Trial, run_trial
    from loop.store import EventWriter, read_events, run_with_retry

    attempts: list[int] = []

    async def flaky_seat(seat_id: str, port: Any, rng: Any) -> None:
        obs = await port.observe(seat_id, 0, 5.0)
        while not obs.action_token:
            obs = await port.observe(seat_id, obs.cursor, 5.0)
        (Path(trial_dir) / "seats" / seat_id / "calls.jsonl").write_text("{}\n")
        if len(attempts) == 1:
            raise InfraError("provider returned 529 five times")
        await port.act(seat_id, obs.action_token, "go", {})

    trial_dir = tmp_path / "job" / "trial-000"
    trial = Trial("trial-000", "one_move", {}, 7, "main", (("seat_0", "py:flaky"),))

    async def attempt(d: Path) -> Any:
        attempts.append(len(attempts) + 1)
        (d / "seats" / "seat_0").mkdir(parents=True)  # fails unless the last attempt was wiped
        with EventWriter(d / "events.jsonl") as writer:
            return await run_trial(OneMove(), trial, {"seat_0": flaky_seat}, writer.append)

    out = await run_with_retry(attempt, trial_dir, max_attempts=3)
    assert attempts == [1, 2] and out.status == "completed"
    log = (tmp_path / "job" / "job.log").read_text().splitlines()
    assert len(log) == 1 and "infra" in log[0] and "529" in log[0] and "trial-000" in log[0]
    kinds = [e.kind for e in read_events(trial_dir / "events.jsonl")]
    assert kinds.count("trial.start") == 1 and kinds[-1] == "trial.end", "one clean attempt on disk"


def test_trial_view_scrubs_capability_urls_for_non_kernel_lenses(tmp_path: Path) -> None:
    from loop.core import Event, Outcome
    from loop.store import EventWriter, trial_view, write_result

    url = "http://127.0.0.1:9/mcp/" + "0123456789abcdef" * 2
    with EventWriter(tmp_path / "events.jsonl") as w:
        w.append(Event(0, "seat.connect", {"url": url}))
        w.append(Event(1, "seat.note", {"nested": [{"u": url}]}, vis=("seat_0",)))
    (tmp_path / "seats" / "seat_0").mkdir(parents=True)
    (tmp_path / "seats" / "seat_0" / "calls.jsonl").write_text(
        json.dumps({"request": {"mcp": url}}) + "\n", encoding="utf-8")
    write_result(tmp_path, Outcome("error", "infra", reason=f"seat died at {url}"), {})
    for lens in ("public", "seat:seat_0"):
        text = json.dumps(trial_view(tmp_path, lens))
        assert "0123456789abcdef" not in text, lens
        assert "/mcp/<REDACTED>" in text
    kernel = json.dumps(trial_view(tmp_path, "kernel"))
    assert kernel.count(url) == 4  # the kernel lens is the unscrubbed raw record


# ------------------------------------------------------------------ contract.toml [params]


def test_read_contract_params_reads_top_level_params_for_its_own_contract(tmp_path: Path) -> None:
    from loop.store import read_contract_params

    (tmp_path / "contract.toml").write_text(
        '[contract]\nid = "x"\nseats = 2\n\n[params]\nn = 3\nodds = [0.5, "even"]\n')
    (tmp_path / "contract.py").write_text("")
    want = {"n": 3, "odds": [0.5, "even"]}
    assert read_contract_params(tmp_path) == want
    assert read_contract_params(tmp_path / "contract.py") == want
    assert read_contract_params(tmp_path / "sealed_bid.py") == {}  # a sibling file contract
    (tmp_path / "contract.toml").write_text('[contract]\nid = "x"\n')
    assert read_contract_params(tmp_path) == {}
    (tmp_path / "contract.toml").unlink()
    assert read_contract_params(tmp_path) == {}


@pytest.mark.parametrize(("toml", "needle"), [
    ('[contract]\nid = "x"\n[contract.params]\nn = 3\n', "top level"),
    ('[[contract]]\nid = "x"\n[contract.params]\nn = 3\n', "top level"),
    ("params = 3\n", "table"),
    ("[params]\nx = nan\n", "JSON"),
    ("[params]\nx = inf\n", "JSON"),
    ("[params]\nwhen = 1979-05-27\n", "JSON"),
    ("[params\n", "contract.toml"),
])
def test_read_contract_params_rejects_misplaced_or_non_json_params(
        tmp_path: Path, toml: str, needle: str) -> None:
    from loop.store import job_slug, read_contract_params

    (tmp_path / "contract.toml").write_text(toml)
    with pytest.raises(ValueError, match=needle):
        read_contract_params(tmp_path)
    assert ".." not in job_slug("a/../b") and len(job_slug("x" * 300)) <= 80


# ------------------------------------------------------------------- v0.2.5 hardening


async def test_run_with_retry_never_wipes_or_retries_a_non_infra_exception(tmp_path: Path) -> None:
    from loop.store import run_with_retry

    trial_dir, calls = tmp_path / "out", []
    trial_dir.mkdir()
    (trial_dir / "precious.txt").write_text("user data")

    async def attempt(d: Path) -> Any:
        calls.append(1)
        (d / "seats").mkdir()
        (d / "seats").mkdir()  # FileExistsError: a bug, not an infra fault
        raise AssertionError("unreachable")

    out = await run_with_retry(attempt, trial_dir, max_attempts=3)
    assert calls == [1] and (out.status, out.fault) == ("error", "env")
    assert "FileExistsError" in out.reason
    assert (trial_dir / "precious.txt").read_text() == "user data"


async def test_run_with_retry_does_not_wipe_a_preexisting_nonempty_dir_on_infra(
        tmp_path: Path) -> None:
    from loop.core import Outcome
    from loop.store import run_with_retry

    trial_dir, calls = tmp_path / "out", []
    trial_dir.mkdir()
    (trial_dir / "precious.txt").write_text("user data")

    async def attempt(d: Path) -> Any:
        calls.append(1)
        return Outcome("error", fault="infra", reason="sandbox lost")

    out = await run_with_retry(attempt, trial_dir, max_attempts=3)
    assert calls == [1] and out.fault == "infra"
    assert (trial_dir / "precious.txt").read_text() == "user data"


def test_event_writer_truncates_a_torn_write_so_the_next_line_stays_parseable(
        tmp_path: Path) -> None:
    from loop.core import Event
    from loop.store import EventWriter, read_events

    path = tmp_path / "events.jsonl"
    with EventWriter(path) as w:
        w.append(Event(0, "a", {}))
        real = w._file

        class Torn:  # writes half of the line, then the disk fills up
            def seek(self, offset: int, whence: int = 0) -> int:
                return real.seek(offset, whence)

            def write(self, data: Any) -> int:
                real.write(bytes(data[:5]))
                raise OSError(28, "No space left on device")

            def truncate(self, pos: int) -> None:
                real.truncate(pos)

            def close(self) -> None:
                real.close()

        w._file = Torn()  # type: ignore[assignment]
        with pytest.raises(OSError):
            w.append(Event(1, "b", {"x": 1}))
        w._file = real
        w.append(Event(1, "c", {}))
    assert [e.kind for e in read_events(path)] == ["a", "c"]
    assert len(path.read_text().splitlines()) == 2


def test_log_line_scrubs_capability_urls(tmp_path: Path) -> None:
    from loop.store import log_line

    token = "0123456789abcdef" * 2
    log_line(tmp_path, f"seat died at http://127.0.0.1:9/mcp/{token} badly")
    text = (tmp_path / "job.log").read_text()
    assert token not in text and "/mcp/<REDACTED>" in text
