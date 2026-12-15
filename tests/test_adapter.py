"""S5 adversarial tests for `loop.adapter` — Python venv-subprocess 3-message shim.

Contract under test (slice card S5 & SPEC-LOOP-CORE.md §3.5):
- `scrub_env(env=None) -> dict[str, str]`: strips ALL provider credentials (case-insensitive:
  `*_API_KEY`, `*_TOKEN`, `*_SECRET`, `*_SECRET_KEY`, `OPENAI_*`, `ANTHROPIC_*`, `GEMINI_*`,
  `GOOGLE_API_KEY`, `COHERE_*`, `MISTRAL_*`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`,
  `AWS_SESSION_TOKEN`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`) while keeping safe vars
  (`PATH`, `HOME`, `VIRTUAL_ENV`, `PYTHONPATH`, `LANG`, `TMPDIR`, etc.) intact.
- `async run_adapted_trial(target, trial_dir, complete_fn=None, *, params=None, seed=0,
  python_bin=sys.executable, entry="run", cwd=None, env=None, timeout_sec=60.0,
  stop_wait_sec=2.0, contract=None, branch="main", provenance=None) -> Outcome`:
  - Launches `[str(python_bin), "-u", "-c", <bootstrap>, ...]` with `start_new_session=True`.
  - Bootstrap dups fd 1 to a private protocol pipe and redirects `os.dup2(2, 1)` +
    `sys.stdout = sys.stderr` BEFORE importing upstream code, so `print()`, `logging`, and raw
    `os.write(1, ...)` go to `job.log` and NEVER corrupt the JSONL protocol pipe.
  - Speaks 3 JSONL messages: `event`, `complete` (regular seats -> `seats/<seat>/calls.jsonl`;
    `$aux:<name>` -> `vis="kernel"` `aux.complete` event only; safe seat_id validated against
    path traversal; `InfraError` aborts with `Outcome("error", "infra", ...)` for retry), and
    `outcome` -> emits public `trial.end` and seals `trial_dir/result.json` via `write_result`.
  - Guaranteed process-group teardown (`SIGINT` -> wait -> `os.killpg(pid, SIGKILL)`) on
    normal exit, timeout, crash, protocol violation, or asyncio cancellation.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import time
import venv
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from loop.core import InfraError, Outcome, redact
from loop.store import (
    EVENTS_FILE,
    RESULT_FILE,
    read_events,
    read_jsonl,
    read_result,
    run_with_retry,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "upstream_sim.py"

FORBIDDEN_KEYS = [
    "OPENAI_API_KEY",
    "openai_api_key",
    "OPENAI_ORG_ID",
    "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "Anthropic_Auth_Header",
    "GEMINI_API_KEY",
    "gemini_model",
    "GOOGLE_API_KEY",
    "COHERE_API_KEY",
    "cohere_endpoint",
    "MISTRAL_API_KEY",
    "mistral_url",
    "AWS_ACCESS_KEY_ID",
    "aws_secret_access_key",
    "AWS_SESSION_TOKEN",
    "HF_TOKEN",
    "hf_token",
    "HUGGING_FACE_HUB_TOKEN",
    "CUSTOM_API_KEY",
    "MY_SERVICE_TOKEN",
    "DB_SECRET",
    "SIGNING_SECRET_KEY",
    "api_key",
    "secret_key",
    "AWS_BEARER_TOKEN_BEDROCK",
    "AZURE_OPENAI_KEY",
    "WATSONX_APIKEY",
    "OPENROUTER_KEY",
    "LITELLM_MASTER_KEY",
    "MODAL_TOKEN_ID",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "VERTEXAI_CREDENTIALS",
    "DB_PASSWORD",
]

SAFE_KEYS = {
    "PATH": "/usr/bin:/bin",
    "HOME": "/tmp/fake-home",
    "VIRTUAL_ENV": "/tmp/fake-venv",
    "PYTHONPATH": "/tmp/repo",
    "LANG": "en_US.UTF-8",
    "TMPDIR": "/tmp",
    "TOKENIZERS_PARALLELISM": "false",
    "AWS_DEFAULT_REGION": "us-east-1",
    "LOOP_SAFE_MARKER": "keep-me",
}


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_dead(pids: list[int], within: float = 4.0) -> list[int]:
    give_up = time.monotonic() + within
    while time.monotonic() < give_up and any(_alive(p) for p in pids):
        time.sleep(0.05)
    return [p for p in pids if _alive(p)]


def _kill_all(pids: list[int]) -> None:
    for pid in pids:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


def _dump_lens(events: list[Any], lens: str) -> str:
    return json.dumps([e.to_dict() for e in redact(events, lens)], sort_keys=True)


# ------------------------------------------------------------------ scrub_env


def test_scrub_env_strips_all_provider_credentials_case_insensitively() -> None:
    from loop.adapter import scrub_env

    dirty = {**SAFE_KEYS, **{k: f"secret-val-{i}" for i, k in enumerate(FORBIDDEN_KEYS)}}
    cleaned = scrub_env(dirty)
    for k in FORBIDDEN_KEYS:
        assert k not in cleaned, f"{k} was not scrubbed"
    for k, v in SAFE_KEYS.items():
        assert cleaned[k] == v, f"safe key {k} was lost or mutated"


def _random_case(draw: st.DrawFn, text: str) -> str:
    return "".join(c.upper() if draw(st.booleans()) else c.lower() for c in text)


@st.composite
def _secret_key(draw: st.DrawFn) -> str:
    prefix = draw(st.from_regex(r"[A-Z]{1,6}", fullmatch=True))
    kind = draw(st.sampled_from([
        f"{prefix}_API_KEY",
        f"{prefix}_TOKEN",
        f"{prefix}_SECRET",
        f"{prefix}_SECRET_KEY",
        f"OPENAI_{prefix}",
        f"ANTHROPIC_{prefix}",
        f"GEMINI_{prefix}",
        f"COHERE_{prefix}",
        f"MISTRAL_{prefix}",
        "GOOGLE_API_KEY",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ]))
    return _random_case(draw, kind)


@st.composite
def _safe_key(draw: st.DrawFn) -> str:
    return draw(st.sampled_from([
        "PATH", "HOME", "VIRTUAL_ENV", "PYTHONPATH", "LANG", "TMPDIR",
        "USER", "LC_ALL", "AWS_REGION", "TOKENIZERS_PARALLELISM", "SIM_MODE",
    ]))


@given(
    secrets=st.dictionaries(
        _secret_key(), st.text(min_size=1, max_size=20), min_size=1, max_size=8
    ),
    safes=st.dictionaries(
        _safe_key(), st.text(min_size=1, max_size=20), min_size=1, max_size=6
    ),
)
def test_scrub_env_property_never_leaks_secrets_and_preserves_safe_vars(
    secrets: dict[str, str], safes: dict[str, str]
) -> None:
    from loop.adapter import scrub_env

    cleaned = scrub_env({**safes, **secrets})
    for k in secrets:
        assert k not in cleaned
    for k, v in safes.items():
        assert cleaned[k] == v


# --------------------------------------------------- full happy path & privacy


async def test_full_adapted_trial_isolates_noise_env_aux_and_seals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from loop.adapter import run_adapted_trial

    # Pollute parent process env with every credential class!
    for k in FORBIDDEN_KEYS:
        monkeypatch.setenv(k, f"parent-secret-{k}")
    monkeypatch.setenv("LOOP_SAFE_MARKER", "safe-42")

    calls_seen: list[tuple[str, dict[str, Any]]] = []

    async def complete_fn(seat: str, request: dict[str, Any]) -> dict[str, Any]:
        calls_seen.append((seat, request))
        if seat == "seat_0":
            return {"move": 75, "note": "SEAT_0_RESP_CANARY"}
        if seat == "seat_1":
            return {"move": 40, "note": "SEAT_1_RESP_CANARY"}
        if seat == "$aux:judge":
            return {"winner": "seat_0", "score": 35, "reasoning": "AUX_JUDGE_RESP_CANARY"}
        raise AssertionError(f"unexpected seat {seat!r}")

    trial_dir = tmp_path / "job-1" / "trial-000"
    outcome = await run_adapted_trial(
        FIXTURE,
        trial_dir,
        complete_fn,
        params={"mode": "full", "expect_env": {"LOOP_SAFE_MARKER": "safe-42"}},
        seed=123,
        contract="upstream_sim",
    )

    assert outcome == Outcome("completed", None, {"winner": "seat_0", "score": 35, "seed": 123},
                              "normal")
    assert read_result(trial_dir) == outcome
    raw_result = json.loads((trial_dir / RESULT_FILE).read_text(encoding="utf-8"))
    assert EVENTS_FILE in raw_result["artifacts"]
    assert "seats/seat_0/calls.jsonl" in raw_result["artifacts"]
    assert "seats/seat_1/calls.jsonl" in raw_result["artifacts"]

    # Complete calls routed cleanly
    assert [s for s, _ in calls_seen] == ["seat_0", "seat_1", "$aux:judge"]

    # Regular seat calls persisted to seats/<seat>/calls.jsonl; NO dir for $aux:judge
    s0_calls = read_jsonl(trial_dir / "seats" / "seat_0" / "calls.jsonl")
    s1_calls = read_jsonl(trial_dir / "seats" / "seat_1" / "calls.jsonl")
    assert len(s0_calls) == 1 and s0_calls[0]["response"]["note"] == "SEAT_0_RESP_CANARY"
    assert len(s1_calls) == 1 and s1_calls[0]["response"]["note"] == "SEAT_1_RESP_CANARY"
    assert not any(p.name.startswith("$aux") for p in (trial_dir / "seats").iterdir())

    # Events stream: contiguous seq 0..N-1, valid UTC ts, trial.start/meta/end present
    events = read_events(trial_dir / EVENTS_FILE)
    assert [e.seq for e in events] == list(range(len(events)))
    assert all(e.ts.endswith("Z") for e in events)
    assert events[0].kind == "trial.start" and events[0].vis == "public"
    assert events[1].kind == "trial.meta" and events[1].vis == "kernel"
    assert events[1].data["seed"] == 123
    assert events[-1].kind == "trial.end" and events[-1].vis == "public"

    # $aux:judge logged strictly as vis="kernel" aux.complete
    aux_events = [e for e in events if e.kind == "aux.complete"]
    assert len(aux_events) == 1
    assert aux_events[0].vis == "kernel"
    assert aux_events[0].seat == "$aux:judge"
    assert "AUX_JUDGE_RESP_CANARY" in json.dumps(aux_events[0].data)

    # Strict redaction: zero leakage of canaries or $aux:judge across lenses
    pub_dump = _dump_lens(events, "public")
    s0_dump = _dump_lens(events, "seat:seat_0")
    s1_dump = _dump_lens(events, "seat:seat_1")
    for secret in ("CANARY_KERNEL_ONLY", "AUX_JUDGE_PROMPT_CANARY", "AUX_JUDGE_RESP_CANARY",
                   "aux.complete", "$aux:judge"):
        assert secret not in pub_dump
        assert secret not in s0_dump
        assert secret not in s1_dump
    assert "CANARY_SEAT_0" in s0_dump and "CANARY_SEAT_0" not in pub_dump
    assert "CANARY_SEAT_0" not in s1_dump
    assert "CANARY_SEAT_1" in s1_dump and "CANARY_SEAT_1" not in pub_dump
    assert "CANARY_SEAT_1" not in s0_dump
    assert "123" not in json.dumps(events[0].to_dict())  # seed never in public trial.start

    # All import-time and runtime print() / os.write(1, ...) noise landed in job.log!
    job_log = (trial_dir.parent / "job.log").read_text(encoding="utf-8")
    for marker in (
        "IMPORT_TIME_PRINT_NOISE_SHOULD_GO_TO_JOB_LOG",
        "IMPORT_TIME_RAW_FD1_NOISE",
        "RUNTIME_PRINT_NOISE_LINE_1",
        "RUNTIME_RAW_FD1_NOISE_LINE_1",
        "RUNTIME_LOGGING_NOISE",
        "RUNTIME_STDERR_NOISE",
        "RUNTIME_RAW_FD1_NOISE_FINAL",
    ):
        assert marker in job_log, f"expected redirected stdout/stderr marker {marker!r} in job.log"


async def test_runs_inside_isolated_virtualenv_without_loop_installed(tmp_path: Path) -> None:
    from loop.adapter import run_adapted_trial

    venv_dir = tmp_path / "upstream-venv"
    venv.EnvBuilder(symlinks=True, with_pip=False).create(venv_dir)
    venv_python = venv_dir / "bin" / "python"
    assert venv_python.is_file()

    async def complete_fn(seat: str, _request: dict[str, Any]) -> dict[str, Any]:
        return {"move": 1, "winner": "seat_0", "score": 1}

    trial_dir = tmp_path / "job-venv" / "trial-000"
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    outcome = await run_adapted_trial(
        FIXTURE,
        trial_dir,
        complete_fn,
        params={"mode": "full", "assert_no_loop": True},
        seed=7,
        python_bin=venv_python,
        env=clean_env,
    )
    assert outcome.status == "completed"
    assert read_result(trial_dir) == outcome


async def test_custom_entry_colon_syntax_and_raw_proto_script(tmp_path: Path) -> None:
    from loop.adapter import run_adapted_trial

    t1 = tmp_path / "job-entry" / "trial-000"
    o1 = await run_adapted_trial(f"{FIXTURE}:custom_entry", t1, params={"tag": "alpha"}, seed=9)
    assert o1 == Outcome("completed", None, {"custom": True, "seed": 9}, "")
    assert any(e.kind == "custom.called" and e.data["tag"] == "alpha"
               for e in read_events(t1 / EVENTS_FILE))

    # Top-level raw script using LOOP_PROTO_FD + sys.stdin directly (entry=None)
    raw_script = tmp_path / "raw_upstream.py"
    raw_script.write_text(
        "import json, os, sys\n"
        "print('RAW_SCRIPT_PRINT_NOISE', flush=True)\n"
        "os.write(1, b'RAW_SCRIPT_FD1_NOISE\\n')\n"
        "fd = int(os.environ['LOOP_PROTO_FD'])\n"
        "os.write(fd, (json.dumps({'op': 'complete', 'id': 'c1', 'seat': 'seat_0',"
        " 'request': {'q': 1}}) + '\\n').encode())\n"
        "reply = json.loads(sys.stdin.readline())\n"
        "assert reply == {'id': 'c1', 'ok': True, 'response': {'a': 2}}\n"
        "os.write(fd, (json.dumps({'op': 'outcome', 'status': 'completed',"
        " 'metrics': {'a': 2}}) + '\\n').encode())\n",
        encoding="utf-8",
    )

    async def complete_fn(seat: str, req: dict[str, Any]) -> dict[str, Any]:
        assert seat == "seat_0" and req == {"q": 1}
        return {"a": 2}

    t2 = tmp_path / "job-raw" / "trial-000"
    o2 = await run_adapted_trial(raw_script, t2, complete_fn, entry=None)
    assert o2 == Outcome("completed", None, {"a": 2}, "")
    job_log = (t2.parent / "job.log").read_text(encoding="utf-8")
    assert "RAW_SCRIPT_PRINT_NOISE" in job_log and "RAW_SCRIPT_FD1_NOISE" in job_log


# ----------------------------------------------- security & protocol hardening


@pytest.mark.parametrize("bad_seat", [
    "../escape",
    "../../etc/passwd",
    "seat_0/nested",
    "$aux:../escape",
    "$aux:",
    "",
    ".hidden",
    "UPPER",
])
async def test_path_traversal_and_invalid_seat_rejected(tmp_path: Path, bad_seat: str) -> None:
    from loop.adapter import run_adapted_trial

    called = False

    async def complete_fn(_seat: str, _req: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called = True
        return {"ok": True}

    trial_dir = tmp_path / "job-sec" / "trial-000"
    outcome = await run_adapted_trial(
        FIXTURE, trial_dir, complete_fn, params={"mode": "traversal", "bad_seat": bad_seat},
    )
    assert outcome.status == "error" and outcome.fault == "env"
    assert not called, f"complete_fn should never be invoked for invalid seat {bad_seat!r}"
    assert not (tmp_path / "job-sec" / "escape").exists()
    assert not (trial_dir / "escape").exists()
    assert not (trial_dir / "seats").exists()
    assert read_result(trial_dir) == outcome


@pytest.mark.parametrize("bad_vis", [[], "seat_0", ["../bad"], ["$aux:judge"], 42, [""]])
async def test_invalid_event_vis_rejected(tmp_path: Path, bad_vis: Any) -> None:
    from loop.adapter import run_adapted_trial

    trial_dir = tmp_path / "job-vis" / "trial-000"
    outcome = await run_adapted_trial(
        FIXTURE, trial_dir, params={"mode": "bad_vis", "vis": bad_vis},
    )
    assert outcome.status == "error" and outcome.fault == "env"
    events = read_events(trial_dir / EVENTS_FILE)
    assert [e.kind for e in events] == ["trial.start", "trial.meta", "trial.end"]
    assert read_result(trial_dir) == outcome


@pytest.mark.parametrize("mode", ["malformed_proto", "unknown_op", "nan_metric"])
async def test_protocol_violations_abort_and_seal_env_error(tmp_path: Path, mode: str) -> None:
    from loop.adapter import run_adapted_trial

    trial_dir = tmp_path / f"job-{mode}" / "trial-000"
    outcome = await run_adapted_trial(FIXTURE, trial_dir, params={"mode": mode})
    assert outcome.status == "error" and outcome.fault == "env"
    assert read_result(trial_dir) == outcome
    events = read_events(trial_dir / EVENTS_FILE)
    assert events[-1].kind == "trial.end"
    assert [e.seq for e in events] == list(range(len(events)))


@pytest.mark.parametrize("reserved", ["trial.start", "trial.meta", "trial.end"])
async def test_child_cannot_spoof_reserved_lifecycle_events(tmp_path: Path, reserved: str) -> None:
    from loop.adapter import run_adapted_trial

    trial_dir = tmp_path / "job-reserved" / "trial-000"
    outcome = await run_adapted_trial(
        FIXTURE, trial_dir, params={"mode": "reserved_kind", "kind": reserved},
    )
    assert outcome.status == "error" and outcome.fault == "env"
    assert read_result(trial_dir) == outcome


async def test_host_ignores_child_supplied_seq_and_ts(tmp_path: Path) -> None:
    from loop.adapter import run_adapted_trial

    trial_dir = tmp_path / "job-seq" / "trial-000"
    outcome = await run_adapted_trial(FIXTURE, trial_dir, params={"mode": "spoof_seq"})
    assert outcome.status == "completed"
    events = read_events(trial_dir / EVENTS_FILE)
    assert [e.seq for e in events] == list(range(len(events)))
    spoofed = [e for e in events if e.kind == "spoofed"]
    assert len(spoofed) == 1
    assert spoofed[0].seq == 2
    assert not spoofed[0].ts.startswith("1970-")


# -------------------------------------------- faults, retries & process groups


async def test_child_exit_without_outcome_and_crash_seal_env_error(tmp_path: Path) -> None:
    from loop.adapter import run_adapted_trial

    t1 = tmp_path / "job-no-outcome" / "trial-000"
    o1 = await run_adapted_trial(FIXTURE, t1, params={"mode": "no_outcome"})
    assert o1.status == "error" and o1.fault == "env"
    assert read_result(t1) == o1
    assert read_events(t1 / EVENTS_FILE)[-1].kind == "trial.end"

    t2 = tmp_path / "job-crash" / "trial-000"
    o2 = await run_adapted_trial(FIXTURE, t2, params={"mode": "crash"})
    assert o2.status == "error" and o2.fault == "env"
    assert read_result(t2) == o2
    job_log = (t2.parent / "job.log").read_text(encoding="utf-8")
    assert "CRASH_DIAGNOSTIC_MARKER" in job_log and "upstream repo crashed" in job_log


async def test_complete_fn_regular_error_replies_ok_false_and_child_can_recover(
    tmp_path: Path,
) -> None:
    from loop.adapter import run_adapted_trial

    async def complete_fn(_seat: str, _req: dict[str, Any]) -> dict[str, Any]:
        raise ValueError("model rejected prompt")

    trial_dir = tmp_path / "job-recover" / "trial-000"
    outcome = await run_adapted_trial(
        FIXTURE, trial_dir, complete_fn, params={"mode": "complete_error_recover"},
    )
    assert outcome == Outcome("completed", None, {"recovered": True}, "")
    events = read_events(trial_dir / EVENTS_FILE)
    rec = [e for e in events if e.kind == "complete.recovered"]
    assert len(rec) == 1 and rec[0].data["error"] == "model call failed: ValueError"


async def test_complete_fn_infra_error_aborts_and_retries_via_run_with_retry(
    tmp_path: Path,
) -> None:
    from loop.adapter import run_adapted_trial

    attempts = 0

    async def complete_fn(seat: str, _req: dict[str, Any]) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise InfraError("upstream 503 rate limit")
        return {"move": 1, "winner": "seat_0", "score": 9}

    trial_dir = tmp_path / "job-retry" / "trial-000"
    outcome = await run_with_retry(
        lambda d: run_adapted_trial(FIXTURE, d, complete_fn, params={"mode": "full"}, seed=5),
        trial_dir,
        max_attempts=2,
    )
    assert attempts == 4  # 1 failed attempt + 3 calls (seat_0, seat_1, $aux:judge) on retry
    assert outcome.status == "completed"
    assert read_result(trial_dir) == outcome
    job_log = (trial_dir.parent / "job.log").read_text(encoding="utf-8")
    assert "infra:" in job_log and "503" in job_log


async def test_timeout_sends_sigint_and_sigkills_stubborn_grandchild_group(tmp_path: Path) -> None:
    from loop.adapter import run_adapted_trial

    # 1) Graceful child observes SIGINT on timeout
    sig_file = tmp_path / "sig.txt"
    t_grace = tmp_path / "job-grace" / "trial-000"
    o_grace = await run_adapted_trial(
        FIXTURE, t_grace,
        params={"mode": "graceful_sigint", "signal_file": str(sig_file)},
        timeout_sec=0.4, stop_wait_sec=1.0,
    )
    assert o_grace.status == "void" and o_grace.fault == "timeout"
    assert read_result(t_grace) == o_grace
    assert sig_file.read_text(encoding="utf-8") == "SIGINT_RECEIVED"

    # 2) Stubborn child ignores SIGINT and spawns a grandchild -> SIGKILL kills BOTH!
    pid_file = tmp_path / "pids.json"
    t_stub = tmp_path / "job-stubborn" / "trial-000"
    pids: list[int] = []
    try:
        o_stub = await run_adapted_trial(
            FIXTURE, t_stub,
            params={"mode": "stubborn", "pid_file": str(pid_file)},
            timeout_sec=0.5, stop_wait_sec=0.2,
        )
        info = json.loads(pid_file.read_text(encoding="utf-8"))
        pids = [info["pid"], info["grandchild"]]
        assert info["pgid"] == info["pid"] and info["sid"] == info["pid"]
        assert o_stub.status == "void" and o_stub.fault == "timeout"
        assert read_result(t_stub) == o_stub
        assert read_events(t_stub / EVENTS_FILE)[-1].kind == "trial.end"
        assert _wait_dead(pids) == [], f"survivors after SIGKILL pgid: {pids}"
    finally:
        _kill_all(pids)


async def test_cancellation_tears_down_stubborn_process_group(tmp_path: Path) -> None:
    from loop.adapter import run_adapted_trial

    pid_file = tmp_path / "cancel_pids.json"
    trial_dir = tmp_path / "job-cancel" / "trial-000"
    pids: list[int] = []
    task = asyncio.create_task(run_adapted_trial(
        FIXTURE, trial_dir,
        params={"mode": "stubborn", "pid_file": str(pid_file)},
        timeout_sec=30.0, stop_wait_sec=0.2,
    ))
    try:
        deadline = time.monotonic() + 5.0
        while not pid_file.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert pid_file.exists(), "stubborn child never started"
        info = json.loads(pid_file.read_text(encoding="utf-8"))
        pids = [info["pid"], info["grandchild"]]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert _wait_dead(pids) == [], f"survivors after cancel: {pids}"
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        _kill_all(pids)


async def test_missing_python_bin_seals_infra_error(tmp_path: Path) -> None:
    from loop.adapter import run_adapted_trial

    trial_dir = tmp_path / "job-badbin" / "trial-000"
    outcome = await run_adapted_trial(
        FIXTURE, trial_dir, python_bin=tmp_path / "no-such-python",
    )
    assert outcome.status == "error" and outcome.fault == "infra"
    assert read_result(trial_dir) == outcome
    assert read_events(trial_dir / EVENTS_FILE)[-1].kind == "trial.end"


async def test_async_entry_and_dotted_module_with_cwd(tmp_path: Path) -> None:
    from loop.adapter import run_adapted_trial

    repo = tmp_path / "upstream_repo"
    (repo / "simpkg").mkdir(parents=True)
    (repo / "simpkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "simpkg" / "runner.py").write_text(
        "import asyncio\n"
        "async def play(host, params, seed):\n"
        "    await asyncio.sleep(0.01)\n"
        "    host.event('async.step', {'seed': seed, 'n': params['n']}, vis='public')\n"
        "    host.outcome('completed', {'ok': True})\n",
        encoding="utf-8",
    )
    trial_dir = tmp_path / "job-async" / "trial-000"
    outcome = await run_adapted_trial(
        "simpkg.runner:play", trial_dir, params={"n": 3}, seed=11, cwd=repo,
    )
    assert outcome == Outcome("completed", None, {"ok": True}, "")
    assert any(e.kind == "async.step" and e.data == {"seed": 11, "n": 3}
               for e in read_events(trial_dir / EVENTS_FILE))


async def test_complete_fn_nan_response_never_corrupts_calls_or_events(tmp_path: Path) -> None:
    from loop.adapter import run_adapted_trial

    async def bad_complete(_seat: str, _req: dict[str, Any]) -> dict[str, Any]:
        return {"score": float("nan")}

    trial_dir = tmp_path / "job-nanresp" / "trial-000"
    outcome = await run_adapted_trial(
        FIXTURE, trial_dir, bad_complete, params={"mode": "complete_error_recover"},
    )
    assert outcome == Outcome("completed", None, {"recovered": True}, "")
    assert not (trial_dir / "seats").exists()
    assert b"NaN" not in (trial_dir / EVENTS_FILE).read_bytes()


async def test_adapted_trial_inspectable_via_cli_lenses(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from loop.adapter import run_adapted_trial
    from loop.cli import app

    async def complete_fn(seat: str, _req: dict[str, Any]) -> dict[str, Any]:
        if seat == "$aux:judge":
            return {"winner": "seat_0", "score": 10, "secret": "AUX_ONLY_SECRET"}
        return {"move": 5, "secret": f"CALL_{seat}"}

    trial_dir = tmp_path / "job-cli" / "trial-000"
    outcome = await run_adapted_trial(FIXTURE, trial_dir, complete_fn, params={"mode": "full"})
    assert outcome.status == "completed"

    runner = CliRunner()
    pub = runner.invoke(app, ["inspect", str(trial_dir), "--lens", "public", "--json"])
    assert pub.exit_code == 0
    pub_data = json.loads(pub.stdout)["trials"][0]
    assert pub_data["calls"] == {}
    assert "AUX_ONLY_SECRET" not in pub.stdout
    assert "CANARY_SEAT_0" not in pub.stdout

    s0 = runner.invoke(app, ["inspect", str(trial_dir), "--lens", "seat:seat_0", "--json"])
    assert s0.exit_code == 0
    s0_data = json.loads(s0.stdout)["trials"][0]
    assert list(s0_data["calls"]) == ["seat_0"]
    assert "AUX_ONLY_SECRET" not in s0.stdout
    assert "CANARY_SEAT_1" not in s0.stdout

    kern = runner.invoke(app, ["inspect", str(trial_dir), "--lens", "kernel", "--json"])
    assert kern.exit_code == 0
    assert "AUX_ONLY_SECRET" in kern.stdout


@pytest.mark.parametrize("raw_line", [
    '{"op":"outcome","status":"completed","metrics":{"x":1e999}}\n',
    "[" * 5000 + "]" * 5000 + "\n",
])
async def test_overflow_outcome_and_deep_nesting_seal_as_env_error(
    tmp_path: Path, raw_line: str
) -> None:
    from loop.adapter import run_adapted_trial

    bad = tmp_path / "bad_proto.py"
    bad.write_text(
        f"import os\ndef run(host, params, seed):\n"
        f"    os.write(int(os.environ['LOOP_PROTO_FD']), {raw_line.encode()!r})\n",
        encoding="utf-8",
    )
    trial_dir = tmp_path / "job-bad" / "trial-000"
    out = await run_adapted_trial(bad, trial_dir)
    assert out.status == "error" and out.fault == "env"
    sealed = read_result(trial_dir)
    assert sealed is not None and sealed.status == "error" and sealed.fault == "env"



# ------------------------------------------------------------------- v0.2.5 hardening


def test_scrub_env_strips_the_v025_credential_families() -> None:
    from loop.adapter import scrub_env

    secrets = ["AZURE_STORAGE_KEY", "AZURE_STORAGE_CONNECTION_STRING", "DATABASE_URL",
               "LOOP_MCP_HOST", "LOOP_MCP_TOKEN", "GITHUB_PAT", "github_pat", "SESSION_COOKIE",
               "SSH_AUTH_SOCK"]
    cleaned = scrub_env({**SAFE_KEYS, **{k: "x" for k in secrets}, "PATH_PAT_ROOT": "keep",
                         "DATABASE_URL_FILE": "keep", "COOKIE_JAR_DIR": "keep"})
    assert not set(secrets) & set(cleaned)
    assert {"PATH_PAT_ROOT", "DATABASE_URL_FILE", "COOKIE_JAR_DIR"} <= set(cleaned)
    assert all(cleaned[k] == v for k, v in SAFE_KEYS.items())


async def test_complete_fn_error_text_never_reaches_the_child(tmp_path: Path) -> None:
    from loop.adapter import run_adapted_trial

    async def complete_fn(_seat: str, _req: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("401 bad key sk-ant-SECRET-1234 at https://internal.example/v1")

    trial_dir = tmp_path / "job" / "trial-000"
    await run_adapted_trial(FIXTURE, trial_dir, complete_fn,
                            params={"mode": "complete_error_recover"})
    text = (trial_dir / EVENTS_FILE).read_text(encoding="utf-8")
    assert "sk-ant-SECRET" not in text and "internal.example" not in text
    assert "model call failed: RuntimeError" in text


async def test_non_finite_complete_request_never_reaches_complete_fn(tmp_path: Path) -> None:
    from loop.adapter import run_adapted_trial

    calls: list[str] = []

    async def complete_fn(seat: str, _req: dict[str, Any]) -> dict[str, Any]:
        calls.append(seat)
        return {}

    trial_dir = tmp_path / "job" / "trial-000"
    outcome = await run_adapted_trial(FIXTURE, trial_dir, complete_fn,
                                      params={"mode": "inf_complete"}, timeout_sec=20.0,
                                      stop_wait_sec=0.3)
    assert calls == [] and (outcome.status, outcome.fault) == ("error", "env")
    assert "protocol error" in outcome.reason
    assert not (trial_dir / "seats").exists()


async def test_completed_outcome_needs_a_clean_child_exit(tmp_path: Path) -> None:
    from loop.adapter import run_adapted_trial

    dirty = await run_adapted_trial(FIXTURE, tmp_path / "j1" / "t", params={"mode": "dirty_exit"})
    assert (dirty.status, dirty.fault) == ("error", "env") and "status 3" in dirty.reason
    assert read_result(tmp_path / "j1" / "t") == dirty

    linger = await asyncio.wait_for(run_adapted_trial(
        FIXTURE, tmp_path / "j2" / "t", params={"mode": "linger"}, stop_wait_sec=0.4), timeout=30)
    assert (linger.status, linger.fault) == ("error", "env")
    assert "did not exit cleanly" in linger.reason

    ok = await run_adapted_trial(FIXTURE, tmp_path / "j3" / "t", params={"mode": "no_outcome"})
    assert ok.reason == "child sent no outcome"  # unchanged: only `completed` is gated


async def test_teardown_cannot_hang_on_a_grandchild_that_holds_the_pipes(tmp_path: Path) -> None:
    from loop.adapter import run_adapted_trial

    pid_file = tmp_path / "holder.pid"
    pids: list[int] = []
    try:
        outcome = await asyncio.wait_for(run_adapted_trial(
            FIXTURE, tmp_path / "job" / "trial-000",
            params={"mode": "pipe_holder", "pid_file": str(pid_file), "stay": True},
            timeout_sec=30.0, stop_wait_sec=0.3), timeout=20)
        pids = [int(pid_file.read_text())]
        assert (outcome.status, outcome.fault) == ("error", "env")  # lingered: not clean
    finally:
        pids = pids or ([int(pid_file.read_text())] if pid_file.exists() else [])
        _kill_all(pids)
