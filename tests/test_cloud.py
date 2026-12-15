"""S7 — 100% cloud orchestration (`loop.cloud`): 1 trial = 1 remote worker = 1 sealed trial dir.

Contracts under test (real bytes on disk, no mocks mirroring implementation logic):
  * `package_bundle()` ships a deterministic tar.gz holding the contract (single file or a
    multi-file directory) plus the exact `trial_spec.json` a remote `loop run --single-trial`
    consumes.
  * `run_cloud_job()` fans out one worker per trial under `n_concurrent`, returns outcomes in
    trial order, syncs sealed trial dirs back byte-for-byte, and isolates failing workers:
    a raising / result-less worker is sealed `Outcome("error", "infra")` and logged in
    `job.log` while sibling trials run to completion untouched.
  * Provider dispatchers (`daytona`, `aws`, `modal`) lazy-import their SDKs, fail with a
    crisp `InfraError` when the SDK is missing, and always tear down remote resources.
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import io
import json
import shlex
import shutil
import subprocess
import sys
import tarfile
import types
from pathlib import Path
from typing import Any

import pytest

from loop import cloud
from loop.core import InfraError, Outcome, Trial, random_seat, run_trial
from loop.store import EventWriter, read_result, write_result

ROOT = Path(__file__).resolve().parents[1]
SEALED_BID = ROOT / "examples" / "sealed_bid.py"


def _trial(i: int, contract: str = "sealed_bid") -> Trial:
    return Trial(f"t{i:03d}", contract, {}, i, "main",
                 (("seat_0", "policy:random"), ("seat_1", "policy:random")))


def _members(archive: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        return {m.name.removeprefix("./"): tar.extractfile(m).read()  # type: ignore[union-attr]
                for m in tar.getmembers() if m.isfile()}


def _unpack(archive: bytes, dest: Path) -> dict[str, Any]:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        tar.extractall(dest, filter="data")
    return json.loads((dest / "trial_spec.json").read_text(encoding="utf-8"))


def _tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _seal(trial_dir: Path, outcome: Outcome, events: str = '{"seq":0}\n') -> None:
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "events.jsonl").write_text(events, encoding="utf-8")
    write_result(trial_dir, outcome, {"remote": True})


def _sealed_tgz(tmp: Path, outcome: Outcome) -> bytes:
    """What a remote worker leaves behind: a tar.gz of its sealed trial directory."""
    remote = tmp / "remote_trial"
    _seal(remote, outcome)
    (remote / "seats" / "seat_0").mkdir(parents=True)
    (remote / "seats" / "seat_0" / "calls.jsonl").write_text("{}\n", encoding="utf-8")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(remote, arcname=".")
    return buf.getvalue()


# ------------------------------------------------------------------- worker contract


def test_worker_command_is_the_single_trial_cli_contract() -> None:
    assert cloud.worker_command("/w/trial_spec.json", "/w/trial") == [
        "loop", "run", "--single-trial", "/w/trial_spec.json", "--out", "/w/trial"]
    assert cloud.PROVIDERS == ("daytona", "aws", "modal")


def test_import_never_requires_any_cloud_sdk() -> None:
    code = ("import sys\n"
            "for m in ('daytona', 'boto3', 'modal'): sys.modules[m] = None\n"
            "import loop.cloud\n"
            "assert not any(sys.modules.get(m) for m in ('daytona', 'boto3', 'modal'))\n")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# -------------------------------------------------------------------- bundle packaging


def test_bundle_single_file_contract_carries_exact_trial_spec() -> None:
    trial = _trial(7)
    limits = {"trial_timeout_sec": 12.5, "max_turns": 3}
    bundle = cloud.package_bundle(SEALED_BID, trial, limits, stop_at=("round", 2),
                                  initial_state={"env": {"k": [1, 2]}}, unsafe_host_seats=True)
    files = _members(bundle["archive"])
    assert set(files) == {"sealed_bid.py", "trial_spec.json"}
    assert files["sealed_bid.py"] == SEALED_BID.read_bytes()
    spec = json.loads(files["trial_spec.json"])
    assert spec == {"trial": json.loads(json.dumps(dataclasses.asdict(trial))),
                    "contract_relpath": "sealed_bid.py", "limits": limits,
                    "stop_at": ["round", 2], "initial_state": {"env": {"k": [1, 2]}},
                    "unsafe_host_seats": True}
    assert bundle["trial_id"] == "t007"
    # Deterministic: identical inputs give byte-identical archives (cacheable uploads).
    again = cloud.package_bundle(SEALED_BID, trial, limits, stop_at=("round", 2),
                                 initial_state={"env": {"k": [1, 2]}}, unsafe_host_seats=True)
    assert again["archive"] == bundle["archive"]


def test_bundle_defaults_are_explicit_nulls() -> None:
    spec = json.loads(_members(cloud.package_bundle(SEALED_BID, _trial(0), {})["archive"])
                      ["trial_spec.json"])
    assert spec["stop_at"] is None and spec["initial_state"] is None
    assert spec["unsafe_host_seats"] is False and spec["limits"] == {}


def test_bundle_directory_contract_ships_helper_modules(tmp_path: Path) -> None:
    contract = tmp_path / "mygame"
    (contract / "lib").mkdir(parents=True)
    (contract / "helpers.py").write_text("SEATS = ('a', 'b')\n", encoding="utf-8")
    (contract / "lib" / "rules.txt").write_text("rule 1\n", encoding="utf-8")
    (contract / "contract.py").write_text(
        "from helpers import SEATS\nCONTRACT_SEATS = SEATS\n", encoding="utf-8")
    (contract / "__pycache__").mkdir()
    (contract / "__pycache__" / "helpers.cpython-312.pyc").write_bytes(b"\0junk")
    (contract / ".env").write_text("ANTHROPIC_API_KEY=sk-never-shipped\n", encoding="utf-8")
    bundle = cloud.package_bundle(contract, _trial(1, "mygame"), {})
    files = _members(bundle["archive"])
    assert set(files) == {"contract.py", "helpers.py", "lib/rules.txt", "trial_spec.json"}
    remote = tmp_path / "remote"
    spec = _unpack(bundle["archive"], remote)
    assert spec["contract_relpath"] == "contract.py"
    # The unpacked bundle is self-sufficient: the entry imports its sibling helper.
    sys.path.insert(0, str(remote))
    try:
        mod_spec = importlib.util.spec_from_file_location(
            "s7_remote_contract", remote / spec["contract_relpath"])
        assert mod_spec and mod_spec.loader
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
        assert module.CONTRACT_SEATS == ("a", "b")
    finally:
        sys.path.remove(str(remote))
        sys.modules.pop("helpers", None)


def test_bundle_rejects_bad_inputs(tmp_path: Path) -> None:
    (tmp_path / "nocontract").mkdir()
    with pytest.raises(ValueError, match="contract.py"):
        cloud.package_bundle(tmp_path / "nocontract", _trial(0), {})
    with pytest.raises(ValueError):
        cloud.package_bundle(tmp_path / "missing.py", _trial(0), {})
    with pytest.raises(ValueError):
        cloud.package_bundle(SEALED_BID, _trial(0), {}, initial_state={"x": float("nan")})
    with pytest.raises(ValueError):
        cloud.package_bundle(SEALED_BID, dataclasses.replace(_trial(0), trial_id="../evil"), {})


@pytest.mark.parametrize("trial_id", ["job.log", "config.json", "result.json", "result.json.tmp",
                                      "JOB.LOG", "Config.JSON"])
def test_trial_ids_cannot_collide_with_job_level_files(tmp_path: Path, trial_id: str) -> None:
    with pytest.raises(ValueError, match="plain file name"):
        cloud.package_bundle(SEALED_BID, dataclasses.replace(_trial(0), trial_id=trial_id), {})
    for fine in ("job.log.1", "my-config.json", "result", "t000"):
        cloud.package_bundle(SEALED_BID, dataclasses.replace(_trial(0), trial_id=fine), {})


def _tar(members: list[tuple[str, int]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, size in members:
            info = tarfile.TarInfo(name)
            info.size = size
            tar.addfile(info, io.BytesIO(b"\0" * size))
    return buf.getvalue()


def test_unpack_caps_member_count_and_total_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  ) -> None:
    monkeypatch.setattr(cloud, "_MAX_MEMBERS", 3)
    monkeypatch.setattr(cloud, "_MAX_UNPACKED", 100)
    cloud._unpack(_tar([("a", 40), ("b", 40), ("c", 20)]), tmp_path / "ok")  # exactly at the caps
    assert (tmp_path / "ok" / "c").stat().st_size == 20
    with pytest.raises(InfraError, match="oversized"):
        cloud._unpack(_tar([(f"f{i}", 0) for i in range(4)]), tmp_path / "many")
    with pytest.raises(InfraError, match="oversized"):
        cloud._unpack(_tar([("a", 60), ("b", 41)]), tmp_path / "big")
    assert not (tmp_path / "many").exists() and not (tmp_path / "big").exists()  # all or nothing


def test_unpack_default_caps_admit_a_real_trial_dir() -> None:
    assert cloud._MAX_MEMBERS >= 1000 and cloud._MAX_UNPACKED >= 64 * 2**20


# ------------------------------------------------------------------------ job fan-out


async def test_invalid_provider_fails_up_front(tmp_path: Path) -> None:
    called: list[str] = []

    async def worker(bundle: dict[str, Any], out: Path) -> None:
        called.append(bundle["trial_id"])

    job = tmp_path / "job"
    with pytest.raises(ValueError, match="provider"):
        await cloud.run_cloud_job("gcp", SEALED_BID, [_trial(0)], job, worker=worker)
    with pytest.raises(ValueError):
        await cloud.run_cloud_job("modal", SEALED_BID, [_trial(0), _trial(0)], job,
                                  worker=worker)
    with pytest.raises(ValueError):
        await cloud.run_cloud_job("modal", SEALED_BID, [_trial(0)], job, n_concurrent=0,
                                  worker=worker)
    assert called == [] and not job.exists()


async def test_concurrency_is_capped_and_outcomes_keep_trial_order(tmp_path: Path) -> None:
    active, peak, started = 0, 0, []

    async def worker(bundle: dict[str, Any], out: Path) -> None:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        started.append(bundle["trial_id"])
        idx = int(bundle["trial_id"][1:])
        await asyncio.sleep(0.01 * (6 - idx))  # later trials finish first
        active -= 1
        _seal(out, Outcome("completed", metrics={"idx": idx}))

    trials = [_trial(i) for i in range(6)]
    outcomes = await cloud.run_cloud_job("daytona", SEALED_BID, trials, tmp_path / "job",
                                         n_concurrent=2, worker=worker)
    assert peak == 2
    assert sorted(started) == [t.trial_id for t in trials]
    assert [o.metrics["idx"] for o in outcomes] == list(range(6))
    assert all(read_result(tmp_path / "job" / t.trial_id) == o
               for t, o in zip(trials, outcomes, strict=True))


async def test_artifact_sync_is_byte_identical_to_the_remote_trial(tmp_path: Path) -> None:
    remotes: dict[str, Path] = {}

    async def container_worker(bundle: dict[str, Any], out: Path) -> None:
        """Simulates a cloud container: unpack the bundle, run the trial, sync back."""
        box = tmp_path / "container" / bundle["trial_id"]
        spec = _unpack(bundle["archive"], box)
        mod_spec = importlib.util.spec_from_file_location(
            f"s7_{bundle['trial_id']}", box / spec["contract_relpath"])
        assert mod_spec and mod_spec.loader
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
        raw = spec["trial"]
        trial = Trial(**{**raw, "seats": tuple(tuple(s) for s in raw["seats"])})
        remote = box / "trial"
        (remote / "seats").mkdir(parents=True)
        with EventWriter(remote / "events.jsonl") as writer:
            outcome = await run_trial(module.SealedBidEnv(), trial,
                                      {s: random_seat for s, _ in trial.seats}, writer.append,
                                      trial_timeout_sec=spec["limits"]["trial_timeout_sec"])
        write_result(remote, outcome, {"trial": raw})
        remotes[bundle["trial_id"]] = remote
        shutil.copytree(remote, out)

    trials = [_trial(i) for i in range(3)]
    outcomes = await cloud.run_cloud_job("modal", SEALED_BID, trials, tmp_path / "job",
                                         limits={"trial_timeout_sec": 20.0}, n_concurrent=3,
                                         worker=container_worker)
    assert [o.status for o in outcomes] == ["completed"] * 3
    for trial in trials:
        local = tmp_path / "job" / trial.trial_id
        remote_tree = _tree(remotes[trial.trial_id])
        assert {"events.jsonl", "result.json"} <= set(remote_tree)
        assert _tree(local) == remote_tree  # byte-identical, nothing added or rewritten
        assert b'"trial.end"' in remote_tree["events.jsonl"]


async def test_failed_workers_never_drop_or_cancel_siblings(tmp_path: Path) -> None:
    sealed: dict[str, bytes] = {}
    finished: list[str] = []

    async def worker(bundle: dict[str, Any], out: Path) -> None:
        tid = bundle["trial_id"]
        if tid == "t001":
            raise RuntimeError("sandbox quota exceeded")
        if tid == "t002":
            out.mkdir(parents=True)
            (out / "events.jsonl").write_text('{"partial":true}\n', encoding="utf-8")
            return  # exits "cleanly" without a sealed result.json
        if tid == "t004":
            out.mkdir(parents=True)
            (out / "result.json").write_text("{not json", encoding="utf-8")
            return
        await asyncio.sleep(0.05)  # still running while siblings fail
        _seal(out, Outcome("completed", metrics={"tid": tid}))
        sealed[tid] = (out / "result.json").read_bytes()
        finished.append(tid)

    job = tmp_path / "job"
    outcomes = await cloud.run_cloud_job("aws", SEALED_BID, [_trial(i) for i in range(5)], job,
                                         n_concurrent=5, worker=worker)
    assert sorted(finished) == ["t000", "t003"]
    assert [o.status for o in outcomes] == ["completed", "error", "error", "completed", "error"]
    for i in (0, 3):
        assert (job / f"t00{i}" / "result.json").read_bytes() == sealed[f"t00{i}"]
    for i in (1, 2, 4):
        assert outcomes[i].fault == "infra" and outcomes[i].reason
        assert read_result(job / f"t00{i}") == outcomes[i]
    assert "sandbox quota exceeded" in outcomes[1].reason
    assert "result.json" in outcomes[2].reason
    assert (job / "t002" / "events.jsonl").read_text() == '{"partial":true}\n'  # kept as evidence
    log = (job / "job.log").read_text(encoding="utf-8")
    assert "t001" in log and "sandbox quota exceeded" in log and "t002" in log
    assert "t000" not in log and "t003" not in log


async def test_cancelling_the_job_propagates(tmp_path: Path) -> None:
    async def worker(bundle: dict[str, Any], out: Path) -> None:
        await asyncio.sleep(10)

    task = asyncio.ensure_future(cloud.run_cloud_job("modal", SEALED_BID, [_trial(0)],
                                                     tmp_path / "job", worker=worker))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not (tmp_path / "job" / "t000" / "result.json").exists()  # no fake infra seal


# ------------------------------------------------------------ provider dispatchers


@pytest.mark.parametrize("provider,module", [("daytona", "daytona"), ("aws", "boto3"),
                                             ("modal", "modal")])
async def test_missing_sdk_is_a_crisp_infra_error(provider: str, module: str, tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, module, None)  # type: ignore[arg-type]
    for key in ("LOOP_AWS_BUCKET", "LOOP_AWS_JOB_QUEUE", "LOOP_AWS_JOB_DEFINITION"):
        monkeypatch.setenv(key, "x")
    bundle = cloud.package_bundle(SEALED_BID, _trial(0), {})
    with pytest.raises(InfraError, match=f"install.*{module}"):
        await cloud.DISPATCHERS[provider](bundle, tmp_path / "out")
    [outcome] = await cloud.run_cloud_job(provider, SEALED_BID, [_trial(0)], tmp_path / "job")
    assert outcome.status == "error" and outcome.fault == "infra"
    assert module in outcome.reason
    assert read_result(tmp_path / "job" / "t000") == outcome


def _assert_runs_worker_command(script: str) -> None:
    spec, out = f"{cloud.REMOTE_ROOT}/trial_spec.json", f"{cloud.REMOTE_ROOT}/trial"
    assert shlex.join(cloud.worker_command(spec, out)) in script


def _fake_daytona(fs: dict[str, bytes], log: list[Any], trial_tgz: bytes,
                  fail_exec: bool = False) -> types.ModuleType:
    mod = types.ModuleType("daytona")

    class Sandbox:
        def __init__(self) -> None:
            self.fs = types.SimpleNamespace(
                upload_file=lambda data, path: fs.__setitem__(path, data),
                download_file=lambda path: fs[path])
            self.process = types.SimpleNamespace(exec=self._exec)

        def _exec(self, command: str, env: dict[str, str] | None = None,
                  timeout: int | None = None) -> Any:
            log.append(("exec", command, env))
            if fail_exec:
                raise ConnectionError("daytona api down")
            fs[cloud.REMOTE_TRIAL_TGZ] = trial_tgz
            return types.SimpleNamespace(exit_code=0, result="ok")

    class Daytona:
        def create(self, *args: Any, **kwargs: Any) -> Sandbox:
            log.append("create")
            return Sandbox()

        def delete(self, sandbox: Sandbox) -> None:
            log.append("delete")

    mod.Daytona = Daytona  # type: ignore[attr-defined]
    return mod


async def test_daytona_dispatcher_uploads_runs_and_syncs_back(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fs: dict[str, bytes] = {}
    log: list[Any] = []
    tgz = _sealed_tgz(tmp_path, Outcome("completed", metrics={"via": "daytona"}))
    monkeypatch.setitem(sys.modules, "daytona", _fake_daytona(fs, log, tgz))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    [outcome] = await cloud.run_cloud_job("daytona", SEALED_BID, [_trial(0)], tmp_path / "job")
    assert outcome == Outcome("completed", metrics={"via": "daytona"})
    bundle = cloud.package_bundle(SEALED_BID, _trial(0), {})
    assert fs[cloud.REMOTE_BUNDLE] == bundle["archive"]
    _, script, env = log[1]
    _assert_runs_worker_command(script)
    assert env["ANTHROPIC_API_KEY"] == "sk-test"
    assert log[0] == "create" and log[-1] == "delete"
    assert _tree(tmp_path / "job" / "t000") == _tree(tmp_path / "remote_trial")


async def test_daytona_sandbox_is_deleted_even_when_exec_fails(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log: list[Any] = []
    monkeypatch.setitem(sys.modules, "daytona", _fake_daytona({}, log, b"", fail_exec=True))
    [outcome] = await cloud.run_cloud_job("daytona", SEALED_BID, [_trial(0)], tmp_path / "job")
    assert outcome.fault == "infra" and "daytona api down" in outcome.reason
    assert log[-1] == "delete"


def _fake_modal(fs: dict[str, bytes], log: list[Any], trial_tgz: bytes) -> types.ModuleType:
    mod = types.ModuleType("modal")

    class Sandbox:
        def __init__(self) -> None:
            self.filesystem = types.SimpleNamespace(
                write_bytes=lambda data, path: fs.__setitem__(path, data),
                read_bytes=lambda path: fs[path],
            )

        @staticmethod
        def create(*args: Any, **kwargs: Any) -> Sandbox:
            log.append(("create", kwargs))
            return Sandbox()

        def exec(self, *args: str, **kwargs: Any) -> Any:
            log.append(("exec", args))
            fs[cloud.REMOTE_TRIAL_TGZ] = trial_tgz
            return types.SimpleNamespace(wait=lambda: None, returncode=0)

        def terminate(self) -> None:
            log.append("terminate")

    class Image:
        @staticmethod
        def debian_slim(*args: Any, **kwargs: Any) -> Image:
            return Image()

        def pip_install(self, *pkgs: str) -> Image:
            return self

    mod.Sandbox = Sandbox  # type: ignore[attr-defined]
    mod.Image = Image  # type: ignore[attr-defined]
    mod.App = types.SimpleNamespace(lookup=lambda name, create_if_missing=False: name)  # type: ignore[attr-defined]
    mod.Secret = types.SimpleNamespace(from_dict=lambda d: ("secret", dict(d)))  # type: ignore[attr-defined]
    return mod


async def test_modal_dispatcher_uploads_runs_syncs_and_terminates(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fs: dict[str, bytes] = {}
    log: list[Any] = []
    tgz = _sealed_tgz(tmp_path, Outcome("void", reason="no bids"))
    monkeypatch.setitem(sys.modules, "modal", _fake_modal(fs, log, tgz))
    [outcome] = await cloud.run_cloud_job("modal", SEALED_BID, [_trial(0)], tmp_path / "job")
    assert outcome == Outcome("void", reason="no bids")
    assert fs[cloud.REMOTE_BUNDLE] == cloud.package_bundle(SEALED_BID, _trial(0), {})["archive"]
    [args] = [e[1] for e in log if isinstance(e, tuple) and e[0] == "exec"]
    script = args[-1]
    _assert_runs_worker_command(script)
    assert log[-1] == "terminate"
    assert _tree(tmp_path / "job" / "t000") == _tree(tmp_path / "remote_trial")


def _fake_boto3(store: dict[str, bytes], log: list[Any], trial_tgz: bytes,
                final: str = "SUCCEEDED") -> types.ModuleType:
    mod = types.ModuleType("boto3")
    polls = {"n": 0}

    class S3:
        def put_object(self, Bucket: str, Key: str, Body: bytes) -> None:
            store[f"{Bucket}/{Key}"] = Body

        def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
            return {"Body": io.BytesIO(store[f"{Bucket}/{Key}"])}

        def delete_object(self, Bucket: str, Key: str) -> None:
            log.append(("s3-delete", Key))
            store.pop(f"{Bucket}/{Key}", None)

    class Batch:
        def submit_job(self, **kwargs: Any) -> dict[str, str]:
            log.append(("submit", kwargs))
            return {"jobId": "job-1"}

        def describe_jobs(self, jobs: list[str]) -> dict[str, Any]:
            polls["n"] += 1
            if polls["n"] < 3:
                return {"jobs": [{"status": "RUNNING"}]}
            if final == "SUCCEEDED":
                [bundle_key] = [k for k in store if k.endswith("bundle.tgz")]
                store[bundle_key.replace("bundle.tgz", "trial.tgz")] = trial_tgz
            return {"jobs": [{"status": final, "statusReason": "spot reclaimed"}]}

        def terminate_job(self, jobId: str, reason: str) -> None:
            log.append(("terminate", jobId))

    clients = {"s3": S3(), "batch": Batch()}
    mod.client = lambda name, **kw: clients[name]  # type: ignore[attr-defined]
    return mod


async def test_aws_dispatcher_runs_batch_job_via_s3_and_cleans_up(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store: dict[str, bytes] = {}
    log: list[Any] = []
    tgz = _sealed_tgz(tmp_path, Outcome("completed", metrics={"via": "aws"}))
    monkeypatch.setitem(sys.modules, "boto3", _fake_boto3(store, log, tgz))
    monkeypatch.setattr(cloud, "POLL_SEC", 0.0)
    monkeypatch.setenv("LOOP_AWS_BUCKET", "bkt")
    monkeypatch.setenv("LOOP_AWS_JOB_QUEUE", "q")
    monkeypatch.setenv("LOOP_AWS_JOB_DEFINITION", "jd")
    [outcome] = await cloud.run_cloud_job("aws", SEALED_BID, [_trial(0)], tmp_path / "job")
    assert outcome == Outcome("completed", metrics={"via": "aws"})
    [(_, submit)] = [e for e in log if e[0] == "submit"]
    assert submit["jobQueue"] == "q" and submit["jobDefinition"] == "jd"
    script = submit["containerOverrides"]["command"][-1]
    _assert_runs_worker_command(script)
    assert "s3://bkt/" in script
    assert store == {}  # bundle and trial archives deleted from S3
    assert not any(e[0] == "terminate" for e in log if isinstance(e, tuple))
    assert _tree(tmp_path / "job" / "t000") == _tree(tmp_path / "remote_trial")


async def test_aws_failed_batch_job_and_missing_config_are_infra(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store: dict[str, bytes] = {}
    log: list[Any] = []
    monkeypatch.setitem(sys.modules, "boto3", _fake_boto3(store, log, b"", final="FAILED"))
    monkeypatch.setattr(cloud, "POLL_SEC", 0.0)
    monkeypatch.delenv("LOOP_AWS_BUCKET", raising=False)
    bundle = cloud.package_bundle(SEALED_BID, _trial(0), {})
    with pytest.raises(InfraError, match="LOOP_AWS_BUCKET"):
        await cloud.DISPATCHERS["aws"](bundle, tmp_path / "out")
    monkeypatch.setenv("LOOP_AWS_BUCKET", "bkt")
    monkeypatch.setenv("LOOP_AWS_JOB_QUEUE", "q")
    monkeypatch.setenv("LOOP_AWS_JOB_DEFINITION", "jd")
    [outcome] = await cloud.run_cloud_job("aws", SEALED_BID, [_trial(0)], tmp_path / "job")
    assert outcome.fault == "infra" and "FAILED" in outcome.reason
    assert "spot reclaimed" in outcome.reason
    assert store == {}


@pytest.mark.parametrize("kind", ["traversal", "absolute", "symlink", "hardlink"])
def test_unpack_refuses_tarslip_and_links(tmp_path: Path, kind: str) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        if kind == "traversal":
            info = tarfile.TarInfo("../escape.txt")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        elif kind == "absolute":
            info = tarfile.TarInfo("/etc/passwd")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        elif kind == "symlink":
            info = tarfile.TarInfo("link")
            info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tar.addfile(info)
        else:
            info = tarfile.TarInfo("hlink")
            info.type, info.linkname = tarfile.LNKTYPE, "events.jsonl"
            tar.addfile(info)
    with pytest.raises(InfraError):
        cloud._unpack(buf.getvalue(), tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_bundle_skips_symlinks_and_runs_and_worker_env_drops_control_keys(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    secret = tmp_path / "host_secret.txt"
    secret.write_text("TOP_SECRET", encoding="utf-8")
    cdir = tmp_path / "my_contract"
    (cdir / "runs" / "old").mkdir(parents=True)
    (cdir / "contract.py").write_text("# ok\n", encoding="utf-8")
    (cdir / "runs" / "old" / "events.jsonl").write_text("stale\n", encoding="utf-8")
    (cdir / "leak.txt").symlink_to(secret)
    bundle = cloud.package_bundle(cdir, _trial(0), {})
    with tarfile.open(fileobj=io.BytesIO(bundle["archive"]), mode="r:gz") as tar:
        names = tar.getnames()
    assert "contract.py" in names and "leak.txt" not in names
    assert not any(n.startswith("runs/") for n in names)
    monkeypatch.setenv("DAYTONA_API_KEY", "daytona-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-secret")
    monkeypatch.setenv("LOOP_AWS_BUCKET", "bkt")
    monkeypatch.setenv("LOOP_MCP_PUBLIC_URL", "https://mcp.example")
    wenv = cloud._worker_env()
    assert "DAYTONA_API_KEY" not in wenv and "LOOP_AWS_BUCKET" not in wenv
    assert wenv["ANTHROPIC_API_KEY"] == "ant-secret"
    assert "LOOP_MCP_PUBLIC_URL" not in wenv  # MCP bridge settings are local, never forwarded


async def test_aws_cancellation_terminates_job_and_cleans_s3(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store: dict[str, bytes] = {}
    log: list[Any] = []
    mod = _fake_boto3(store, log, b"", final="RUNNING")
    monkeypatch.setitem(sys.modules, "boto3", mod)
    monkeypatch.setattr(cloud, "POLL_SEC", 0.05)
    monkeypatch.setenv("LOOP_AWS_BUCKET", "bkt")
    monkeypatch.setenv("LOOP_AWS_JOB_QUEUE", "q")
    monkeypatch.setenv("LOOP_AWS_JOB_DEFINITION", "jd")
    coro = cloud.run_cloud_job("aws", SEALED_BID, [_trial(0)], tmp_path / "j")
    task = asyncio.ensure_future(coro)
    await asyncio.sleep(0.03)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert any(e[0] == "terminate" for e in log if isinstance(e, tuple))
    assert store == {}


# ------------------------------------------------------------ v0.2.1 worker env allowlist

_FORWARDED = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "OPENAI_BASE_URL",
              "OPENAI_ORG_ID", "GEMINI_API_KEY", "GOOGLE_API_KEY", "HF_TOKEN",
              "HUGGINGFACE_HUB_TOKEN", "AZURE_API_KEY", "AZURE_API_BASE", "AZURE_API_VERSION",
              "PERPLEXITYAI_API_KEY", "TOGETHERAI_API_KEY", "REPLICATE_API_TOKEN",
              "VERTEXAI_PROJECT", "LOOP_SAFE_TUNING")
_WITHHELD = ("STRIPE_API_KEY", "GITHUB_API_KEY", "DAYTONA_API_KEY", "MODAL_TOKEN_SECRET",
             "AWS_SECRET_ACCESS_KEY", "AZURE_STORAGE_SAS_URL", "AZURE_COSMOS_API_KEY",
             "LOOP_AWS", "LOOP_AWS_BUCKET", "LOOP_WORKER", "LOOP_WORKER_PIP", "FOO_API_KEY",
             "LOOP_MCP", "LOOP_MCP_HOST", "LOOP_MCP_PUBLIC_URL", "loop_mcp_token")


def test_worker_env_forwards_only_model_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOOP_WORKER_ENV", raising=False)
    for key in _FORWARDED + _WITHHELD:
        monkeypatch.setenv(key, f"v-{key}")
    wenv = cloud._worker_env()
    assert {k: wenv.get(k) for k in _FORWARDED} == {k: f"v-{k}" for k in _FORWARDED}
    assert not set(_WITHHELD) & set(wenv)


def test_worker_env_opt_in_via_loop_worker_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUSTOM_KEY", "c")
    monkeypatch.setenv("MY_CUSTOM_API_KEY", "m")
    monkeypatch.setenv("STRIPE_API_KEY", "s")
    monkeypatch.setenv("LOOP_WORKER_ENV", "CUSTOM_KEY, MY_CUSTOM_API_KEY")
    wenv = cloud._worker_env()
    assert wenv["CUSTOM_KEY"] == "c" and wenv["MY_CUSTOM_API_KEY"] == "m"
    assert "STRIPE_API_KEY" not in wenv and "LOOP_WORKER_ENV" not in wenv and "" not in wenv
