"""100% cloud orchestration: 1 trial = 1 remote `loop run --single-trial` worker, whose
sealed trial dir syncs back to `<job_dir>/<trial_id>/`; a worker that crashes or never seals
becomes a sealed `Outcome("error", "infra")` in `job.log`, never a lost or cancelled sibling."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import gzip
import importlib
import io
import json
import os
import re
import shlex
import tarfile
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from loop.core import InfraError, Outcome, Trial
from loop.store import log_line, read_result, write_result

PROVIDERS = ("daytona", "aws", "modal")
SPEC_FILE = "trial_spec.json"
REMOTE_ROOT = "/tmp/loop"  # each worker is its own sandbox, so fixed paths never collide
REMOTE_BUNDLE, REMOTE_TRIAL_TGZ = "/tmp/loop-bundle.tgz", "/tmp/loop-trial.tgz"
WORKER_TIMEOUT_SEC, POLL_SEC, _DONE = 3600, 5.0, ("SUCCEEDED", "FAILED")  # POLL_SEC: AWS Batch
_TRIAL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")  # one safe path component

WorkerFn = Callable[[dict[str, Any], Path], Awaitable[None]]


def worker_command(spec_path: str, out_dir: str) -> list[str]:
    """The argv every remote worker runs: one trial in, one sealed trial directory out."""
    return ["loop", "run", "--single-trial", spec_path, "--out", out_dir]


def _contract_files(path: Path) -> tuple[dict[str, Path], str]:
    """A lone file, or a directory entered via `contract.py` (minus dotfiles, `__pycache__`)."""
    if path.is_file():
        return {path.name: path}, path.name
    if not (path / "contract.py").is_file():
        raise ValueError(f"contract must be a file or a directory with contract.py: {path}")
    rel = {p.relative_to(path): p for p in sorted(path.rglob("*")) if p.is_file()}
    return {r.as_posix(): p for r, p in rel.items()
            if not any(x.startswith(".") or x == "__pycache__" for x in r.parts)}, "contract.py"


def _archive(files: dict[str, tuple[bytes, int]]) -> bytes:
    """A deterministic tar.gz: sorted names, zeroed mtimes and owners."""
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, (data, mode) in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), mode
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def package_bundle(contract_path: Path, trial: Trial, limits: dict[str, Any], *,
                   stop_at: tuple[str, Any] | None = None, unsafe_host_seats: bool = False,
                   initial_state: dict[str, Any] | None = None) -> dict[str, Any]:
    """`{trial_id, spec, archive}`: tar.gz of the contract + `trial_spec.json` (paths relative)."""
    if not _TRIAL_ID.fullmatch(trial.trial_id):
        raise ValueError(f"trial_id must be a plain file name, got {trial.trial_id!r}")
    sources, entry = _contract_files(Path(contract_path))
    spec = {"trial": dataclasses.asdict(trial), "contract_relpath": entry, "limits": limits,
            "stop_at": None if stop_at is None else list(stop_at),
            "initial_state": initial_state, "unsafe_host_seats": unsafe_host_seats}
    text = json.dumps(spec, sort_keys=True, indent=2, allow_nan=False)  # NaN -> ValueError
    files = {name: (p.read_bytes(), p.stat().st_mode & 0o755) for name, p in sources.items()}
    files[SPEC_FILE] = (text.encode("utf-8"), 0o644)  # the spec always wins a name clash
    return {"trial_id": trial.trial_id, "spec": json.loads(text), "archive": _archive(files)}


async def run_cloud_job(provider: str, contract_path: Path, trials: list[Trial], job_dir: Path,
                        *, limits: dict[str, Any] | None = None, n_concurrent: int = 1,
                        stop_at: tuple[str, Any] | None = None, unsafe_host_seats: bool = False,
                        initial_state: dict[str, Any] | None = None,
                        worker: WorkerFn | None = None) -> list[Outcome]:
    """1 remote worker per trial, `n_concurrent` at once; outcomes come back in trial order."""
    if provider not in PROVIDERS or n_concurrent < 1:
        raise ValueError(f"bad provider {provider!r} (not in {PROVIDERS}) or n_concurrent<1")
    if len({t.trial_id for t in trials}) != len(trials):
        raise ValueError("trial ids must be unique within a job")
    bundles = [package_bundle(contract_path, t, limits or {}, stop_at=stop_at,
                              initial_state=initial_state, unsafe_host_seats=unsafe_host_seats)
               for t in trials]
    dispatch, gate = worker or DISPATCHERS[provider], asyncio.Semaphore(n_concurrent)
    job_dir.mkdir(parents=True, exist_ok=True)

    async def one(bundle: dict[str, Any]) -> Outcome:
        trial_dir = job_dir / bundle["trial_id"]
        async with gate:
            try:
                await dispatch(bundle, trial_dir)
                outcome = read_result(trial_dir)
                failure = "worker exited without a sealed result.json"
            except Exception as exc:  # isolation: one broken worker never sinks the job
                outcome, failure = None, f"{type(exc).__name__}: {exc}"
        if outcome is not None:
            return outcome
        log_line(job_dir, f"{bundle['trial_id']} {provider} worker failed: {failure}")
        trial_dir.mkdir(parents=True, exist_ok=True)
        outcome = Outcome("error", "infra", reason=f"cloud {provider} worker: {failure}")
        write_result(trial_dir, outcome, {"cloud": provider, "trial": bundle["spec"]["trial"]})
        return outcome

    return list(await asyncio.gather(*(one(b) for b in bundles)))


def _sdk(module: str) -> Any:
    """Provider SDKs are optional extras, imported only when that provider runs a trial."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise InfraError(f"cloud backend needs optional dependency: pip install {module}") from exc


def _setting(key: str, default: str | None = None) -> str:
    if not (value := os.environ.get(key, default)):
        raise InfraError(f"set {key} to run trials with --cloud aws")
    return value


def _worker_env() -> dict[str, str]:  # what the remote referee and seats need
    return {k: v for k, v in os.environ.items() if k.endswith("_API_KEY") or k.startswith("LOOP_")}


def _remote_script(fetch: str = "", push: str = "") -> str:
    """Unpack the bundle, run the trial, then tar the trial dir even if the run failed."""
    run = shlex.join(worker_command(f"{REMOTE_ROOT}/{SPEC_FILE}", f"{REMOTE_ROOT}/trial"))
    pip = shlex.quote(_setting("LOOP_WORKER_PIP", "loops-cli"))
    setup = [f"mkdir -p {REMOTE_ROOT}", fetch, f"tar xzf {REMOTE_BUNDLE} -C {REMOTE_ROOT}",
             f"(command -v loop >/dev/null || pip install -q {pip})",
             f"cd {REMOTE_ROOT}"]
    script = " && ".join(s for s in setup if s)
    return f"{script} && {{ {run}; tar czf {REMOTE_TRIAL_TGZ} -C {REMOTE_ROOT}/trial .; }}; {push}"


def _unpack(archive: bytes, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        tar.extractall(out_dir, filter="data")  # refuses absolute paths and `..` escapes


def _run_daytona(bundle: dict[str, Any], out_dir: Path) -> None:
    client = _sdk("daytona").Daytona()
    sandbox = client.create()
    try:
        sandbox.fs.upload_file(bundle["archive"], REMOTE_BUNDLE)
        sandbox.process.exec(f"bash -c {shlex.quote(_remote_script())}", env=_worker_env(),
                             timeout=WORKER_TIMEOUT_SEC)
        _unpack(sandbox.fs.download_file(REMOTE_TRIAL_TGZ), out_dir)
    finally:
        client.delete(sandbox)


def _run_modal(bundle: dict[str, Any], out_dir: Path) -> None:
    modal = _sdk("modal")
    sandbox = modal.Sandbox.create(
        app=modal.App.lookup("loop-cloud", create_if_missing=True),
        image=modal.Image.debian_slim().pip_install(_setting("LOOP_WORKER_PIP", "loops-cli")),
        secrets=[modal.Secret.from_dict(_worker_env())], timeout=WORKER_TIMEOUT_SEC)
    try:
        with sandbox.open(REMOTE_BUNDLE, "wb") as f:
            f.write(bundle["archive"])
        sandbox.exec("bash", "-c", _remote_script()).wait()
        with sandbox.open(REMOTE_TRIAL_TGZ, "rb") as f:
            archive = f.read()
    finally:
        sandbox.terminate()
    _unpack(archive, out_dir)


def _run_aws(bundle: dict[str, Any], out_dir: Path) -> None:
    """AWS Batch job per trial; the bundle and the sealed trial travel through S3."""
    boto3 = _sdk("boto3")
    bucket, queue, definition = (_setting(f"LOOP_AWS_{k}")
                                 for k in ("BUCKET", "JOB_QUEUE", "JOB_DEFINITION"))
    prefix = f"loop-cloud/{bundle['trial_id']}-{uuid.uuid4().hex[:12]}/"
    url, job_id, job = f"s3://{bucket}/{prefix}", None, {"status": "SUBMITTED"}
    s3, batch = boto3.client("s3"), boto3.client("batch")
    s3.put_object(Bucket=bucket, Key=f"{prefix}bundle.tgz", Body=bundle["archive"])
    script = _remote_script(fetch=f"aws s3 cp {url}bundle.tgz {REMOTE_BUNDLE}",
                            push=f"aws s3 cp {REMOTE_TRIAL_TGZ} {url}trial.tgz")
    try:
        job_id = batch.submit_job(
            jobName=f"loop-{bundle['trial_id']}"[:128], jobQueue=queue, jobDefinition=definition,
            containerOverrides={"command": ["bash", "-c", script], "environment": [
                {"name": k, "value": v} for k, v in _worker_env().items()]},
            timeout={"attemptDurationSeconds": WORKER_TIMEOUT_SEC})["jobId"]
        while (job := batch.describe_jobs(jobs=[job_id])["jobs"][0])["status"] not in _DONE:
            time.sleep(POLL_SEC)
        if job["status"] == "FAILED":
            raise InfraError(f"aws batch job {job_id} FAILED: {job.get('statusReason', '')}")
        _unpack(s3.get_object(Bucket=bucket, Key=f"{prefix}trial.tgz")["Body"].read(), out_dir)
    finally:
        if job_id is not None and job["status"] not in _DONE:
            batch.terminate_job(jobId=job_id, reason="loop cloud worker aborted")
        for name in ("bundle.tgz", "trial.tgz"):
            s3.delete_object(Bucket=bucket, Key=f"{prefix}{name}")


DISPATCHERS: dict[str, WorkerFn] = {  # blocking SDK calls run off the event loop
    name: functools.partial(asyncio.to_thread, run)
    for name, run in (("daytona", _run_daytona), ("aws", _run_aws), ("modal", _run_modal))}
