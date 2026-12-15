"""100% cloud orchestration: 1 trial = 1 remote `loop run --single-trial` worker."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import gzip
import importlib
import io
import json
import os
import re
import shlex
import shutil
import tarfile
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from loop import __version__
from loop.core import InfraError, Outcome, Trial
from loop.store import log_line, read_result, write_result

SPEC_FILE, REMOTE_ROOT = "trial_spec.json", "/tmp/loop"  # a sandbox per worker: no clashes
REMOTE_BUNDLE, REMOTE_TRIAL_TGZ = "/tmp/loop-bundle.tgz", "/tmp/loop-trial.tgz"
WORKER_TIMEOUT_SEC, POLL_SEC, _DONE = 3600, 5.0, ("SUCCEEDED", "FAILED")  # POLL_SEC: AWS Batch
_TRIAL_ID = re.compile(r"(?!(?:job\.log|config\.json|result\.json(?:\.tmp)?)$)"  # job files
                       r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", re.I)  # else one safe path component
_MAX_MEMBERS, _MAX_UNPACKED = 5000, 256 * 2**20  # a trial dir is small: cap what a worker returns
_WORKER_ENV = re.compile(  # allowlisted model-provider keys/endpoints + non-control LOOP_*
    r"LOOP_(?!(?:AWS|WORKER|MCP)(?:_|$))\w+|GOOGLE_API_KEY|HF_TOKEN|HUGGINGFACE_HUB_TOKEN"
    r"|ANTHROPIC_AUTH_TOKEN|REPLICATE_API_TOKEN|OPENAI_(ORG_ID|PROJECT|API_VERSION)"
    r"|AZURE_(OPENAI_)?API_(KEY|BASE|VERSION)|AZURE_OPENAI_ENDPOINT|VERTEXAI_(PROJECT|LOCATION)"
    r"|(ANTHROPIC|OPENAI|GEMINI|DEEPSEEK|XAI|TOGETHER|TOGETHERAI|GROQ|MISTRAL|COHERE|OPENROUTER"
    r"|FIREWORKS|PERPLEXITY|PERPLEXITYAI|CEREBRAS|NVIDIA_NIM|REPLICATE|HUGGINGFACE|LITELLM)"
    r"_(API_KEY|BASE_URL|API_BASE|API_URL|ENDPOINT)")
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
    rel = {p.relative_to(path): p for p in sorted(path.rglob("*"))
           if p.is_file() and not p.is_symlink()}
    return {r.as_posix(): p for r, p in rel.items()
            if r.parts[0] != "runs"
            and not any(x.startswith(".") or x == "__pycache__" for x in r.parts)}, "contract.py"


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
                if (outcome := read_result(trial_dir)) is not None:
                    return outcome
                failure = "worker exited without a sealed result.json"
            except Exception as exc:  # isolation: one broken worker never sinks the job
                failure = f"{type(exc).__name__}: {exc}"
        log_line(job_dir, f"{bundle['trial_id']} {provider} worker failed: {failure}")
        trial_dir.mkdir(parents=True, exist_ok=True)
        for name in ("result.json", "result.json.tmp"):  # a worker may have left dirs there
            shutil.rmtree(trial_dir / name, ignore_errors=True)  # (files and links are kept)
        outcome = Outcome("error", "infra", reason=f"cloud {provider} worker: {failure}")
        write_result(trial_dir, outcome, {"cloud": provider, "trial": bundle["spec"]["trial"]})
        return outcome

    async with asyncio.TaskGroup() as tg:
        tasks = [tg.create_task(one(b)) for b in bundles]
    return [t.result() for t in tasks]


def _sdk(module: str) -> Any:
    """Provider SDKs are optional extras, imported only when that provider runs a trial."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise InfraError(f"cloud backend needs optional dependency: pip install {module}") from exc


def _setting(key: str, default: str | None = None) -> str:
    if not (value := os.environ.get(key, default)):
        raise InfraError(f"set {key} to run cloud trials")
    return value


def _worker_env() -> dict[str, str]:  # allowlisted + `LOOP_WORKER_ENV=A,B` opt-ins only
    opt_in = {n.strip() for n in os.environ.get("LOOP_WORKER_ENV", "").split(",") if n.strip()}
    return {k: v for k, v in os.environ.items() if _WORKER_ENV.fullmatch(k) or k in opt_in}


def _remote_script(fetch: str = "", push: str = "") -> str:
    """Unpack the bundle, run the trial, then tar the trial dir even if the run failed."""
    run = shlex.join(worker_command(f"{REMOTE_ROOT}/{SPEC_FILE}", f"{REMOTE_ROOT}/trial"))
    pip = shlex.join(shlex.split(_setting("LOOP_WORKER_PIP", f"loops-cli=={__version__}")))
    steps = [f"mkdir -p {REMOTE_ROOT}", fetch, f"tar xzf {REMOTE_BUNDLE} -C {REMOTE_ROOT}",
             f"(command -v loop >/dev/null || pip install -q {pip})", f"cd {REMOTE_ROOT}",
             f"{{ {run}; tar czf {REMOTE_TRIAL_TGZ} -C {REMOTE_ROOT}/trial .; }}", push]
    return " && ".join(s for s in steps if s)


async def _quiet(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> None:
    with contextlib.suppress(Exception):
        await asyncio.to_thread(fn, *args, **kwargs)


def _unpack(archive: bytes, out_dir: Path) -> None:
    """Safely extract regular files/dirs only (guards CVE-2025-4517, symlinks, absolute paths)."""
    root, total = out_dir.resolve(), 0  # (created by the first member, never for an empty tar)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        targets: list[tuple[tarfile.TarInfo, Path]] = []
        for m in tar:  # lazily: a bomb is refused before it is ever listed in full
            dest, total = (root / m.name).resolve(), total + m.size
            if (len(targets) >= _MAX_MEMBERS or total > _MAX_UNPACKED
                    or not (m.isreg() or m.isdir()) or m.name.startswith("/") or "\\" in m.name
                    or ".." in Path(m.name).parts or not dest.is_relative_to(root)
                    or (m.isreg() and dest == root)):
                raise InfraError(f"refusing unsafe or oversized tar member: {m.name!r}")
            targets.append((m, dest))
        for m, dest in targets:
            (dest if m.isdir() else dest.parent).mkdir(parents=True, exist_ok=True)
            if m.isreg():
                dest.write_bytes(tar.extractfile(m).read())  # type: ignore[union-attr]


async def _via_sandbox(out_dir: Path, close: Callable[[], Any], *steps: Callable[[], Any]) -> None:
    """Run `upload, run, download` in one sandbox; always `close` it, then unpack the trial."""
    try:
        archive = [await asyncio.to_thread(step) for step in steps][-1]
    finally:
        await _quiet(close)
    _unpack(archive, out_dir)


async def _run_daytona(bundle: dict[str, Any], out_dir: Path) -> None:
    client = await asyncio.to_thread(_sdk("daytona").Daytona)
    sandbox = await asyncio.to_thread(client.create)
    await _via_sandbox(
        out_dir, lambda: client.delete(sandbox),
        lambda: sandbox.fs.upload_file(bundle["archive"], REMOTE_BUNDLE),
        lambda: sandbox.process.exec(f"bash -c {shlex.quote(_remote_script())}",
                                     env=_worker_env(), timeout=WORKER_TIMEOUT_SEC),
        lambda: sandbox.fs.download_file(REMOTE_TRIAL_TGZ))


async def _run_modal(bundle: dict[str, Any], out_dir: Path) -> None:
    modal = _sdk("modal")
    pkgs = shlex.split(_setting("LOOP_WORKER_PIP", f"loops-cli=={__version__}"))
    sandbox = await asyncio.to_thread(
        modal.Sandbox.create, app=modal.App.lookup("loop-cloud", create_if_missing=True),
        image=modal.Image.debian_slim().pip_install(*pkgs),
        secrets=[modal.Secret.from_dict(_worker_env())], timeout=WORKER_TIMEOUT_SEC)
    await _via_sandbox(
        out_dir, sandbox.terminate,
        lambda: sandbox.filesystem.write_bytes(bundle["archive"], REMOTE_BUNDLE),
        lambda: sandbox.exec("bash", "-c", _remote_script()).wait(),
        lambda: sandbox.filesystem.read_bytes(REMOTE_TRIAL_TGZ))


async def _run_aws(bundle: dict[str, Any], out_dir: Path) -> None:
    """AWS Batch job per trial; the bundle and the sealed trial travel through S3."""
    boto3 = _sdk("boto3")
    bucket, queue, definition = (_setting(f"LOOP_AWS_{k}")
                                 for k in ("BUCKET", "JOB_QUEUE", "JOB_DEFINITION"))
    prefix = f"loop-cloud/{bundle['trial_id']}-{uuid.uuid4().hex[:12]}/"
    u = f"s3://{bucket}/{prefix}"
    script = _remote_script(fetch=f"aws s3 cp {shlex.quote(u + 'bundle.tgz')} {REMOTE_BUNDLE}",
                            push=f"aws s3 cp {REMOTE_TRIAL_TGZ} {shlex.quote(u + 'trial.tgz')}")
    s3, batch = boto3.client("s3"), boto3.client("batch")
    job_id, job = None, {"status": "SUBMITTED"}
    try:
        await asyncio.to_thread(s3.put_object, Bucket=bucket, Key=f"{prefix}bundle.tgz",
                                Body=bundle["archive"])
        job_id = (await asyncio.to_thread(
            batch.submit_job, jobName=f"loop-{bundle['trial_id'].replace('.', '-')}"[:128],
            jobQueue=queue, jobDefinition=definition,
            containerOverrides={"command": ["bash", "-c", script], "environment": [
                {"name": k, "value": v} for k, v in _worker_env().items()]},
            timeout={"attemptDurationSeconds": WORKER_TIMEOUT_SEC}))["jobId"]
        while (job := (await asyncio.to_thread(
                batch.describe_jobs, jobs=[job_id]))["jobs"][0])["status"] not in _DONE:
            await asyncio.sleep(POLL_SEC)
        if job["status"] == "FAILED":
            raise InfraError(f"aws batch job {job_id} FAILED: {job.get('statusReason', '')}")
        obj = await asyncio.to_thread(s3.get_object, Bucket=bucket, Key=f"{prefix}trial.tgz")
        archive = await asyncio.to_thread(obj["Body"].read)
    finally:
        if job_id is not None and job["status"] not in _DONE:
            await _quiet(batch.terminate_job, jobId=job_id, reason="loop cloud worker aborted")
        for name in ("bundle.tgz", "trial.tgz"):
            await _quiet(s3.delete_object, Bucket=bucket, Key=f"{prefix}{name}")
    _unpack(archive, out_dir)


DISPATCHERS: dict[str, WorkerFn] = {"daytona": _run_daytona, "aws": _run_aws, "modal": _run_modal}
PROVIDERS = tuple(DISPATCHERS)
