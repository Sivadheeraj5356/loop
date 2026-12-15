"""S1 red end-to-end tests: 2-seat simultaneous sealed-bid hidden-info contract via the real CLI.

API: `examples/sealed_bid.py` defines `SealedBidEnv()` (an `Environment`; `seats()` -> two
`SeatSpec("seat_0"|"seat_1", "bidder")`; one `bid` action `{"amount": int}`; each seat gets a
`private.valuation` event `vis=(seat_id,)` with int `valuation` and a unique `canary` string
(len >= 8) drawn from `ctx.rng`). CLI (the venv `loop` script, cwd = job root):
`loop run <path> -s 2@policy:random --seed 42 [--quiet]` writes `./jobs/<job>/<trial>/` with
`events.jsonl`, sealed `result.json`, `seats/<seat_id>/`; non-quiet prints a `Next:` hint.
`loop inspect <job|latest> [--lens public|seat:<id>|kernel] [--json]` prints one JSON object
`{"job", "lens", "trials": [{"trial_id", "result", "events": [...redacted...], "calls":
{seat_id: [rows]}}]}`; `calls` holds `seats/<id>/calls.jsonl` only for `seat:<id>` or `kernel`.
Invalid lens -> nonzero exit. In-process: `run_trial(SealedBidEnv(), trial, runners, sink)`.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

RED = pytest.mark.xfail(strict=True, reason="S1 red test")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "sealed_bid.py"
LOOP = Path(sys.executable).parent / "loop"
LENSES = ("public", "seat:seat_0", "seat:seat_1", "kernel")
CALLS_CANARY = "CALLS_CANARY_S0_d41d8"


def _loop(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([str(LOOP), *args], cwd=cwd, capture_output=True, text=True,
                          timeout=120)
    if check:
        assert proc.returncode == 0, f"loop {args} failed:\n{proc.stdout}\n{proc.stderr}"
    return proc


def _inspect(cwd: Path, lens: str) -> tuple[dict, str]:
    out = _loop(cwd, "inspect", "latest", "--lens", lens, "--json").stdout
    return json.loads(out), out


def _contains_key(obj: Any, key: str) -> bool:
    if isinstance(obj, dict):
        return key in obj or any(_contains_key(v, key) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_key(v, key) for v in obj)
    return False


def _canaries(kernel: dict) -> dict[str, str]:
    deals = [e for e in kernel["trials"][0]["events"] if e["kind"] == "private.valuation"]
    found = {e["seat"]: e["data"]["canary"] for e in deals}
    assert set(found) == {"seat_0", "seat_1"} and found["seat_0"] != found["seat_1"]
    assert all(isinstance(c, str) and len(c) >= 8 for c in found.values())
    return found


@pytest.fixture(scope="module")
def job_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("e2e")
    _loop(root, "run", str(EXAMPLE), "-s", "2@policy:random", "--seed", "42", "--quiet")
    trial_dirs = [p.parent for p in (root / "jobs").rglob("result.json")]
    assert len(trial_dirs) == 1
    calls = trial_dirs[0] / "seats" / "seat_0" / "calls.jsonl"
    calls.parent.mkdir(parents=True, exist_ok=True)
    calls.write_text(json.dumps({"request": {"canary": CALLS_CANARY}}) + "\n")
    return root


@RED
def test_run_seals_a_completed_trial(job_root: Path) -> None:
    (result,) = list((job_root / "jobs").rglob("result.json"))
    data = json.loads(result.read_text())
    assert data["status"] == "completed" and data["fault"] is None
    assert (result.parent / "events.jsonl").exists()


@RED
@pytest.mark.parametrize("lens", LENSES)
def test_inspect_every_lens_has_contiguous_seq_and_envelope(job_root: Path, lens: str) -> None:
    view, _ = _inspect(job_root, lens)
    assert view["lens"] == lens and len(view["trials"]) == 1
    events = view["trials"][0]["events"]
    assert [e["seq"] for e in events] == list(range(len(events)))
    assert events[0]["kind"] == "trial.start" and events[-1]["kind"] == "trial.end"
    assert all(e["v"] == "loop-events/1" for e in events)
    if lens != "kernel":
        assert all(e["vis"] != "kernel" for e in events)
        assert not _contains_key(events, "seed")


@RED
def test_kernel_lens_has_seed_and_both_secrets(job_root: Path) -> None:
    kernel, raw = _inspect(job_root, "kernel")
    meta = [e for e in kernel["trials"][0]["events"] if e["kind"] == "trial.meta"]
    assert len(meta) == 1 and meta[0]["vis"] == "kernel" and meta[0]["data"]["seed"] == 42
    for canary in _canaries(kernel).values():
        assert canary in raw
    assert CALLS_CANARY in raw


@RED
@pytest.mark.parametrize(
    ("lens", "own", "foreign"),
    [("public", None, ("seat_0", "seat_1")), ("seat:seat_0", "seat_0", ("seat_1",)),
     ("seat:seat_1", "seat_1", ("seat_0",))],
)
def test_canaries_never_cross_lenses(job_root: Path, lens: str, own: Any, foreign: tuple) -> None:
    canaries = _canaries(_inspect(job_root, "kernel")[0])
    view, raw = _inspect(job_root, lens)
    for seat in foreign:
        assert canaries[seat] not in raw, f"{seat} canary leaked into --lens {lens}"
    if own:
        assert canaries[own] in raw
    assert (CALLS_CANARY in raw) == (own == "seat_0"), "calls.jsonl shown under wrong lens"
    public_deals = [e for e in view["trials"][0]["events"] if "valuation" in e["data"]]
    assert all(e["seat"] == own for e in public_deals)


@RED
def test_inspect_rejects_bad_lens(job_root: Path) -> None:
    for lens in ("seat:", "kernal", "seat_0"):
        proc = _loop(job_root, "inspect", "latest", "--lens", lens, "--json", check=False)
        assert proc.returncode != 0


@RED
def test_live_stream_never_shows_secrets_and_prints_next_hint(tmp_path: Path) -> None:
    proc = _loop(tmp_path, "run", str(EXAMPLE), "-s", "2@policy:random", "--seed", "42")
    kernel, _ = _inspect(tmp_path, "kernel")
    for canary in _canaries(kernel).values():
        assert canary not in proc.stdout + proc.stderr
    assert "Next:" in proc.stdout


# --------------------------------------------------------------- in-process run


def _load_env() -> Any:
    spec = importlib.util.spec_from_file_location("sealed_bid_example", EXAMPLE)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SealedBidEnv()


async def _run(seed: int, watched: dict[str, list]) -> tuple[list, Any]:
    from loop.core import Trial, random_policy, run_trial

    async def runner(seat_id: str, port: Any, ctx: Any) -> None:
        cursor, rng = 0, random.Random(f"{seed}:{seat_id}")
        while True:
            obs = await port.observe(seat_id, cursor)
            watched.setdefault(seat_id, []).extend(e.to_dict() for e in obs.events)
            cursor = obs.cursor
            if obs.done:
                return
            if obs.action_token:
                spec = port.action_specs(seat_id)[0]
                await port.act(seat_id, obs.action_token, spec.name, random_policy(spec, rng))
            else:
                await asyncio.sleep(0.01)

    env = _load_env()
    trial = Trial(f"trial-{seed}", seed, tuple(env.seats()), trial_timeout_sec=30.0)
    events: list = []
    out = await run_trial(env, trial, {s.seat_id: runner for s in trial.seats}, events.append)
    return events, out


@RED
async def test_live_observe_seat_1_never_sees_seat_0_secret() -> None:
    watched: dict[str, list] = {}
    events, out = await _run(42, watched)
    assert out.status == "completed"
    deals = {e.seat: e.data["canary"] for e in events if e.kind == "private.valuation"}
    seen_1 = json.dumps(watched["seat_1"])
    assert deals["seat_0"] not in seen_1 and deals["seat_1"] in seen_1
    assert not _contains_key(watched["seat_1"], "seed")
    assert [e["seq"] for e in watched["seat_1"]] == list(range(len(watched["seat_1"])))
    assert json.dumps(watched["seat_0"]).count(deals["seat_1"]) == 0


@RED
async def test_same_seed_is_reproducible_and_seed_changes_secrets() -> None:
    def strip(events: list) -> list:  # concurrent seats may interleave: compare as a multiset
        return sorted(
            json.dumps({k: v for k, v in e.to_dict().items() if k not in {"ts", "seq"}},
                       sort_keys=True)
            for e in events if e.kind not in {"trial.start", "trial.meta"}
        )

    a, _ = await _run(42, {})
    b, _ = await _run(42, {})
    c, _ = await _run(43, {})
    assert strip(a) == strip(b)
    assert strip(a) != strip(c)
