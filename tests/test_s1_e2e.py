"""S1 end-to-end tests: 2-seat simultaneous sealed-bid hidden-info contract via the real CLI.

`examples/sealed_bid.py` defines `SealedBidEnv()` (`seats(params)` -> two
`SeatSpec("seat_0"|"seat_1", "bidder")`; one `bid` action `{"amount": int}`; each seat gets a
`private.valuation` event `vis=(seat_id,)` with int `valuation` and a unique `canary` string).
CLI (the venv `loop` script, cwd = job root): `loop run <path> -s 2@policy:random --seed 42
[--quiet]` writes `./runs/<job_id>/{config.json,result.json,job.log}` and
`./runs/<job_id>/<trial_id>/{events.jsonl,result.json,seats/<seat_id>/}`; `-s 1@py=<mod>:<fn>`
binds a Python seat callable; non-quiet prints a `Next:` hint.
`loop inspect <job|job_dir|trial_dir|latest> [--lens public|seat:<id>|kernel] [--json]` prints
`{"job", "lens", "trials": [{"trial_id", "result", "events", "calls"}]}`; `calls` holds
`seats/<id>/calls.jsonl` only for `seat:<id>` or `kernel`; `result` is the public projection
unless `kernel`. Invalid lens -> nonzero exit.
"""

from __future__ import annotations

import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from loop import __version__
from loop.core import Trial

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
    trial_dirs = [p.parent for p in (root / "runs").glob("*/*/result.json")]
    assert len(trial_dirs) == 1
    calls = trial_dirs[0] / "seats" / "seat_0" / "calls.jsonl"
    calls.parent.mkdir(parents=True, exist_ok=True)
    calls.write_text(json.dumps({"request": {"canary": CALLS_CANARY}}) + "\n")
    return root


def test_run_seals_a_completed_trial(job_root: Path) -> None:
    (result,) = list((job_root / "runs").glob("*/*/result.json"))
    data = json.loads(result.read_text())
    assert data["status"] == "completed" and data["fault"] is None
    assert (result.parent / "events.jsonl").exists()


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


def test_kernel_lens_has_seed_and_both_secrets(job_root: Path) -> None:
    kernel, raw = _inspect(job_root, "kernel")
    meta = [e for e in kernel["trials"][0]["events"] if e["kind"] == "trial.meta"]
    assert len(meta) == 1 and meta[0]["vis"] == "kernel" and meta[0]["data"]["seed"] == 42
    for canary in _canaries(kernel).values():
        assert canary in raw
    assert CALLS_CANARY in raw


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


def test_inspect_rejects_bad_lens(job_root: Path) -> None:
    for lens in ("seat:", "kernal", "seat_0"):
        proc = _loop(job_root, "inspect", "latest", "--lens", lens, "--json", check=False)
        assert proc.returncode != 0


def test_live_stream_never_shows_secrets_and_prints_next_hint(tmp_path: Path) -> None:
    proc = _loop(tmp_path, "run", str(EXAMPLE), "-s", "2@policy:random", "--seed", "42")
    kernel, _ = _inspect(tmp_path, "kernel")
    for canary in _canaries(kernel).values():
        assert canary not in proc.stdout + proc.stderr
    assert "Next:" in proc.stdout


def test_runs_layout_has_job_config_result_log_and_sealed_trial(job_root: Path) -> None:
    assert not (job_root / "jobs").exists(), "the spec layout is ./runs/<job_id>/, not ./jobs/"
    (job_dir,) = list((job_root / "runs").iterdir())
    assert sorted(p.name for p in job_dir.iterdir()) == [
        "config.json", "job.log", "result.json", "trial-000"]
    config = json.loads((job_dir / "config.json").read_text())
    assert config["job_id"] == job_dir.name and config["loop_version"] == __version__
    assert config["contract"]["name"] == "sealed_bid"
    (planned,) = config["trials"]
    assert planned["seed"] == 42 and planned["trial_id"] == "trial-000"
    assert planned["seats"] == [["seat_0", "policy:random"], ["seat_1", "policy:random"]]
    job = json.loads((job_dir / "result.json").read_text())
    assert job["job_id"] == job_dir.name and job["counts"] == {"completed": 1}
    assert job["trials"] == {"trial-000": {"status": "completed", "fault": None}}
    assert "job start" in (job_dir / "job.log").read_text()
    trial_dir = job_dir / "trial-000"
    assert sorted(p.name for p in trial_dir.iterdir()) == ["events.jsonl", "result.json", "seats"]
    assert sorted(p.name for p in (trial_dir / "seats").iterdir()) == ["seat_0", "seat_1"]
    sealed = json.loads((trial_dir / "result.json").read_text())
    assert sealed["artifacts"] == ["events.jsonl"], "artifact refs as of the seal"
    assert sealed["provenance"]["loop_version"] == __version__
    assert sealed["provenance"]["trial"]["seed"] == 42
    assert not list(job_root.rglob("*.tmp"))


def test_version_matches_package_version(tmp_path: Path) -> None:
    assert __version__ in _loop(tmp_path, "--version").stdout


def test_inspect_accepts_job_id_job_dir_and_trial_dir(job_root: Path) -> None:
    (job_dir,) = list((job_root / "runs").iterdir())
    latest = json.loads(_loop(job_root, "inspect", "latest", "--json").stdout)
    for target in (job_dir.name, str(job_dir), f"runs/{job_dir.name}/trial-000",
                   str(job_dir / "trial-000")):
        view = json.loads(_loop(job_root, "inspect", target, "--json").stdout)
        assert view == latest, f"inspect {target} differs from inspect latest"
    assert latest["job"] == job_dir.name and len(latest["trials"]) == 1
    text = _loop(job_root, "inspect", str(job_dir / "trial-000")).stdout
    assert "trial-000: completed" in text
    for missing in ("nope", "runs/nope/trial-000"):
        assert _loop(job_root, "inspect", missing, check=False).returncode != 0


PY_SEATS = """
import asyncio

async def bid_seven(seat_id, port, rng):
    assert not hasattr(port, "events") and not hasattr(port, "emit")
    cursor = 0
    while True:
        obs = await port.observe(seat_id, cursor, 5.0)
        cursor = obs.cursor
        if obs.status == "ended":
            return
        if obs.action_token:
            await port.act(seat_id, obs.action_token, "bid", {"amount": 7})

async def crash(seat_id, port, rng):
    await port.observe(seat_id, 0)
    raise RuntimeError("sk-LEAKED-API-KEY in traceback")

async def quit_early(seat_id, port, rng):
    await port.observe(seat_id, 0)
"""


def test_py_seat_binding_runs_a_local_callable(tmp_path: Path) -> None:
    (tmp_path / "my_seats.py").write_text(PY_SEATS)
    _loop(tmp_path, "run", str(EXAMPLE), "-s", "1@py=my_seats:bid_seven", "-s",
          "1@py:my_seats:bid_seven", "--quiet")
    kernel, _ = _inspect(tmp_path, "kernel")
    events = kernel["trials"][0]["events"]
    bids = [e["data"]["payload"] for e in events if e["kind"] == "action"]
    assert bids == [{"amount": 7}, {"amount": 7}]
    assert kernel["trials"][0]["result"]["status"] == "completed"
    config = json.loads(next((tmp_path / "runs").glob("*/config.json")).read_text())
    assert config["trials"][0]["seats"] == [["seat_0", "py:my_seats:bid_seven"],
                                            ["seat_1", "py:my_seats:bid_seven"]]
    for bad in ("1@py=my_seats:nope", "1@py=no_such_module:fn"):
        proc = _loop(tmp_path, "run", str(EXAMPLE), "-s", bad, "-s", "policy:random", check=False)
        assert proc.returncode != 0
    assert len(list((tmp_path / "runs").iterdir())) == 1, "a bad binding must not start a job"


def test_seat_crash_error_text_never_reaches_public_or_seat_lenses(tmp_path: Path) -> None:
    (tmp_path / "my_seats.py").write_text(PY_SEATS)
    proc = _loop(tmp_path, "run", str(EXAMPLE), "-s", "py=my_seats:crash", "-s",
                 "policy:random", check=False)
    assert proc.returncode == 1 and "sk-LEAKED" not in proc.stdout + proc.stderr
    for lens in ("public", "seat:seat_1"):
        view, raw = _inspect(tmp_path, lens)
        assert "sk-LEAKED" not in raw and "RuntimeError" not in raw
        assert view["trials"][0]["result"] == {"status": "error", "fault": "agent",
                                                "metrics": {}, "reason": "agent error"}
    kernel, raw = _inspect(tmp_path, "kernel")
    assert "sk-LEAKED" in kernel["trials"][0]["result"]["reason"], "local kernel keeps the detail"
    job = json.loads(next((tmp_path / "runs").glob("*/result.json")).read_text())
    assert job["counts"] == {"error": 1}


def test_seat_that_quits_while_owed_voids_the_trial_at_once(tmp_path: Path) -> None:
    (tmp_path / "my_seats.py").write_text(PY_SEATS)
    proc = _loop(tmp_path, "run", str(EXAMPLE), "-s", "py=my_seats:quit_early", "-s",
                 "policy:random", "--limit", "trial_timeout_sec=100")
    assert "void fault=agent" in proc.stdout
    view, _ = _inspect(tmp_path, "public")
    result = view["trials"][0]["result"]
    assert (result["status"], result["fault"]) == ("void", "agent") and "seat_0" in result["reason"]


def test_contract_with_path_traversal_seat_id_is_rejected(tmp_path: Path) -> None:
    contract = tmp_path / "evil.py"
    contract.write_text(EXAMPLE.read_text().replace('SEATS = ("seat_0", "seat_1")',
                                                    'SEATS = ("../../escaped", "seat_1")'))
    proc = _loop(tmp_path, "run", str(contract), "-s", "2@policy:random", check=False)
    assert proc.returncode != 0 and "seat_id" in proc.stderr
    assert not (tmp_path / "runs").exists() and not (tmp_path.parent / "escaped").exists()


# --------------------------------------------------------------- in-process run


def _load_env() -> Any:
    spec = importlib.util.spec_from_file_location("sealed_bid_example", EXAMPLE)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SealedBidEnv()


async def _run(seed: int, watched: dict[str, list]) -> tuple[list, Any]:
    from loop.core import Trial, random_payload, run_trial

    async def runner(seat_id: str, port: Any, _rng: Any) -> None:
        cursor, rng = 0, random.Random(f"{seed}:{seat_id}")
        while True:
            obs = await port.observe(seat_id, cursor, 5.0)
            watched.setdefault(seat_id, []).extend(e.to_dict() for e in obs.events)
            cursor = obs.cursor
            if obs.status == "ended":
                return
            if obs.action_token:
                spec = port.action_specs(seat_id)[0]
                await port.act(seat_id, obs.action_token, spec.name,
                               random_payload(spec.json_schema, rng))

    env = _load_env()
    seats = tuple((s.seat_id, "py:runner") for s in env.seats({}))
    trial = Trial(f"trial-{seed}", "sealed_bid", {}, seed, "", seats)
    events: list = []
    out = await run_trial(env, trial, {s: runner for s, _ in seats}, events.append,
                          trial_timeout_sec=30.0)
    return events, out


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


# ------------------------------------------------------- S1 sign-off P0 regressions

DATACLASS_CONTRACT = '''
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from loop.core import ActionAck, ActionSpec, EnvContext, Outcome, SeatSpec

GO = ActionSpec("go", "Move.", {"type": "object", "properties": {}})


@dataclass
class Board:
    moves: dict[str, int] = field(default_factory=dict)


@dataclass
class DataclassEnv:
    board: Board = field(default_factory=Board)
    done: asyncio.Event = field(default_factory=asyncio.Event)

    def seats(self, params: dict) -> tuple[SeatSpec, ...]:
        return (SeatSpec("seat_0", "player"),)

    async def start(self, ctx: EnvContext) -> None:
        ctx.emit("deal", {"n": 1})

    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]:
        return (GO,)

    def awaiting(self, seat_id: str) -> bool:
        return seat_id not in self.board.moves

    async def act(self, seat_id: str, action_id: str, name: str, payload: dict) -> ActionAck:
        self.board.moves[seat_id] = 1
        self.done.set()
        return ActionAck("accepted")

    async def wait(self, ctx: EnvContext) -> Outcome:
        await self.done.wait()
        return Outcome("completed", None, {"moves": len(self.board.moves)}, "normal")

    async def close(self, ctx: EnvContext) -> None:
        return None
'''


def test_contract_using_future_annotations_and_dataclass_loads_and_runs(tmp_path: Path) -> None:
    contract = tmp_path / "dc_contract.py"
    contract.write_text(DATACLASS_CONTRACT)
    proc = _loop(tmp_path, "run", str(contract), "-s", "policy:random", "--quiet")
    assert "Traceback" not in proc.stderr
    kernel, _ = _inspect(tmp_path, "kernel")
    assert kernel["trials"][0]["result"]["status"] == "completed"
    assert kernel["trials"][0]["result"]["metrics"] == {"moves": 1}


def test_contract_without_awaiting_is_not_an_environment(tmp_path: Path) -> None:
    contract = tmp_path / "no_awaiting.py"
    contract.write_text(EXAMPLE.read_text().replace("def awaiting(", "def owes("))
    proc = _loop(tmp_path, "run", str(contract), "-s", "2@policy:random", check=False)
    assert proc.returncode == 2 and "exactly one Environment class" in proc.stderr
    assert not (tmp_path / "runs").exists()


async def test_sealed_bid_catalog_is_frozen_and_awaiting_tracks_the_bid() -> None:
    env = _load_env()
    catalog = env.action_specs("seat_0")
    assert [s.name for s in catalog] == ["bid"] and env.awaiting("seat_0")
    await env.act("seat_0", "seat_0:1", "bid", {"amount": 3})
    assert env.action_specs("seat_0") == catalog, "bidding must not shrink the tool catalog"
    assert not env.awaiting("seat_0") and env.awaiting("seat_1")


async def test_sealed_bid_start_resets_state_so_an_env_instance_can_be_replayed() -> None:
    from loop.core import random_seat, run_trial

    spec = importlib.util.spec_from_file_location("sealed_bid_replay", EXAMPLE)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    env = module.SealedBidEnv()
    seats = tuple((s.seat_id, "policy:random") for s in env.seats({}))
    for seed in (1, 2):
        events: list[Any] = []
        trial = Trial(f"t{seed}", "sealed_bid", {}, seed, "main", seats)
        out = await run_trial(env, trial, {s: random_seat for s, _ in seats}, events.append,
                              trial_timeout_sec=10.0)
        assert out.status == "completed", out
        assert len(env.bids) == len(seats) and len(env.valuations) == len(seats)
        deals = [e for e in events if e.kind == "private.valuation"]
        assert len(deals) == len(seats)
        acted = {e.seat for e in events if e.kind == "action"}
        assert acted == {s for s, _ in seats}, f"run {seed}: seats were never asked to bid"
