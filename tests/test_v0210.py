"""v0.2.10 "show, don't tell": the LiveContract `_settle` collision, the kernel lens's real fault
reason, visual standings in `loop inspect --summary`, and the HTML replay's stage boards."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from loop import kit
from loop.core import Event, SeatSpec, Trial, random_seat, run_trial

ROOT = Path(__file__).resolve().parents[1]
LOOP = Path(sys.executable).parent / "loop"
SGR = re.compile(r"\x1b\[[0-9;]*m")


def _loop(cwd: Path, *args: str, drop: tuple[str, ...] = ()) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in drop}
    return subprocess.run([str(LOOP), *args], cwd=cwd, capture_output=True, text=True,
                          timeout=180, env=env)


# ------------------------------------------------------------------ 1. LiveContract `_settle`


class Tap(kit.Action):
    """Tap the floor once."""
    note: int = 0


class Settler(kit.LiveContract):
    """An author's own `_settle` helper (a natural name for a market) must not hijack the floor."""
    actions, max_actions = (Tap,), 5
    settled = 0

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return (SeatSpec("a", "p", "env_managed"), SeatSpec("b", "p", "env_managed"))

    def _settle(self) -> None:  # the author's helper: a different signature, called by them only
        type(self).settled += 1

    def on_action(self, state: Any, seat_id: str, action: Any, rng: Any, emit: Any) -> None:
        emit("tapped", {"seat": seat_id, "n": state.tick})
        self._settle()


async def test_author_defined_settle_never_collides_with_live_contract_internals() -> None:
    log: list[Event] = []
    trial = Trial("t", "settler", {}, 3, "main", (("a", "x"), ("b", "x")))
    out = await run_trial(Settler(), trial, dict.fromkeys("ab", random_seat), log.append)
    assert (out.status, out.metrics) == ("completed", {"actions": 5}), out
    assert Settler.settled == 5 and sum(e.kind == "tapped" for e in log) == 5
    assert not hasattr(kit.LiveContract, "_settle") and hasattr(kit.LiveContract, "_kit_settle")


# ------------------------------------------------------------------ 2. kernel lens fault reason


@pytest.fixture(scope="module")
def infra_job(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real pit job whose Anthropic seat has no API key: an `infra` fault, sealed."""
    cwd = tmp_path_factory.mktemp("kernel")
    _loop(cwd, "run", str(ROOT / "examples" / "pit.py"), "-s", "3@policy:random",
          "-s", "anthropic/claude-opus-5-5", "--quiet", drop=("ANTHROPIC_API_KEY",))
    (job,) = (cwd / "runs").iterdir()
    return job


def test_kernel_lens_shows_the_real_fault_reason_and_public_masks_it(infra_job: Path) -> None:
    real = "missing ANTHROPIC_API_KEY"
    sealed = json.loads((infra_job / "trial-000" / "result.json").read_text())
    assert sealed["fault"] == "infra" and real in sealed["reason"]
    kernel = _loop(infra_job.parent.parent, "inspect", str(infra_job), "--lens", "kernel").stdout
    assert real in kernel.splitlines()[0]  # the status line
    end = kernel[kernel.index("trial.end"):]  # the event the trial logged through public()
    assert real in end and "infra error" not in end, end
    as_json = json.loads(_loop(infra_job.parent.parent, "inspect", str(infra_job), "--lens",
                               "kernel", "--json").stdout)["trials"][0]
    ends = [e for e in as_json["events"] if e["kind"] == "trial.end"]
    assert as_json["result"]["reason"] == sealed["reason"] == ends[0]["data"]["reason"]
    for lens in ("public", "seat:seat_0"):
        out = _loop(infra_job.parent.parent, "inspect", str(infra_job), "--lens", lens).stdout
        assert real not in out and "infra error" in out, (lens, out)
