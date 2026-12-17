"""CLI scaffolding & smoke tests for the four starter templates (figgie, mafia, pandemic, pit)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

LOOP = Path(sys.executable).parent / "loop"


def test_cli_init_scaffolds_and_runs_all_four_templates(tmp_path: Path) -> None:
    for tpl, seats in (("figgie", 4), ("mafia", 7), ("pandemic", 4), ("pit", 4)):
        proc = subprocess.run(
            [str(LOOP), "init", "-t", tpl],
            cwd=tmp_path, capture_output=True, text=True, check=True,
        )
        assert f"-s {seats}@policy:random" in proc.stdout
        assert (tmp_path / tpl / "contract.py").is_file()
        assert (tmp_path / tpl / "contract.toml").is_file()
        run = subprocess.run(
            [str(LOOP), "run", str(tmp_path / tpl), "-s", f"{seats}@policy:random",
             "--seed", "1", "--quiet"],
            cwd=tmp_path, capture_output=True, text=True, check=True,
        )
        assert run.returncode == 0
    bad = subprocess.run([str(LOOP), "init", "-t", "unknown"], cwd=tmp_path, capture_output=True)
    assert bad.returncode == 2
