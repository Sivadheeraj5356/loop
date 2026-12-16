"""v0.2.9: `latest` by mtime, `--version` names the interpreter, a discoverable `--help`, and
`llms.txt` recipes (external-repo adapter, $0 offline RL) that run exactly as written."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from loop import __version__, store

ROOT = Path(__file__).resolve().parents[1]
LOOP = Path(sys.executable).parent / "loop"
SIM_WORD = re.compile(r"\bsim(s|ulation|ulations|ulate|ulated|ulator)?\b", re.IGNORECASE)
LLMS = (ROOT / "llms.txt").read_text(encoding="utf-8")


def _loop(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(LOOP), *args], cwd=cwd, capture_output=True, text=True,
                          timeout=120, env={**os.environ, "COLUMNS": "200"})


def _recipe(filename: str) -> str:
    """The `llms.txt` python block whose first line is `# <filename>`."""
    blocks = re.findall(r"```python\n(.*?)```", LLMS, re.S)
    found = [b for b in blocks if b.startswith(f"# {filename}")]
    assert len(found) == 1, filename
    return found[0]


def _age(path: Path, seconds: int) -> None:
    old = path.stat().st_mtime_ns - seconds * 10**9
    for p in [*path.rglob("*"), path]:  # children first: touching them bumps their parent
        os.utime(p, ns=(old, old))


# ------------------------------------------------------------------ latest = newest by mtime


def test_latest_ignores_lexically_greater_but_older_job_dirs(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    old = runs / "z-external-old" / "trial-000"
    old.mkdir(parents=True)
    (old / store.RESULT_FILE).write_text("{}")
    _age(runs / "z-external-old", 3600)
    new = runs / "20261215-000001-pit"
    new.mkdir()
    assert store.find_run(runs, "latest") == new.resolve()


def test_latest_follows_a_fresh_trial_written_into_an_existing_job_dir(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    (runs / "20261215-000001-pit").mkdir(parents=True)
    rl = runs / "rl-0"
    rl.mkdir()
    _age(rl, 3600)
    _age(runs / "20261215-000001-pit", 60)
    (rl / "trial-007").mkdir()  # a new trial lands in the old, custom-named job dir
    assert store.find_run(runs, "latest") == rl.resolve()


def test_latest_breaks_mtime_ties_by_name_and_fails_cleanly_when_empty(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    with pytest.raises(ValueError, match="latest"):
        store.find_run(runs, "latest")
    for name in ("20261215-000001-a", "20261215-000002-b"):
        (runs / name).mkdir(parents=True)
        os.utime(runs / name, ns=(10**18, 10**18))
    assert store.find_run(runs, "latest").name == "20261215-000002-b"


# ------------------------------------------------------------------ CLI polish


def test_version_names_package_and_interpreter(tmp_path: Path) -> None:
    out = _loop(tmp_path, "--version").stdout.strip()
    shipped = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert __version__ == shipped["project"]["version"]  # one version, wherever it is read
    assert out.startswith(f"loop {__version__} ") and "loops-cli" in out and "python: " in out
    assert Path(out.split("python: ", 1)[1].rstrip(")")).exists()


def test_help_leads_to_quickstart_and_llms_reference(tmp_path: Path) -> None:
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    flat = " ".join(ansi.sub("", _loop(tmp_path, "--help").stdout).replace("│", " ").split())
    assert "loop init pit && loop run pit -s 4@policy:random" in flat
    assert "loop kit --llms" in flat
    raw_out = ansi.sub("", _loop(tmp_path, "inspect", "--help").stdout)
    raw = " ".join(raw_out.replace("│", " ").split())
    assert "--raw" in raw and "JSONL" not in raw.split("--raw", 1)[1][:40].replace("not ", "")


def test_kit_py_seat_snippet_imports_random(tmp_path: Path) -> None:
    text = _loop(tmp_path, "kit").stdout
    snippet = text[text.index("py=<mod>:<fn>"):]
    assert "    import random\n" in snippet and "rng: random.Random" in snippet


def test_pit_template_names_no_repo_paths(tmp_path: Path) -> None:
    assert "examples/" not in (ROOT / "examples" / "pit.py").read_text(encoding="utf-8")
    assert _loop(tmp_path, "init", "pit").returncode == 0
    body = (tmp_path / "pit" / "contract.py").read_text(encoding="utf-8")
    assert "examples/" not in body and "loop run pit -s 4@policy:random" in body


# ------------------------------------------------------------------ llms.txt recipes


def test_llms_txt_pattern_a_adapter_recipe_runs_and_inspects(tmp_path: Path) -> None:
    for name in ("ext_shim.py", "drive.py"):
        (tmp_path / name).write_text(_recipe(name), encoding="utf-8")
    proc = subprocess.run([sys.executable, "drive.py"], cwd=tmp_path, capture_output=True,
                          text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("completed {'winner': "), proc.stdout
    trial = tmp_path / "runs" / "ext-0" / "trial-000"
    assert {"events.jsonl", "result.json"} <= {p.name for p in trial.iterdir()}
    assert len(store.read_jsonl(trial / "seats" / "seat_0" / "calls.jsonl")) == 1
    seen = _loop(tmp_path, "inspect", "latest", "--lens", "seat:seat_0").stdout
    assert "card" in seen and "wins" in seen
    pub = _loop(tmp_path, "inspect", "latest", "--json").stdout
    assert '"card"' not in pub  # the private deal stays out of the public lens


def test_llms_txt_offline_rl_recipe_runs_and_harvests_per_seat_rewards(tmp_path: Path) -> None:
    (tmp_path / "rl_smoke.py").write_text(_recipe("rl_smoke.py"), encoding="utf-8")
    proc = subprocess.run([sys.executable, "-c", "import sys; sys.modules['transformers'] = None;"
                           " exec(open('rl_smoke.py').read())"],
                          cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    rows = [line.split() for line in proc.stdout.splitlines()]
    assert len(rows) == 8 and {r[1] for r in rows} == {"seat_0", "seat_1"}
    assert all(int(r[2]) >= 1 and r[3] in ("0.0", "1.0") for r in rows), rows
    turns = store.read_jsonl(tmp_path / "runs/rl-smoke/trial-000/seats/seat_0/turns.jsonl")
    assert turns and len(turns[0]["completion_ids"]) == len(turns[0]["logprobs"])


def test_llms_txt_documents_the_real_signatures() -> None:
    import inspect

    from loop.adapter import run_adapted_trial
    from loop.rl import harvest, make_rl_seat
    for fn in (run_adapted_trial, make_rl_seat):
        for name in inspect.signature(fn).parameters:
            assert name in LLMS, (fn.__name__, name)
    assert "harvest(job_dir, reward_fn)" in LLMS and list(inspect.signature(harvest).parameters) \
        == ["job_dir", "reward_fn"]
    for key in ("trial_id", "status", "fault", "metrics", "reason", "seats", "turns",
                "terminal_reward", "prompt_token_ids", "return_token_ids", "choices[0].token_ids",
                "token_logprobs", "weight_version", "ANTHROPIC_API_KEY", "OPENAI_API_KEY",
                "OPENROUTER_API_KEY", "HOSTED_VLLM_API_BASE", "no global seat cap",
                "Pattern A", "Pattern B", "`python:`", "--raw", "--json"):
        assert key in LLMS, key
    assert 220 <= len(LLMS.splitlines()) <= 290  # v0.2.10: + which-pattern, cheat sheet, py seats


def test_zero_sim_words_in_user_facing_text() -> None:
    files = [*(ROOT / "src").rglob("*.*"), *(ROOT / "examples").rglob("*.*"),
             ROOT / "README.md", ROOT / "llms.txt"]
    for path in files:
        if path.suffix in (".pyc",) or "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        assert not SIM_WORD.search(text), (path, SIM_WORD.search(text))
        for phrase in ("not simulations", 'never "sim', "Terminology:"):
            assert phrase not in text, (path, phrase)
