"""Mechanical anti-mudball architecture gates enforced on every commit."""

from __future__ import annotations

import ast
import importlib
import re
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "loop"

FILE_LOC_CEILINGS: dict[str, int] = {
    "__init__.py": 50,
    "core.py": 700,
    "store.py": 250,
    "kit.py": 500,
    "llm.py": 600,
    "mcp.py": 400,
    "harbor.py": 350,
    "rl.py": 350,
    "adapter.py": 300,
    "export.py": 450,
    "cloud.py": 250,
    "cli.py": 500,
}
TOTAL_LOC_CEILING = 4650
BANNED_CLASS_SUFFIXES = ("Manager", "Handler", "Registry")
DUPLICATE_WINDOW = 8


def _src_py_files() -> list[Path]:
    return sorted(SRC_ROOT.rglob("*.py"))


def test_only_allowed_flat_files() -> None:
    for path in _src_py_files():
        rel = path.relative_to(SRC_ROOT)
        assert len(rel.parts) == 1, f"Sub-packages forbidden in v0.2: {rel}"
        assert rel.name in FILE_LOC_CEILINGS, f"Unlisted module in src/loop/: {rel.name}"


def test_loc_ceilings() -> None:
    total = 0
    for path in _src_py_files():
        lines = path.read_text(encoding="utf-8").splitlines()
        count = len(lines)
        total += count
        cap = FILE_LOC_CEILINGS[path.name]
        assert count <= cap, f"{path.name} has {count} LOC > ceiling {cap}"
    assert total <= TOTAL_LOC_CEILING, f"Total src/loop LOC {total} > ceiling {TOTAL_LOC_CEILING}"


def test_no_complexity_suppressions_or_banned_class_names() -> None:
    noqa_c901 = re.compile(r"#\s*noqa\b[^\n]*\bC90", re.IGNORECASE)
    for path in _src_py_files():
        text = path.read_text(encoding="utf-8")
        assert not noqa_c901.search(text), f"Complexity suppression forbidden in {path.name}"
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                assert not node.name.endswith(BANNED_CLASS_SUFFIXES), (
                    f"Banned class suffix in {path.name}: {node.name}"
                )


def test_core_is_stdlib_only() -> None:
    core_path = SRC_ROOT / "core.py"
    if not core_path.exists():
        return
    allowed = set(sys.stdlib_module_names) | {"__future__"}
    tree = ast.parse(core_path.read_text(encoding="utf-8"), filename=str(core_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in allowed, f"Non-stdlib import in core.py: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports forbidden in core.py"
            assert node.module is not None
            root = node.module.split(".")[0]
            assert root in allowed, f"Non-stdlib import in core.py: {node.module}"


def test_rl_never_imports_llm_or_litellm() -> None:
    rl_path = SRC_ROOT / "rl.py"
    if not rl_path.exists():
        return
    saved = {k: sys.modules.get(k) for k in ("litellm", "loop.llm", "loop.rl")}
    try:
        sys.modules["litellm"] = None  # type: ignore[assignment]
        sys.modules["loop.llm"] = None  # type: ignore[assignment]
        sys.modules.pop("loop.rl", None)
        importlib.import_module("loop.rl")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_no_large_duplicate_blocks() -> None:
    seen: dict[tuple[str, ...], tuple[str, int]] = {}
    for path in _src_py_files():
        raw_lines = path.read_text(encoding="utf-8").splitlines()
        cleaned: list[tuple[int, str]] = []
        for idx, line in enumerate(raw_lines, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            cleaned.append((idx, stripped))
        for i in range(0, len(cleaned) - DUPLICATE_WINDOW + 1):
            block = tuple(line for _, line in cleaned[i : i + DUPLICATE_WINDOW])
            if all(len(x) < 12 for x in block):
                continue
            loc = (path.name, cleaned[i][0])
            if block in seen and seen[block][0] != loc[0]:
                prev_file, prev_line = seen[block]
                raise AssertionError(
                    f"Duplicate {DUPLICATE_WINDOW}-line block: "
                    f"{prev_file}:{prev_line} and {loc[0]}:{loc[1]}"
                )
            seen.setdefault(block, loc)
