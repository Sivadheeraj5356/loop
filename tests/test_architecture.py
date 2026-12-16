"""Mechanical anti-mudball architecture gates enforced on every commit."""

from __future__ import annotations

import ast
import importlib
import re
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "loop"

FILE_LOC_CEILINGS: dict[str, int] = {  # v0.2.10: zero-sum rebalance (caps still sum to 4680)
    "__init__.py": 8,
    "core.py": 718,
    "store.py": 275,
    "kit.py": 592,
    "llm.py": 328,
    "mcp.py": 256,
    "harbor.py": 422,
    "rl.py": 244,
    "adapter.py": 267,
    "export.py": 765,
    "cloud.py": 250,
    "cli.py": 555,
}
TOTAL_LOC_CEILING = 4650
VIEWER_LOC_CEILING = 1800  # the bundled HTML replay is budgeted too: growth must be traded for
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


def test_viewer_loc_ceiling() -> None:
    lines = (SRC_ROOT / "viewer.html").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= VIEWER_LOC_CEILING, f"viewer.html: {len(lines)} > {VIEWER_LOC_CEILING}"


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


def _first_duplicate_block(sources: dict[str, str]) -> str | None:
    """A >=8-line block repeated across modules, or twice (non-overlapping) within one."""
    seen: dict[tuple[str, ...], tuple[str, int, int]] = {}  # block -> (file, line, index)
    for name, text in sources.items():
        cleaned = [(idx, line.strip()) for idx, line in enumerate(text.splitlines(), start=1)
                   if line.strip() and not line.strip().startswith("#")]
        for i in range(0, len(cleaned) - DUPLICATE_WINDOW + 1):
            block = tuple(line for _, line in cleaned[i : i + DUPLICATE_WINDOW])
            if all(len(x) < 12 for x in block):
                continue
            prev = seen.get(block)
            if prev and (prev[0] != name or i >= prev[2] + DUPLICATE_WINDOW):
                return (f"Duplicate {DUPLICATE_WINDOW}-line block: "
                        f"{prev[0]}:{prev[1]} and {name}:{cleaned[i][0]}")
            seen.setdefault(block, (name, cleaned[i][0], i))
    return None


def test_no_large_duplicate_blocks() -> None:
    sources = {p.name: p.read_text(encoding="utf-8") for p in _src_py_files()}
    assert len(sources) == len(FILE_LOC_CEILINGS)  # all 11 modules + __init__.py scanned
    assert (dup := _first_duplicate_block(sources)) is None, dup


def test_duplicate_gate_catches_same_file_repeats_but_not_overlapping_runs() -> None:
    body = "".join(f"value_number_{k} = compute_something({k})\n" for k in range(8))
    assert _first_duplicate_block({"a.py": body, "b.py": body}) is not None  # cross-file
    hit = _first_duplicate_block({"a.py": body + "\n# gap\n" + body})  # same file, disjoint
    assert hit is not None and "a.py:1 and a.py:" in hit
    assert _first_duplicate_block({"a.py": "same_long_line_of_code()\n" * 20}) is not None
    assert _first_duplicate_block({"a.py": "same_long_line_of_code()\n" * 15}) is None
    assert _first_duplicate_block({"a.py": body, "b.py": body.replace("7)", "8)")}) is None
