"""Guard: no non-test function may exceed MAX_FUNCTION_LINES (AGENTS.md §6)."""

import ast
from pathlib import Path

MAX_FUNCTION_LINES = 60
ROOT = Path(__file__).resolve().parent.parent
SOURCES = [
    *sorted((ROOT / "app").rglob("*.py")),
    *sorted((ROOT / "scripts").rglob("*.py")),
    ROOT / "test_direct.py",
]


def _long_functions(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        length = (node.end_lineno or node.lineno) - start + 1
        if length > MAX_FUNCTION_LINES:
            rel = path.relative_to(ROOT)
            offenders.append(f"{rel}:{start} {node.name} ({length} lines)")
    return offenders


def test_sources_are_discovered():
    assert len(SOURCES) > 10
    assert all(path.is_file() for path in SOURCES)


def test_no_function_exceeds_max_lines():
    offenders = [line for path in SOURCES for line in _long_functions(path)]
    assert not offenders, (
        f"Functions longer than {MAX_FUNCTION_LINES} lines (split them):\n"
        + "\n".join(offenders)
    )
