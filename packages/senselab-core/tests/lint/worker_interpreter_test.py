"""No test stands the bare interpreter in for an env: its workers would run the installed packages, not this tree's."""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.logic

PACKAGES = Path(__file__).resolve().parents[3]
BARE = re.compile(r"EnvHandle\(\s*(?:python=)?sys\.executable")


def bare_handles(source: str) -> list[int]:
    """Return the line of each `EnvHandle` made of `sys.executable` in `source`, in its strings too."""
    return [source.count("\n", 0, found.start()) + 1 for found in BARE.finditer(source)]


def test_a_bare_handle_is_found() -> None:
    """By position or name, on one line or two; the source tree's interpreter is none."""
    call = "EnvHandle"
    text = f"{call}(sys.executable, 1)\n{call}(\n    python=sys.executable)\n{call}(source_tree_python(), 1)\n"
    assert bare_handles(text) == [1, 2]


def test_no_test_makes_one() -> None:
    """`senselab_core.testing.interpreter.source_tree_python` is the interpreter to give."""
    tests = sorted(PACKAGES.glob("*/tests/**/*.py"))
    found = [f"{path.relative_to(PACKAGES)}:{line}" for path in tests for line in bare_handles(path.read_text("utf-8"))]
    assert tests and not found, f"give source_tree_python(): {found}"
