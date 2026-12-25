"""No `FaultRecord` is built from a literal fault class outside its constructors (ADR-009), in any package source."""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.logic

PACKAGES = next(p for p in Path(__file__).resolve().parents if p.name == "packages")


def test_no_fault_record_is_built_from_a_literal_class_outside_the_one_constructor() -> None:
    """Every `FaultRecord` comes from `of`, `from_exception` or `gap_of`: no literal class at a call site.

    A call is a violation when it passes `fault=` to `FaultRecord` (however it is reached) or `cls`, or hands `of` a
    dict with a literal `"fault"` key; only `executor.py`'s own constructors are exempt.
    """
    found = []
    for path in sorted(PACKAGES.glob("*/src/**/*.py")):
        own = path.name == "executor.py" and path.parent.name == "execution"
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            name = ast.unparse(node.func).rpartition(".")[2]
            keyword = any(k.arg == "fault" for k in node.keywords) and name in {"FaultRecord", "cls"}
            literal = name == "of" and any(
                isinstance(key, ast.Constant) and key.value == "fault"
                for arg in node.args
                if isinstance(arg, ast.Dict)
                for key in arg.keys
            )
            if (keyword or literal) and not own:
                found.append(f"{path.relative_to(PACKAGES)}:{node.lineno}")
    assert found == []
