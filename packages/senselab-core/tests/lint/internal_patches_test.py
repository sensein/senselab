"""No test substitutes a senselab internal.

The sweep reads every test module under ``packages/*/tests``. A substitution is a ``monkeypatch`` set or delete, a
``setattr`` or ``delattr``, or an assignment whose target is reached from a name bound by importing a senselab
package, or a ``setattr`` with an unpacked target. The vendored pydra (`VENDORED`) is third-party code, not a senselab
internal.
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.logic

PACKAGES = Path(__file__).resolve().parents[3]
MONKEYPATCH_WRITES = frozenset({"setattr", "setitem", "delattr", "delitem"})
VENDORED = "senselab_core.vendor.pydra"


def _is_senselab(name: str) -> bool:
    return name.partition(".")[0].startswith("senselab") and name != VENDORED and not name.startswith(f"{VENDORED}.")


def _senselab_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_senselab(alias.name):
                    names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and _is_senselab(node.module or ""):
            names.update(a.asname or a.name for a in node.names if _is_senselab(f"{node.module}.{a.name}"))
    return names


def _root(node: ast.expr) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _is_internal(node: ast.expr, names: set[str]) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return _is_senselab(node.value)
    return _root(node) in names


def _refused_writes(tree: ast.Module) -> set[int]:
    """The ids of the nodes inside a ``with pytest.raises(...)`` block: writes a test expects to be refused."""
    inside: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.With) and any(
            isinstance(item.context_expr, ast.Call) and ast.unparse(item.context_expr.func) == "pytest.raises"
            for item in node.items
        ):
            for statement in node.body:
                inside.update(id(child) for child in ast.walk(statement))
    return inside


def _call_substitution(node: ast.Call, names: set[str]) -> str | None:
    """``<line>: <what>`` if the call substitutes a senselab internal, else ``None``."""
    func, target = node.func, node.args[0]
    if isinstance(func, ast.Attribute) and func.attr in MONKEYPATCH_WRITES and _root(func) == "monkeypatch":
        if _is_internal(target, names):
            return f"{node.lineno}: monkeypatch.{func.attr} of {ast.unparse(target)}"
    elif isinstance(func, ast.Name) and func.id in ("setattr", "delattr"):
        if isinstance(target, ast.Starred):
            return f"{node.lineno}: {func.id} with an unpacked target"
        if _is_internal(target, names):
            return f"{node.lineno}: {func.id} of {ast.unparse(target)}"
    return None


def _assignment_substitutions(node: ast.AST, names: set[str]) -> list[str]:
    """``<line>: <what>`` for each assignment in `node` to an attribute or item of a senselab name."""
    targets: list[ast.expr] = []
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        targets = [node.target]
    return [
        f"{target.lineno}: assignment to {ast.unparse(target)}"
        for target in targets
        if isinstance(target, (ast.Attribute, ast.Subscript)) and _root(target) in names
    ]


def substitutions(source: str) -> list[str]:
    """``<line>: <what>`` for each substitution of a senselab internal in the test module `source`."""
    tree = ast.parse(source)
    names = _senselab_names(tree)
    refused = _refused_writes(tree)
    found = []
    for node in ast.walk(tree):
        if id(node) in refused:
            continue
        if isinstance(node, ast.Call) and node.args and (hit := _call_substitution(node, names)):
            found.append(hit)
        found += _assignment_substitutions(node, names)
    return found


def test_no_test_module_substitutes_a_senselab_internal() -> None:
    """Every test module under ``packages/`` is free of substitutions of senselab names."""
    found = {
        str(path.relative_to(PACKAGES)): hits
        for path in sorted(PACKAGES.glob("*/tests/**/*.py"))
        if (hits := substitutions(path.read_text()))
    }
    assert found == {}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("from senselab_core.runtime import store\nmonkeypatch.setattr(store, 'x', 1)\n", 1),
        ("monkeypatch.setattr('senselab_core.runtime.store.x', 1)\n", 1),
        ("monkeypatch.setattr('senselab_core.vendor.pydra.engine.job.Job.x', 1)\n", 0),
        ("from senselab_core.vendor import pydra\nmonkeypatch.setattr(pydra, 'x', 1)\n", 0),
        ("import senselab_core.runtime.revision as mr\nmr._MEMO = {}\n", 1),
        ("from senselab_core.runtime.store import ResultStore\nsetattr(ResultStore, 'get', None)\n", 1),
        ("import os\nmonkeypatch.setattr(os, 'open', None)\nos.lstat = None\n", 0),
        ("from senselab_core.runtime import audio_io\naudio_io.VERIFIED.clear()\n", 0),
        ("setattr(*owner, value)\n", 1),
        ("from senselab_core.runtime.models import WEIGHTS\nwith pytest.raises(TypeError):\n    WEIGHTS['x'] = 1\n", 0),
    ],
    ids=[
        "module",
        "dotted-string",
        "vendored-string",
        "vendored-module",
        "assignment",
        "builtin-setattr",
        "stdlib",
        "call",
        "unpacked",
        "refused-write",
    ],
)
def test_the_sweep_finds_each_form_of_substitution(source: str, expected: int) -> None:
    """Planted modules: each form of substituting a senselab name is found; stdlib patches and calls are not."""
    assert len(substitutions(source)) == expected
