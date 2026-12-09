"""No lookup procedure outside pydra's `PortableStore.find`, read from the source.

Entries are ranked in one place, the reuse hook's `SenselabReuse.admitted`, and decided in one, `decide`. The hook's
`rank` and `verdict` call them for pydra's `find` and `verdict`; no senselab module lists a checksum's entries itself.
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.logic

SOURCE = Path(__file__).resolve().parents[2] / "src" / "senselab_core"
VENDORED = SOURCE / "vendor"
RANKERS = ["portable.SenselabReuse.admitted"]
LISTERS: list[str] = []
ADMITTERS = ["portable.SenselabReuse.rank"]
DECIDERS = ["portable.SenselabReuse.verdict"]


def callers(source: str, module: str, name: str) -> list[str]:
    """Return `<module>.<qualified function>` of each call of `name` (a function or a method) in `source`."""
    found: list[str] = []

    def walk(node: ast.AST, scope: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            inner = [*scope, child.name] if isinstance(child, ast.ClassDef | ast.FunctionDef) else scope
            if isinstance(child, ast.Call):
                called = child.func
                if (isinstance(called, ast.Name) and called.id == name) or (
                    isinstance(called, ast.Attribute) and called.attr == name
                ):
                    found.append(".".join([module, *scope]))
            walk(child, inner)

    walk(ast.parse(source), [])
    return found


def every_caller(name: str) -> list[str]:
    """Return the callers of `name` across senselab-core's source, the vendored pydra left out."""
    found: list[str] = []
    for path in sorted(SOURCE.rglob("*.py")):
        if VENDORED not in path.parents:
            found += callers(path.read_text(encoding="utf-8"), path.stem, name)
    return sorted(found)


def test_no_lookup_procedure_outside_find() -> None:
    """`ranked(` has one caller and `.stored(` none; the hook's ranking and verdict are called by the hook alone."""
    assert every_caller("ranked") == RANKERS
    assert every_caller("stored") == LISTERS
    assert every_caller("admitted") == ADMITTERS
    assert every_caller("decide") == DECIDERS


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("def f(store):\n    store.stored('k')\n", ["m.f"]),
        ("class C:\n    def g(self):\n        return ranked([], 1)\n", ["m.C.g"]),
        ("def f(store):\n    return store.stored\n", []),
    ],
)
def test_a_planted_call_is_found(source: str, found: list[str]) -> None:
    """A call of a method or a function is named by its enclosing function; a mere reference is not a call."""
    name = "ranked" if "ranked" in source else "stored"
    assert callers(source, "m", name) == found
