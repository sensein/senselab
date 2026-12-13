"""Fail when 2.x package source holds a dataset fact, which reaches code only as a declared profile slice (P-12).

Two checks over every module of ``packages/*/src`` but the vendored pydra:

- structural: a read of ``entities`` or ``sidecar`` (a record's, a dataset's or a profile's) by a literal key: a
  subscript, ``.get`` or ``getattr`` with a string, a membership test of a string, or an attribute that is not a
  mapping method;
- deny-list: a string naming a dataset profile given with ``--profile``, or one of its sidecar key paths.

Usage::

    uv run python scripts/check_dataset_coupling.py [--profile PROFILE ...]            # packages/*/src
    uv run python scripts/check_dataset_coupling.py [--profile PROFILE ...] FILE ...   # just these (pre-commit)
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TypeGuard

from senselab_core.runtime.datasets import load_dataset_profile

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = "packages/senselab-core/src/senselab_core/vendor/pydra/"
"""Vendored third-party code, outside this check."""
FACTS = frozenset({"entities", "sidecar"})
MAPPING_METHODS = frozenset(name for name in dir(Mapping) if not name.startswith("_"))


def _fact(node: ast.AST) -> bool:
    """Whether `node` is `x.entities` or `x.sidecar`, or a call of either."""
    if isinstance(node, ast.Call):
        node = node.func
    return isinstance(node, ast.Attribute) and node.attr in FACTS


def _text(node: ast.AST) -> TypeGuard[ast.Constant]:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _literal_read(node: ast.AST) -> bool:
    if isinstance(node, ast.Subscript):
        return _fact(node.value) and _text(node.slice)
    if isinstance(node, ast.Attribute):
        return _fact(node.value) and node.attr not in MAPPING_METHODS
    if isinstance(node, ast.Compare):
        return _text(node.left) and isinstance(node.ops[0], (ast.In, ast.NotIn)) and _fact(node.comparators[0])
    if not isinstance(node, ast.Call) or not node.args:
        return False
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == "get":
        return _fact(func.value) and _text(node.args[0])
    return (
        isinstance(func, ast.Name)
        and func.id == "getattr"
        and len(node.args) > 1
        and _fact(node.args[0])
        and _text(node.args[1])
    )


def profile_terms(profiles: Collection[Path]) -> set[str]:
    """Return the name and every sidecar key path of each dataset profile in `profiles`."""
    terms: set[str] = set()
    for path in profiles:
        profile = load_dataset_profile(path)
        terms |= {profile.name, *profile.sidecar.values()}
    return terms


def _named(text: str, terms: Collection[str]) -> list[str]:
    return sorted(t for t in terms if re.search(rf"(?<![\w.-]){re.escape(t)}(?![\w-])", text))


def findings(paths: list[Path], root: Path = ROOT, terms: Collection[str] = ()) -> list[str]:
    """Return one ``path:line: what`` finding per literal-key read and per string naming one of `terms`."""
    found = []
    for path in paths:
        rel = path.relative_to(root).as_posix() if path.is_absolute() else path.as_posix()
        if rel.startswith(THIRD_PARTY) or not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            line = getattr(node, "lineno", 0)
            if _literal_read(node):
                read = ast.get_source_segment(source, node)
                found.append(f"{rel}:{line}: literal key read of a record's dataset facts: {read}")
            elif _text(node):
                found += [f"{rel}:{line}: dataset term {t!r}" for t in _named(str(node.value), terms)]
    return sorted(found, key=lambda f: (f.split(":")[0], int(f.split(":")[1]), f))


def default_paths(root: Path = ROOT) -> list[Path]:
    """Return every Python file of the 2.x packages' source."""
    return sorted(root.glob("packages/*/src/**/*.py"))


def main(argv: list[str]) -> int:
    """Check `argv`'s files, or the default set when none are given, against the profiles it names."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", action="append", type=Path, default=[], help="a dataset profile file")
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args(argv)
    hits = findings(args.files or default_paths(), terms=profile_terms(args.profile))
    for hit in hits:
        print(hit)
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
