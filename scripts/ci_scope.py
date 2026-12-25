"""Whether 2.x CI runs the execution shards of the core tests, for the push or pull request in the environment.

Standard library only, so a workflow runs it before any environment exists. Prints ``core=true`` or ``core=false``
from ``GITHUB_EVENT_NAME``, ``GITHUB_REF_NAME``, ``BASE_REF`` (a pull request's base branch) and ``CALLED_REF`` (the
``ref`` a calling workflow passed).

The execution shards are skipped only when every changed path is under ``packages/senselab/`` and no file they run
(`execution_reach`) reads the senselab tree, apart from `READERS`. A pull request and a push to a task branch are both
compared with their merge base on the base branch (the phase branch for a push). A call, a dispatch, and a push to
the integration branch or any ``2x/phase-<N>`` branch always run them.

Usage::

    python3 scripts/ci_scope.py [--root DIR]
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from limits_scope import changed_since, phase_branch, reached

ROOT = Path(__file__).resolve().parents[1]
SENSELAB = "packages/senselab/"
INTEGRATION = "2.x"
PHASE_REF = re.compile(r"2x/phase-\d+")
LINT = "packages/senselab-core/tests/lint"
"""The core shard that runs on every change, with the guard over `execution_reach`."""
EXECUTION = "packages/senselab-core/tests/runtime/execution"
"""The tests of the shards this script may skip."""
BACKENDS = "packages/senselab-core/tests/runtime/backends"
"""Worker modules the execution tests load by name rather than by import."""
SOURCES = ("packages/senselab-core/src", "packages/senselab-worker/src")
READERS: frozenset[str] = frozenset({"packages/senselab-core/tests/runtime/execution/services_gpu_test.py"})
"""Files in `execution_reach` that read the senselab tree and whose tests no core shard selects (gpu tier)."""
PATH_TYPES = frozenset({"Path", "PurePath", "PurePosixPath"})
RESOURCE_CALLS = frozenset({"files", "find_spec", "import_module", "spec_from_file_location"})
LITERAL = re.compile(r"(?:^|/)packages/senselab(?:/|$)")
GIT_TIMEOUT_S = 60
"""A bound on one local git query, which reads only the clone."""


def needs_core(changed: list[str]) -> bool:
    """Whether a changed path lies outside the senselab package."""
    return any(not path.startswith(SENSELAB) for path in changed)


def _name(func: ast.expr) -> str:
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _is_senselab(name: str) -> bool:
    return name.partition(".")[0] == "senselab"


def _anchor(node: ast.AST, rel: str, parent: dict[ast.AST, ast.AST]) -> tuple[str, ...] | None:
    """The repository-relative path parts a path expression starts from, or None when `node` starts none.

    A ``packages`` literal starts one where it is used as a path: in a path constructor, left of ``/`` or in an
    f-string.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(r"packages(/\S*)?", node.value):
        up = parent.get(node)
        as_path = (
            isinstance(up, ast.JoinedStr)
            or (isinstance(up, ast.BinOp) and isinstance(up.op, ast.Div) and up.left is node)
            or (isinstance(up, ast.Call) and _name(up.func) in PATH_TYPES)
        )
        return tuple(p for p in node.value.split("/") if p) if as_path else None
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "parents"
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, int)
    ):
        parents = PurePosixPath(rel).parents
        return tuple(p for p in parents[node.slice.value].parts if p != ".") if node.slice.value < len(parents) else ()
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "next" and node.args:
        named = {c.value for c in ast.walk(node.args[0]) if isinstance(c, ast.Constant) and isinstance(c.value, str)}
        if isinstance(node.args[0], ast.GeneratorExp) and "packages" in named:
            return ("packages",)
    return None


def _follow(node: ast.AST, parts: tuple[str, ...], parent: dict[ast.AST, ast.AST]) -> tuple[ast.AST, tuple[str, ...]]:
    """Extend `parts` through ``/ "constant"`` and ``.joinpath("constant", ...)``; the last node and its parts."""
    while True:
        up = parent.get(node)
        if isinstance(up, ast.Call) and _name(up.func) in PATH_TYPES and node in up.args:
            node = up
            continue
        if (
            isinstance(up, ast.BinOp)
            and isinstance(up.op, ast.Div)
            and up.left is node
            and isinstance(up.right, ast.Constant)
            and isinstance(up.right.value, str)
        ):
            parts, node = parts + tuple(p for p in up.right.value.split("/") if p), up
            continue
        call = parent.get(up) if isinstance(up, ast.Attribute) and up.value is node else None
        if (
            isinstance(up, ast.Attribute)
            and up.attr == "joinpath"
            and isinstance(call, ast.Call)
            and all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in call.args)
        ):
            parts = parts + tuple(p for a in call.args for p in str(getattr(a, "value", "")).split("/") if p)
            node = call
            continue
        return node, parts


def _continues(node: ast.AST, parent: dict[ast.AST, ast.AST]) -> bool:
    """Whether `node` is a part `_follow` reads from the path it extends: a ``/`` right operand or a joinpath argument."""
    up = parent.get(node)
    if isinstance(up, ast.BinOp) and isinstance(up.op, ast.Div) and up.right is node:
        return True
    return isinstance(up, ast.Call) and isinstance(up.func, ast.Attribute) and up.func.attr == "joinpath"


def _verdict(parts: tuple[str, ...]) -> bool | None:
    """True for a path into the senselab package, False for one elsewhere, None while it names no package yet."""
    if parts and parts[0] != "packages":
        return False
    if len(parts) < 2:
        return None
    return parts[1] == "senselab"


def _named_read(node: ast.AST) -> str | None:
    """The reason `node` imports or looks up a ``senselab`` resource, or None."""
    if isinstance(node, ast.Import) and any(_is_senselab(a.name) for a in node.names):
        return "import senselab"
    if isinstance(node, ast.ImportFrom) and not node.level and _is_senselab(node.module or ""):
        return "import senselab"
    if isinstance(node, ast.Call) and _name(node.func) in RESOURCE_CALLS:
        args = [*node.args, *(k.value for k in node.keywords)]
        if any(isinstance(a, ast.Constant) and isinstance(a.value, str) and _is_senselab(a.value) for a in args):
            return f"{_name(node.func)} of senselab"
    return None


class _Reads:
    """The reads of the senselab tree in one module (see `senselab_reads`)."""

    def __init__(self, source: str, rel: str) -> None:
        self.rel = rel
        self.tree = ast.parse(source)
        self.parent = {child: node for node in ast.walk(self.tree) for child in ast.iter_child_nodes(node)}
        self.prose = {
            id(n.value) for n in ast.walk(self.tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
        }
        self.found: set[str] = set()
        self.bound: dict[str, tuple[str, ...]] = {}

    def judge(self, node: ast.AST, parts: tuple[str, ...]) -> None:
        """Record a read when the path from `node` names senselab or is used before it names a package."""
        last, parts = _follow(node, parts, self.parent)
        verdict = _verdict(parts)
        up = self.parent.get(last)
        if verdict is None and isinstance(up, ast.Assign) and self.parent.get(up) is self.tree:
            targets = [t.id for t in up.targets if isinstance(t, ast.Name)]
            if len(targets) == len(up.targets) == 1:
                self.bound[targets[0]] = parts
                return
        if verdict is not False:
            self.found.add(f"{getattr(node, 'lineno', 0)}: {'/'.join(parts) or '<repository>'}")

    def visit(self, node: ast.AST) -> None:
        """Record what `node` reads, as an import, a literal or the start of a path."""
        if (reason := _named_read(node)) is not None:
            self.found.add(f"{getattr(node, 'lineno', 0)}: {reason}")
        if id(node) in self.prose or isinstance(self.parent.get(node), ast.Compare):
            return
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and LITERAL.search(node.value):
            self.found.add(f"{node.lineno}: {node.value}")
            return
        anchor = None if _continues(node, self.parent) else _anchor(node, self.rel, self.parent)
        if anchor is not None:
            self.judge(node, anchor)

    def run(self) -> list[str]:
        """Every read, the uses of module names bound to an unfinished path included, by line."""
        for node in ast.walk(self.tree):
            self.visit(node)
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in self.bound:
                self.judge(node, self.bound[node.id])
        return sorted(self.found, key=lambda f: (int(f.partition(":")[0]), f))


def senselab_reads(source: str, rel: str) -> list[str]:
    """``"line: reason"`` for each way the module at `rel` reaches the senselab tree.

    A read is an import or resource lookup of ``senselab``, a literal naming ``packages/senselab``, or a path from the
    repository root or ``packages/`` that names the senselab package or is used before it names a package (a walk).
    """
    return _Reads(source, rel).run()


def execution_reach(root: Path = ROOT) -> set[str]:
    """The files the execution shards run: their tests, the conftests above them, the backends, every core and worker
    source file, and what any of these imports, relative to `root`."""
    tests = root / EXECUTION
    starts = [p for p in tests.rglob("*.py") if p.name.endswith("_test.py") or p.name.startswith("test_")]
    starts += [
        d / "conftest.py" for d in (tests, *tests.parents) if root in (d, *d.parents) and (d / "conftest.py").is_file()
    ]
    starts += sorted((root / BACKENDS).rglob("*.py"))
    sources = {p.relative_to(root).as_posix() for source in SOURCES for p in (root / source).rglob("*.py")}
    return {p.relative_to(root).as_posix() for p in starts} | reached(starts, root, SOURCES) | sources


def unlisted_readers(root: Path = ROOT, readers: frozenset[str] = READERS) -> list[tuple[str, str]]:
    """``(path, "line: reason")`` for each read of the senselab tree in `execution_reach` outside `readers`."""
    return [
        (rel, finding)
        for rel in sorted(execution_reach(root) - readers)
        if rel.endswith(".py")
        for finding in senselab_reads((root / rel).read_text(encoding="utf-8"), rel)
    ]


def _merge_base(rev: str, root: Path) -> str:
    done = subprocess.run(
        ["git", "merge-base", "HEAD", rev], cwd=root, capture_output=True, text=True, timeout=GIT_TIMEOUT_S, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else ""


@dataclass(frozen=True)
class Event:
    """The workflow event: its name, ref name, a pull request's base branch and the ref a caller passed."""

    name: str
    ref_name: str
    base_ref: str = ""
    called_ref: str = ""

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Event:
        """The event in the environment a workflow step sets."""
        return cls(env["GITHUB_EVENT_NAME"], env["GITHUB_REF_NAME"], env["BASE_REF"], env["CALLED_REF"])


def core_runs(event: Event, root: Path = ROOT, phase: str | None = None) -> bool:
    """Whether the execution shards run; `phase` is the phase branch, read from ``origin`` when None."""
    if event.called_ref or event.name not in ("push", "pull_request"):
        return True
    if event.name == "push" and (event.ref_name == INTEGRATION or PHASE_REF.fullmatch(event.ref_name)):
        return True
    base_ref = event.base_ref if event.name == "pull_request" else phase or phase_branch(root)
    base = _merge_base(f"origin/{base_ref}", root)
    changed = changed_since(base, root) if base else None
    return changed is None or needs_core(changed) or bool(unlisted_readers(root))


def main(argv: list[str] | None = None) -> int:
    """Print the ``core=`` output line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    print(f"core={str(core_runs(Event.from_env(os.environ), args.root)).lower()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
