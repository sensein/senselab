"""Fail when task, backend or pipeline code holds a dataset fact, which reaches it only as a declared slice (P-12).

Checked are the modules of ``packages/*/src`` under a ``tasks`` or ``pipelines`` package, named ``tasks`` or
``pipelines`` or ``*_backend``, named by the registry (the params, worker and ``worker_sources`` modules of each
registered task and backend), naming a worker (``worker=`` or ``WORKER_MODULE``), or declaring a task, backend or
pipeline (``@task``, ``Pipeline(...)``, ``Pipeline.from_graph(...)``, ``TaskSpec.model_validate(...)``, however imported);
``ADAPTERS``, which read dataset formats, and the ``kernel``, ``testing`` and ``vendor`` subpackages are not. Two checks:

- structural: a read of a dataset fact by a literal key. A fact is ``x.entities``, ``x.sidecar`` or a profile section
  (``x.fitted``, ...), however reached (``getattr``, ``x["sidecar"]``, ``dict(...)``, ``{**...}``, or a name bound to
  one in the same function: an assignment of any form, a loop over facts, or a parameter passed one). A literal is a
  string, a constant f-string, or a module-level or imported string constant. A read is a subscript, ``.get`` and its
  kind, ``getattr``, a membership test, a non-mapping attribute, a ``match`` mapping pattern, or a comparison with a
  key the code iterates.
- deny-list: a string used as a key or compared with one that is exactly a dataset profile's name or one of its
  sidecar key paths, for each profile given with ``--profile``.

Usage::

    uv run python scripts/check_dataset_coupling.py [--profile PROFILE ...]            # packages/*/src
    uv run python scripts/check_dataset_coupling.py [--profile PROFILE ...] FILE ...   # just these (pre-commit)
"""

from __future__ import annotations

import argparse
import ast
import functools
import sys
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path, PurePosixPath

from senselab_core.kernel.dataset_profile import SECTIONS
from senselab_core.runtime.call import packaged
from senselab_core.runtime.datasets import load_dataset_profile

ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = (
    "packages/senselab-core/src/senselab_core/runtime/layout.py",
    "packages/senselab-core/src/senselab_core/runtime/bep028.py",
    "packages/senselab-core/src/senselab_core/runtime/datasets.py",
    "packages/senselab-core/src/senselab_core/testing/synth_cohort.py",
)
"""The dataset adapters: they read dataset formats, so neither check applies to them."""
SCOPES = frozenset({"tasks", "pipelines"})
UNSCOPED = frozenset({"kernel", "testing", "vendor"})
"""The subpackages of a package whose modules are not checked."""
DECLARING = frozenset({"task", "backend", "TaskSpec", "BackendSpec", "Pipeline"})
CONSTRUCTORS = frozenset({"from_graph", "model_validate"})
FACTS = frozenset({"entities", "sidecar", *SECTIONS})
KEYED_CALLS = frozenset({"get", "pop", "setdefault"})
COPIES = frozenset({"dict", "FrozenMapping", "MappingProxyType", "thawed"})
ITERATIONS = frozenset({"keys", "items"})
MAPPING_METHODS = frozenset(name for name in dir(Mapping) if not name.startswith("_"))
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def module_name(rel: str) -> str:
    """Return the dotted module name of the root-relative path `rel` (below ``packages/<dist>/src`` when there)."""
    parts = PurePosixPath(rel).with_suffix("").parts
    parts = parts[3:] if parts[:1] == ("packages",) and parts[2:3] == ("src",) else parts
    return ".".join(parts[:-1] if parts[-1:] == ("__init__",) else parts)


def unscoped(rel: str) -> bool:
    """Whether `rel` is a declared adapter or lies in the ``kernel``, ``testing`` or ``vendor`` subpackage of a package."""
    path = PurePosixPath(rel)
    parts = path.parts[3:] if path.parts[:1] == ("packages",) and path.parts[2:3] == ("src",) else path.parts
    return rel in ADAPTERS or (len(parts) > 2 and parts[1] in UNSCOPED)


def in_scope(rel: str, tree: ast.Module, workers: Collection[str] = ()) -> bool:
    """Whether the module at root-relative `rel`, parsed as `tree`, is a task, backend or pipeline module.

    `workers` are the module names some backend names as its worker; each of them is in scope.
    """
    if unscoped(rel):
        return False
    path = PurePosixPath(rel)
    named = bool(SCOPES & set(path.parts[:-1])) or path.stem in SCOPES or path.stem.endswith("_backend")
    return named or module_name(rel) in workers or _declares(tree)


def _declares(tree: ast.Module) -> bool:
    """Whether `tree` calls a declaring name, however it was imported, or its ``from_graph`` / ``model_validate``."""
    renamed = {
        a.asname or a.name: a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names
    }
    for node in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        name = _called_name(node.func)
        if name in CONSTRUCTORS and isinstance(node.func, ast.Attribute):
            name = _called_name(node.func.value)
        if renamed.get(name or "", name) in DECLARING:
            return True
    return False


def _called_name(node: ast.AST) -> str | None:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None


@functools.cache
def registered_modules() -> frozenset[str]:
    """Return the modules every registered task and backend is declared in or runs in: params, worker and sources."""
    registry = packaged().registry
    names: set[str] = set()
    for task in registry.tasks():
        names.add(task.params.__module__)
        for backend in registry.backends(task.name):
            names |= {backend.params.__module__, backend.worker, *backend.worker_sources}
    return frozenset(n for n in names if n)


def worker_modules(paths: Collection[Path], root: Path) -> frozenset[str]:
    """Return the module names that ``worker=`` keywords and ``WORKER_MODULE`` constants in `paths` name."""
    named: set[str] = set()
    for path in paths:
        text = path.read_text(encoding="utf-8")
        if "worker" not in text.lower():
            continue
        module = _Module(path, root, constants_only=True)
        named |= {v for k, v in module.constants.items() if k == "WORKER_MODULE"}
        for node in ast.walk(module.tree):
            if isinstance(node, ast.Call):
                named |= {v for k in node.keywords if k.arg == "worker" and (v := module.literal(k.value)) is not None}
    return frozenset(named)


def _own(scope: ast.AST) -> Iterator[ast.AST]:
    """Yield the nodes of `scope` that are not inside a function it holds (those functions themselves included)."""
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, FUNCTIONS):
            pending.extend(ast.iter_child_nodes(node))


_CONSTANTS: dict[Path, dict[str, str]] = {}


def _constants(path: Path, root: Path, seen: frozenset[Path]) -> dict[str, str]:
    """Return the module-level string constants of the module at `path`, read once per process."""
    if path not in _CONSTANTS:
        _CONSTANTS[path] = _Module(path, root, seen, constants_only=True).constants
    return _CONSTANTS[path]


class _Module:
    """One module: its string constants, the local names that hold a fact, and the names iterating a fact's keys."""

    def __init__(
        self, path: Path, root: Path, seen: frozenset[Path] = frozenset(), *, constants_only: bool = False
    ) -> None:
        self.path, self.root, self.source = path, root, path.read_text(encoding="utf-8")
        self.tree = ast.parse(self.source)
        self.constants: dict[str, str] = {}
        for node in self.tree.body:
            if isinstance(node, ast.ImportFrom):
                self._import(node, seen | {path})
            target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None
            target = node.target if isinstance(node, ast.AnnAssign) else target
            if isinstance(target, ast.Name) and (text := self.literal(getattr(node, "value", None))) is not None:
                self.constants[target.id] = text
        self.scopes: list[ast.AST] = [self.tree]
        self.aliases: dict[ast.AST, set[str]] = {self.tree: set()}
        self.keys: dict[ast.AST, set[str]] = {self.tree: set()}
        self.current: set[str] = set()
        self.current_keys: set[str] = set()
        if constants_only:
            return
        self.scopes += [n for n in ast.walk(self.tree) if isinstance(n, FUNCTIONS)]
        self.functions = {n.name: n for n in self.scopes if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)}
        self.aliases = {scope: set() for scope in self.scopes}
        while bound := [
            (at, name) for scope in self.scopes for at, name in self._bindings(scope) if name not in self.aliases[at]
        ]:
            for at, name in bound:
                self.aliases[at].add(name)
        self.keys = {scope: set(self._iterations(self.enter(scope))) for scope in self.scopes}

    def enter(self, scope: ast.AST) -> ast.AST:
        """Read names as `scope` binds them, and return it."""
        self.current = self.aliases[scope]
        return scope

    def _bindings(self, scope: ast.AST) -> list[tuple[ast.AST, str]]:
        """Return `(scope, name)` for each name bound to a fact in `scope`, or in a function it passes one to."""
        found: list[tuple[ast.AST, str]] = []
        for node in _own(self.enter(scope)):
            if isinstance(node, ast.Assign):
                found += [(scope, n) for t in node.targets for n in self._pairs(t, node.value)]
            elif isinstance(node, ast.AnnAssign | ast.NamedExpr) and node.value is not None:
                found += [(scope, n) for n in self._pairs(node.target, node.value)]
            elif isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
                listed = node.iter.elts if isinstance(node.iter, ast.List | ast.Tuple | ast.Set) else []
                if isinstance(node.target, ast.Name) and any(self.fact(e) for e in listed):
                    found.append((scope, node.target.id))
            elif isinstance(node, ast.Call):
                found += self._passed(node)
        return found

    def _pairs(self, target: ast.AST, value: ast.AST) -> Iterator[str]:
        if isinstance(target, ast.Name) and self.fact(value):
            yield target.id
        elif isinstance(target, ast.Tuple | ast.List) and isinstance(value, ast.Tuple | ast.List):
            if len(target.elts) == len(value.elts):
                for t, v in zip(target.elts, value.elts, strict=True):
                    yield from self._pairs(t, v)

    def _passed(self, node: ast.Call) -> list[tuple[ast.AST, str]]:
        """Return `(function, parameter)` for each fact `node` passes to a lambda or a function of this module."""
        func = node.func
        callee: ast.AST | None = func if isinstance(func, ast.Lambda) else None
        if isinstance(func, ast.Name):
            callee = self.functions.get(func.id)
        if not isinstance(callee, FUNCTIONS):
            return []
        positional = [a.arg for a in (*callee.args.posonlyargs, *callee.args.args)]
        named = {*positional, *(a.arg for a in callee.args.kwonlyargs)}
        found: list[tuple[ast.AST, str]] = [
            (callee, p) for p, a in zip(positional, node.args, strict=False) if self.fact(a)
        ]
        return found + [(callee, k.arg) for k in node.keywords if k.arg in named and self.fact(k.value)]

    def _import(self, node: ast.ImportFrom, seen: frozenset[Path]) -> None:
        base = self.path.parent
        for _ in range(max(node.level - 1, 0)):
            base = base.parent
        parts = (node.module or "").split(".") if node.module else []
        candidates = [base.joinpath(*parts).with_suffix(".py")] if parts else []
        if node.level == 0 and parts:
            candidates += [src.joinpath(*parts).with_suffix(".py") for src in self.root.glob("packages/*/src")]
        found = next((c for c in candidates if c.is_file() and c not in seen), None)
        if found is not None:
            other = _constants(found, self.root, seen)
            self.constants.update({a.asname or a.name: other[a.name] for a in node.names if a.name in other})

    def literal(self, node: ast.AST | None) -> str | None:
        """Return the string `node` always evaluates to, or None."""
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, str) else None
        if isinstance(node, ast.Name):
            return self.constants.get(node.id)
        if isinstance(node, ast.FormattedValue) and node.format_spec is None and node.conversion == -1:
            return self.literal(node.value)
        if isinstance(node, ast.JoinedStr):
            parts = [self.literal(v) for v in node.values]
            return None if None in parts else "".join(p for p in parts if p is not None)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = self.literal(node.left), self.literal(node.right)
            return None if left is None or right is None else left + right
        return None

    def fact(self, node: ast.AST | None) -> bool:
        """Whether `node` evaluates to a dataset fact: a record's entities or sidecar, or a profile section."""
        if isinstance(node, ast.Call):
            return self._fact_call(node)
        if isinstance(node, ast.Attribute):
            return node.attr in FACTS
        if isinstance(node, ast.Name):
            return node.id in self.current
        if isinstance(node, ast.Dict):
            return any(k is None and self.fact(v) for k, v in zip(node.keys, node.values, strict=True))
        return isinstance(node, ast.Subscript) and self.literal(node.slice) in FACTS

    def _fact_call(self, node: ast.Call) -> bool:
        func = node.func
        if isinstance(func, ast.Attribute):
            return func.attr in FACTS
        name = func.id if isinstance(func, ast.Name) else None
        if name == "getattr" and len(node.args) > 1:
            return self.literal(node.args[1]) in FACTS
        return name in COPIES and len(node.args) == 1 and self.fact(node.args[0])

    def _iterations(self, scope: ast.AST) -> Iterator[str]:
        """Yield the names `scope` binds to a fact's keys by a loop or comprehension over it, its keys or items."""
        for node in _own(scope):
            if isinstance(node, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
                loops: list[ast.comprehension | ast.For | ast.AsyncFor] = list(node.generators)
            elif isinstance(node, ast.For | ast.AsyncFor):
                loops = [node]
            else:
                continue
            for loop in loops:
                iterated, target = loop.iter, loop.target
                if isinstance(iterated, ast.Call) and isinstance(iterated.func, ast.Attribute):
                    if iterated.func.attr not in ITERATIONS:
                        continue
                    if iterated.func.attr == "items" and isinstance(target, ast.Tuple):
                        target = target.elts[0]
                    iterated = iterated.func.value
                if self.fact(iterated) and isinstance(target, ast.Name):
                    yield target.id

    def keyed(self, node: ast.AST) -> Iterator[tuple[ast.AST, ast.AST | None, str | None]]:
        """Yield `(node, mapping, key)` for each string `node` uses as a key: what holds the key, and the key."""
        if isinstance(node, ast.Subscript):
            yield node, node.value, self.literal(node.slice)
        elif isinstance(node, ast.Call):
            yield from self._call_keys(node)
        elif isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            for op, left, right in zip(node.ops, operands, operands[1:], strict=False):
                if isinstance(op, ast.Eq | ast.NotEq):
                    yield node, left, self.literal(right)
                if isinstance(op, ast.Eq | ast.NotEq | ast.In | ast.NotIn):
                    yield node, right, self.literal(left)
        elif isinstance(node, ast.Dict | ast.MatchMapping):
            yield from ((node, None, self.literal(k)) for k in node.keys)

    def _call_keys(self, node: ast.Call) -> Iterator[tuple[ast.AST, ast.AST | None, str | None]]:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in KEYED_CALLS:
            given = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "key"), None)
            yield node, func.value, self.literal(given)
        elif isinstance(func, ast.Name) and func.id == "getattr" and len(node.args) > 1:
            yield node, node.args[0], self.literal(node.args[1])

    def subject(self, pattern: ast.MatchMapping) -> ast.AST | None:
        """Return the subject of the `match` whose case holds `pattern`."""
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Match) and any(pattern in ast.walk(case.pattern) for case in node.cases):
                return node.subject
        return None


def _reads(module: _Module, node: ast.AST, mapping: ast.AST | None, key: str | None) -> bool:
    """Whether `node`, using `key` as a key of `mapping`, reads a dataset fact by a literal key."""
    if key is None:
        return False
    if isinstance(node, ast.MatchMapping):
        return module.fact(module.subject(node))
    if isinstance(mapping, ast.Name) and mapping.id in module.current_keys:
        return True
    return module.fact(mapping)


def profile_terms(profiles: Collection[Path]) -> set[str]:
    """Return the name and every sidecar key path of each dataset profile in `profiles`."""
    terms: set[str] = set()
    for path in profiles:
        profile = load_dataset_profile(path)
        terms |= {profile.name, *profile.sidecar.values()}
    return terms


def _module_findings(module: _Module, terms: Collection[str]) -> Iterator[tuple[int, str]]:
    for scope in module.scopes:
        module.enter(scope)
        module.current_keys = module.keys[scope]
        for node in _own(scope):
            yield from _node_findings(module, node, terms)


def _node_findings(module: _Module, node: ast.AST, terms: Collection[str]) -> Iterator[tuple[int, str]]:
    line = getattr(node, "lineno", 0)
    if isinstance(node, ast.Attribute) and module.fact(node.value) and node.attr not in MAPPING_METHODS:
        yield line, f"literal key read of a dataset fact: {ast.get_source_segment(module.source, node)}"
    read = False
    for found, mapping, key in module.keyed(node):
        if not read and _reads(module, found, mapping, key):
            read = True
            yield line, f"literal key read of a dataset fact: {ast.get_source_segment(module.source, found)}"
        if key in terms:
            yield line, f"dataset term {key!r}"


def findings(paths: list[Path], root: Path = ROOT, terms: Collection[str] = ()) -> list[str]:
    """Return one ``path:line: what`` finding per literal-key read and per key naming one of `terms`."""
    found: set[tuple[str, int, str]] = set()
    workers = worker_modules(default_paths(root), root) | registered_modules()
    for path in paths:
        rel = path.relative_to(root).as_posix() if path.is_absolute() else path.as_posix()
        if path.is_file() and in_scope(rel, ast.parse(path.read_text(encoding="utf-8")), workers):
            found |= {(rel, line, what) for line, what in _module_findings(_Module(path, root), terms)}
    return [f"{rel}:{line}: {what}" for rel, line, what in sorted(found)]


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
