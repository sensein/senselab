"""The code-version record (`code-versions@1`): each declaration's version and the digest of its implementation.

A task's implementation is the module that declared it; a backend's adds its worker modules. Each set is closed
over the modules it imports from its own top-level package, and each module is hashed as normalised source
(`source@2`): docstrings, comments, formatting and the `version` argument of class decorators are left out.

`declared(registry)` takes the current entries, `findings(record, current)` names what disagrees with the record,
`describe` words one finding, and `rerecord` returns the record updated where that needs no declaration from the
author, or where `output_unchanged` declares a refactor.
"""

import ast
import importlib.util
import json
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import Literal, NamedTuple

from packaging.version import Version
from senselab_worker.digest import identity_digest

from senselab_core.kernel.declare import Registry

FORMAT = "code-versions@1"
SOURCE_TAG = "source@2"
Problem = Literal["unrecorded", "removed", "changed", "bumped", "lowered"]


class Entry(NamedTuple):
    """A declaration's version and the digest of each module of its implementation, by dotted name."""

    version: str
    modules: dict[str, str]


class Finding(NamedTuple):
    """A declaration `name` whose `current` entry disagrees with its `recorded` one (None when absent)."""

    name: str
    problem: Problem
    recorded: Entry | None
    current: Entry | None

    def changed_modules(self) -> list[str]:
        """Return the modules whose digest differs between the two entries, or that only one of them holds."""
        old = self.recorded.modules if self.recorded else {}
        new = self.current.modules if self.current else {}
        return sorted(m for m in old.keys() | new.keys() if old.get(m) != new.get(m))


class Refused(ValueError):
    """`rerecord` refuses to change the record: a finding needs the author's decision first."""


class _Normalise(ast.NodeTransformer):
    """Drop every bare string statement and the `version` argument of each class decorator."""

    def visit_Expr(self, node: ast.Expr) -> ast.Expr | None:
        return None if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) else node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        for decorator in node.decorator_list:
            if isinstance(decorator, ast.Call):
                decorator.keywords = [k for k in decorator.keywords if k.arg != "version"]
        self.generic_visit(node)
        return node


def _origin(module: str) -> Path:
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None or not spec.origin.endswith(".py"):
        raise LookupError(f"module {module!r} has no Python source")
    return Path(spec.origin)


def _file(module: str) -> str:
    """Return `module`'s source file relative to its top-level package's parent, or its name when it has none."""
    try:
        path = _origin(module)
    except (LookupError, ImportError):
        return module
    return path.relative_to(path.parents[module.count(".") + (path.name == "__init__.py")]).as_posix()


def _is_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _imports(module: str, path: Path, tree: ast.Module) -> set[str]:
    """Return the modules of `module`'s own top-level package that `tree`, its source at `path`, imports."""
    top = module.split(".", maxsplit=1)[0]
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                base = ".".join([*parts[: len(parts) - node.level + 1], *([node.module] if node.module else [])])
            if base.split(".")[0] == top:
                found |= {f"{base}.{a.name}" if _is_module(f"{base}.{a.name}") else base for a in node.names}
    return {m for m in found if m.split(".")[0] == top}


def _closure(roots: Iterable[str], digests: dict[str, tuple[str, set[str]]]) -> dict[str, str]:
    """Return the digest of each module in the import closure of `roots`, caching each module in `digests`."""
    todo, seen = list(roots), set[str]()
    while todo:
        module = todo.pop()
        if module in seen:
            continue
        seen.add(module)
        if module not in digests:
            path = _origin(module)
            tree = ast.parse(path.read_text("utf-8"), filename=str(path))
            imported = _imports(module, path, tree)
            digests[module] = identity_digest(SOURCE_TAG, ast.unparse(_Normalise().visit(tree))), imported
        todo += digests[module][1]
    return {m: digests[m][0] for m in sorted(seen)}


def _roots(registry: Registry) -> dict[str, tuple[str, list[str]]]:
    """Map each declaration to its version and the modules its implementation starts from."""
    roots: dict[str, tuple[str, list[str]]] = {}
    for task in registry.tasks():
        declared: list[tuple[str, str, str | None, list[str]]] = [
            (task.name, task.version, registry.module(task.name), [])
        ]
        declared += [
            (f"{task.name}/{b.name}", b.version, registry.module(task.name, b.name), [b.worker, *b.worker_sources])
            for b in registry.backends(task.name)
        ]
        for name, version, module, workers in declared:
            if module is None:
                raise LookupError(f"{name}: the registry records no declaring module; declare it with declare_module")
            roots[name] = version, [module, *workers]
    return roots


def declared(registry: Registry) -> dict[str, Entry]:
    """Return the entry of each task (`<task>`) and backend (`<task>/<backend>`) `registry` declares.

    Raises:
        LookupError: a declaration has no recorded module, or a module of its implementation has no Python source.
    """
    digests: dict[str, tuple[str, set[str]]] = {}
    return {name: Entry(version, _closure(roots, digests)) for name, (version, roots) in _roots(registry).items()}


def findings(record: Mapping[str, Entry], current: Mapping[str, Entry]) -> list[Finding]:
    """Return each declaration whose current entry is not the recorded one, by name."""
    found: list[Finding] = []
    for name in sorted(record.keys() | current.keys()):
        old, new = record.get(name), current.get(name)
        if old == new:
            continue
        if old is None or new is None:
            found.append(Finding(name, "unrecorded" if old is None else "removed", old, new))
        elif Version(new.version) != Version(old.version):
            found.append(
                Finding(name, "bumped" if Version(new.version) > Version(old.version) else "lowered", old, new)
            )
        else:
            found.append(Finding(name, "changed", old, new))
    return found


def describe(finding: Finding, command: str) -> str:
    """Word `finding`, naming the command that records the author's choice; `command` runs the record script."""
    name, old, new = finding.name, finding.recorded, finding.current
    if finding.problem == "unrecorded":
        return f"{name}: no recorded entry; record it with `{command}`."
    if finding.problem == "removed":
        return f"{name}: recorded but no longer declared; drop it with `{command}`."
    assert old is not None and new is not None
    if finding.problem == "bumped":
        return f"{name}: version {old.version} -> {new.version} is not recorded; record it with `{command}`."
    if finding.problem == "lowered":
        return f"{name}: version {new.version} is below the recorded {old.version}; restore a version >= {old.version}."
    return (
        f"{name}: {', '.join(_file(m) for m in finding.changed_modules())} changed at version {new.version}. "
        f"If the output changed, raise its version above {new.version} and run `{command}`; "
        f"if it did not, run `{command} --output-unchanged {name}`."
    )


def rerecord(
    record: Mapping[str, Entry], current: Mapping[str, Entry], output_unchanged: Collection[str]
) -> dict[str, Entry]:
    """Return `current` as the new record: new, removed and bumped entries recorded, changed ones only if named.

    A changed entry, its version unchanged, is re-recorded at that version only when `output_unchanged` names it.

    Raises:
        Refused: a changed entry `output_unchanged` does not name, a lowered version, or a name in `output_unchanged`
            that is not a changed entry.
    """
    found = {f.name: f for f in findings(record, current)}
    changed = {name for name, f in found.items() if f.problem == "changed"}
    refusals = [
        f"{f.name}: {f.problem}"
        for f in found.values()
        if f.problem == "lowered" or f.name in changed - set(output_unchanged)
    ]
    refusals += [f"{name}: not changed at its recorded version" for name in sorted(set(output_unchanged) - changed)]
    if refusals:
        hint = " ".join(sorted(changed - set(output_unchanged)))
        raise Refused("; ".join(refusals) + (f". If only refactored: --output-unchanged {hint}" if hint else ""))
    return dict(sorted(current.items()))


def read_record(path: Path) -> dict[str, Entry]:
    """Return the record at `path`, or an empty one when the file does not exist.

    Raises:
        ValueError: if the file is not `code-versions@1`.
    """
    if not path.exists():
        return {}
    data = json.loads(path.read_text("utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{path.name} is not {FORMAT}")
    return {name: Entry(e["version"], dict(e["modules"])) for name, e in data["declarations"].items()}


def write_record(path: Path, record: Mapping[str, Entry]) -> None:
    """Write `record` to `path` as `code-versions@1`, sorted."""
    declarations = {
        n: {"version": e.version, "modules": dict(sorted(e.modules.items()))} for n, e in sorted(record.items())
    }
    path.write_text(json.dumps({"format": FORMAT, "declarations": declarations}, indent=4) + "\n", "utf-8")
