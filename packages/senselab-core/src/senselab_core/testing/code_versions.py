"""The code-version record (`code-versions@3`): each declaration's version and the digests of its implementation.

A task's implementation is the module that declared it and its declared `data_sources`; a backend's adds its worker
modules. The modules are closed over their imports from their own top-level package and the kernel packages
(`senselab_core`, `senselab_worker`; the vendored tree excluded). Each module is hashed as `normalised` source
(`source@2`), each data file as its bytes (`file@1`). A packaged file read in the declaring package's modules of the
closure must be one of the entry's `data_sources` (`UndeclaredData`).

`declared(registry)` takes the current entries, `findings(record, current)` names what disagrees with the record,
`describe` words one finding, `rerecord` returns the record updated where the author's flags allow it, and `attested`
lists what one record re-recorded at an unchanged version against another.
"""

import ast
import importlib.util
import json
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from importlib import resources
from pathlib import Path
from typing import Literal, NamedTuple

from packaging.version import Version
from senselab_worker.digest import file_digest, identity_digest

from senselab_core.kernel.declare import Registry

FORMAT = "code-versions@3"
SOURCE_TAG = "source@2"
DATA_TAG = "file@1"
VENDORED = "senselab_core.vendor"
"""The vendored third-party tree, outside every closure; its own checks pin it."""
KERNEL = (Registry.__module__.split(".", maxsplit=1)[0], identity_digest.__module__.split(".", maxsplit=1)[0])
"""The kernel packages every closure follows besides the declaring one."""
Problem = Literal["unrecorded", "removed", "changed", "bumped", "lowered"]


class Entry(NamedTuple):
    """A declaration's version and the digest of each source: a dotted module or a `<package>/<path>` data file."""

    version: str
    sources: dict[str, str]


class Finding(NamedTuple):
    """A declaration `name` whose `current` entry disagrees with its `recorded` one (None when absent)."""

    name: str
    problem: Problem
    recorded: Entry | None
    current: Entry | None

    def changed_sources(self) -> list[str]:
        """Return the sources whose digest differs between the two entries, or that only one of them holds."""
        old = self.recorded.sources if self.recorded else {}
        new = self.current.sources if self.current else {}
        return sorted(s for s in old.keys() | new.keys() if old.get(s) != new.get(s))


class Refused(ValueError):
    """`rerecord` refuses to change the record: a finding needs the author's decision first."""


class UndeclaredData(LookupError):
    """A packaged file read in an entry's closure is not among its `data_sources`, or its path cannot be resolved."""


UNHASHED_ARGUMENTS = frozenset({"version", "input_forms", "by_position", "reply_changes", "other_counts"})
"""The class decorator arguments outside the hash: the version, the contract harness's input forms, the ports before
which no `drop` may come, which refuse a graph and shape no output, and what the counts of a note mean."""


class _Normalise(ast.NodeTransformer):
    """Drop every bare string statement and each class decorator's `UNHASHED_ARGUMENTS`."""

    def visit_Expr(self, node: ast.Expr) -> ast.Expr | None:
        return None if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) else node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        for decorator in node.decorator_list:
            if isinstance(decorator, ast.Call):
                decorator.keywords = [k for k in decorator.keywords if k.arg not in UNHASHED_ARGUMENTS]
        self.generic_visit(node)
        return node


def normalised(source: str) -> str:
    """Return `source` as hashed: unparsed without docstrings or `UNHASHED_ARGUMENTS`, non-ASCII escaped."""
    return ast.unparse(_Normalise().visit(ast.parse(source))).encode("ascii", "backslashreplace").decode("ascii")


def _origin(module: str) -> Path:
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None or not spec.origin.endswith(".py"):
        raise LookupError(f"module {module!r} has no Python source")
    return Path(spec.origin)


def _file(source: str) -> str:
    """Return a source as a path: a data file as is, a module's file relative to its top-level package's parent."""
    if "/" in source:
        return source
    try:
        path = _origin(source)
    except (LookupError, ImportError):
        return source
    return path.relative_to(path.parents[source.count(".") + (path.name == "__init__.py")]).as_posix()


def _is_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _followed(module: str, packages: Collection[str]) -> bool:
    return module.split(".", maxsplit=1)[0] in packages and not (module + ".").startswith(VENDORED + ".")


def _imports(module: str, path: Path, tree: ast.Module, packages: Collection[str]) -> set[str]:
    """Return the modules of `packages` that `tree`, the source of `module` at `path`, imports."""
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
            if _followed(base, packages):
                found |= {f"{base}.{a.name}" if _is_module(f"{base}.{a.name}") else base for a in node.names}
    return {m for m in found if _followed(m, packages)}


def _is_files(func: ast.expr) -> bool:
    """Whether `func` is `resources.files`, `importlib.resources.files` or a bare `files`."""
    if isinstance(func, ast.Name):
        return func.id == "files"
    owner = func.value if isinstance(func, ast.Attribute) and func.attr == "files" else None
    return (isinstance(owner, ast.Name) and owner.id == "resources") or (
        isinstance(owner, ast.Attribute) and owner.attr == "resources"
    )


def _data_reads(module: str, tree: ast.Module) -> set[str]:
    """Return each packaged path `tree` reads through `resources.files(...)`, as `<package>/<path>`.

    Raises:
        UndeclaredData: a path part is neither a string literal nor a module-level string constant.
    """
    constants = {
        t.id: s.value.value
        for s in tree.body
        if isinstance(s, ast.Assign) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str)
        for t in s.targets
        if isinstance(t, ast.Name)
    }
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def text(node: ast.expr | None) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return constants.get(node.id) if isinstance(node, ast.Name) else None

    reads: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _is_files(node.func)):
            continue
        parts = [text(node.args[0] if node.args else None)]
        here: ast.AST = node
        while True:
            up = parents.get(here)
            call = parents.get(up) if isinstance(up, ast.Attribute) and up.attr == "joinpath" else None
            if isinstance(call, ast.Call) and call.func is up:
                parts += [text(a) for a in call.args]
                here = call
            elif isinstance(up, ast.BinOp) and isinstance(up.op, ast.Div) and up.left is here:
                parts.append(text(up.right))
                here = up
            else:
                break
        if any(p is None for p in parts):
            raise UndeclaredData(f"{module}: cannot resolve a packaged data path; build it from string constants")
        package, *rest = [p for p in parts if p is not None]
        reads.add("/".join([*package.split("."), *rest]))
    return reads


class _Module(NamedTuple):
    digest: str
    imports: set[str]
    reads: set[str] | UndeclaredData
    """The packaged paths it reads, or why they cannot be resolved (raised only where the reads are checked)."""


def _closure(roots: Iterable[str], packages: Collection[str], cache: dict[str, _Module]) -> list[str]:
    """Return the modules in the import closure of `roots` within `packages`, filling `cache`."""
    todo, seen = list(roots), set[str]()
    while todo:
        module = todo.pop()
        if module in seen:
            continue
        seen.add(module)
        if module not in cache:
            path = _origin(module)
            source = path.read_text("utf-8")
            tree = ast.parse(source, filename=str(path))
            try:
                reads: set[str] | UndeclaredData = _data_reads(module, tree)
            except UndeclaredData as unresolved:
                reads = unresolved
            cache[module] = _Module(
                identity_digest(SOURCE_TAG, normalised(source)),
                _imports(module, path, tree, (*KERNEL, module.split(".", maxsplit=1)[0])),
                reads,
            )
        todo += [m for m in cache[module].imports if _followed(m, packages)]
    return sorted(seen)


def _data_digest(source: str) -> str:
    package, _, path = source.partition("/")
    resource = resources.files(package).joinpath(path)
    if not resource.is_file():
        raise LookupError(f"data source {source!r} names no packaged file")
    return file_digest(DATA_TAG, str(resource))


def _entry(name: str, version: str, roots: list[str], data: tuple[str, ...], cache: dict[str, _Module]) -> Entry:
    top = roots[0].split(".", maxsplit=1)[0]
    modules = _closure(roots, (*KERNEL, top), cache)
    files = {f"{top}/{path}" for path in data}
    reads: set[str] = set()
    for module in (m for m in modules if m.split(".", maxsplit=1)[0] == top):
        found = cache[module].reads
        if isinstance(found, UndeclaredData):
            raise found
        reads |= found
    undeclared = sorted(reads - files)
    if undeclared:
        raise UndeclaredData(f"{name}: reads {', '.join(undeclared)}; add each to its data_sources")
    sources = {m: cache[m].digest for m in modules} | {f: _data_digest(f) for f in files}
    return Entry(version, dict(sorted(sources.items())))


def declared(registry: Registry) -> dict[str, Entry]:
    """Return the entry of each task (`<task>`) and backend (`<task>/<backend>`) `registry` declares.

    Raises:
        UndeclaredData: an entry reads a packaged file it does not declare.
        LookupError: a declaration has no recorded module, a module of its implementation has no Python source, or a
            declared data source names no packaged file.
    """
    cache: dict[str, _Module] = {}
    entries: dict[str, Entry] = {}
    for task in registry.tasks():
        declarations: list[tuple[str, str, str | None, list[str], tuple[str, ...]]] = [
            (task.name, task.version, registry.module(task.name), [], task.data_sources)
        ]
        declarations += [
            (
                f"{task.name}/{b.name}",
                b.version,
                registry.module(task.name, b.name),
                [b.worker, *b.worker_sources],
                b.data_sources,
            )
            for b in registry.backends(task.name)
        ]
        for name, version, module, workers, data in declarations:
            if module is None:
                raise LookupError(f"{name}: the registry records no declaring module; declare it with declare_module")
            entries[name] = _entry(name, version, [module, *workers], data, cache)
    return entries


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


def _changed_files(finding: Finding) -> str:
    return ", ".join(_file(s) for s in finding.changed_sources())


def describe(finding: Finding, command: str) -> str:
    """Word `finding`, naming the command that records the author's choice; `command` runs the record script."""
    name, old, new = finding.name, finding.recorded, finding.current
    if finding.problem == "unrecorded":
        return f"{name}: no recorded entry; record it with `{command} --new {name}`."
    if finding.problem == "removed":
        return f"{name}: recorded but no longer declared; drop it with `{command}`."
    assert old is not None and new is not None
    if finding.problem == "bumped":
        return f"{name}: version {old.version} -> {new.version} is not recorded; record it with `{command}`."
    if finding.problem == "lowered":
        return f"{name}: version {new.version} is below the recorded {old.version}; restore a version >= {old.version}."
    return (
        f"{name}: {_changed_files(finding)} changed at version {new.version}. "
        f"If the output changed, raise its version above {new.version} and run `{command}`; "
        f"if it did not, run `{command} --output-unchanged {name}`."
    )


def rerecord(
    record: Mapping[str, Entry],
    current: Mapping[str, Entry],
    *,
    output_unchanged: Collection[str] = (),
    unchanged_from: Collection[str] = (),
    new: Collection[str] = (),
) -> dict[str, Entry]:
    """Return `current` as the new record: removed and bumped entries recorded, the rest only as the flags name.

    A changed entry at its version is re-recorded when `output_unchanged` names it, or when every source that moved
    in it is named by `unchanged_from`; an unrecorded entry is recorded when `new` names it.

    Raises:
        Refused: a changed or unrecorded entry no flag covers, a lowered version, or a flag value that covers nothing.
    """
    found = {f.name: f for f in findings(record, current)}
    changed = {n for n, f in found.items() if f.problem == "changed"}
    unrecorded = {n for n, f in found.items() if f.problem == "unrecorded"}
    from_modules = {n for n in changed if set(found[n].changed_sources()) <= set(unchanged_from)}
    open_changes = changed - set(output_unchanged) - from_modules
    refusals = [
        f"{n}: {f.problem}"
        for n, f in sorted(found.items())
        if f.problem == "lowered" or n in open_changes or n in unrecorded - set(new)
    ]
    refusals += [f"{n}: not changed at its recorded version" for n in sorted(set(output_unchanged) - changed)]
    refusals += [f"{n}: already recorded" for n in sorted(set(new) - unrecorded)]
    moved = {s for n in from_modules for s in found[n].changed_sources()}
    refusals += [f"{m}: moved no entry on its own" for m in sorted(set(unchanged_from) - moved)]
    if refusals:
        hint = f". If only refactored: --output-unchanged {' '.join(sorted(open_changes))}" if open_changes else ""
        raise Refused("; ".join(refusals) + hint)
    return dict(sorted(current.items()))


def attested(base: Mapping[str, Entry], head: Mapping[str, Entry]) -> list[str]:
    """Return `<name>: <files>` for each entry of `head` whose sources moved from `base` at an unchanged version."""
    return [f"{f.name}: {_changed_files(f)}" for f in findings(base, head) if f.problem == "changed"]


def read_record(path: Path) -> dict[str, Entry]:
    """Return the record at `path`.

    Raises:
        FileNotFoundError: the file does not exist.
        ValueError: if the file is not `code-versions@3`.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path.name}: the code-version record is missing; restore it from version control")
    data = json.loads(path.read_text("utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{path.name} is not {FORMAT}")
    digests, shared = data["modules"], data["shared"]
    return {
        name: Entry(
            e["version"],
            dict(e["sources"]) if isinstance(e["sources"], dict) else {s: digests[s] for s in shared + e["sources"]},
        )
        for name, e in data["declarations"].items()
    }


def write_record(path: Path, record: Mapping[str, Entry]) -> None:
    """Write `record` to `path` as `code-versions@3`, sorted.

    Each source's digest is written once, the commonest of the entries that name it, and so are the names of the
    sources every entry has (`shared`); an entry lists its others. An entry whose digest of a source is another holds
    all its digests itself.
    """
    counted: dict[str, Counter[str]] = {}
    for entry in record.values():
        for source, digest in entry.sources.items():
            counted.setdefault(source, Counter())[digest] += 1
    digests = {source: counts.most_common(1)[0][0] for source, counts in sorted(counted.items())}
    shared = [source for source, counts in sorted(counted.items()) if counts.total() == len(record)]
    declarations: dict[str, dict[str, object]] = {}
    for name, entry in sorted(record.items()):
        agrees = all(digests[s] == d for s, d in entry.sources.items())
        sources = sorted(entry.sources.keys() - set(shared)) if agrees else dict(sorted(entry.sources.items()))
        declarations[name] = {"version": entry.version, "sources": sources}
    document = {"format": FORMAT, "modules": digests, "shared": shared, "declarations": declarations}
    path.write_text(json.dumps(document, indent=4) + "\n", "utf-8")
