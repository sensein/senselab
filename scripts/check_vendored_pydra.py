"""Check that the vendored pydra is an integration commit of nipype/pydra plus the scripted rewrite, and nothing else.

Usage::

    uv run python scripts/check_vendored_pydra.py --tree      # tree ids against SOURCE.json, no network
    uv run python scripts/check_vendored_pydra.py --staged    # a staged change to the copy changes SOURCE.json
    uv run python scripts/check_vendored_pydra.py --upstream  # SOURCE.json against nipype/pydra (network)

The copy is refreshed only by ``scripts/vendor_pydra.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import ast
import tarfile
import tempfile
import tokenize
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pydra_rewrite
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
VENDORED = "packages/senselab-core/src/senselab_core/vendor/pydra"
SOURCE = f"{VENDORED}/SOURCE.json"
LICENSE = f"{VENDORED}/LICENSE"
REWRITE = "scripts/pydra_rewrite.py"
REPOSITORY = "https://github.com/nipype/pydra"
BRANCH = re.compile(r"integration/senselab-r[0-9]+")
FORMAT = "vendored-source@1.0"
FILE_MODE = "100644"
UNTRACKED = frozenset({"SOURCE.json", "LICENSE"})
DESCRIBE = re.compile(r"v?(?P<tag>.+)-(?P<distance>[0-9]+)-g[0-9a-f]+")
TEMPORARY_UNTIL_R6 = (
    "engine/context.py",
    "    versions = {}\n"
    "    for module in sorted(set(modules)):\n"
    "        owners = _owners(module)\n"
    "        if owners is None:\n"
    '            _unknown(f"module {module!r}", "no installed distribution provides it")\n'
    "            versions[module] = None\n"
    "            continue\n"
    "        for name in owners:\n"
    "            for dep in {name} | _requirements(name):\n"
    "                dist = distributions[dep]\n"
    "                if dist.identity is None:\n"
    '                    _unknown(f"distribution {dist.name!r}", dist.reason)\n'
    "                versions[dep] = dist.identity\n"
    "    return dict(sorted(versions.items()))",
    "    versions = {}\n"
    "    vendored = False\n"
    "    for module in sorted(set(modules)):\n"
    '        if module.split(".")[:3] == ["senselab_core", "vendor", "pydra"]:\n'
    "            vendored = True\n"
    "            continue\n"
    "        owners = _owners(module)\n"
    "        if owners is None:\n"
    '            _unknown(f"module {module!r}", "no installed distribution provides it")\n'
    "            versions[module] = None\n"
    "            continue\n"
    "        for name in owners:\n"
    "            for dep in {name} | _requirements(name):\n"
    "                dist = distributions[dep]\n"
    "                if dist.identity is None:\n"
    '                    _unknown(f"distribution {dist.name!r}", dist.reason)\n'
    "                versions[dep] = dist.identity\n"
    "    if vendored:\n"
    "        from senselab_core.vendor.pydra.utils._version import __identity__, __requires__\n\n"
    "        installed = {_normalise(Requirement(r).name) for r in __requires__} & set(distributions)\n"
    "        for dep in installed | {d for i in installed for d in _requirements(i)}:\n"
    "            versions.setdefault(dep, distributions[dep].identity)\n"
    '        if "pydra" in versions:\n'
    '            _unknown("pydra", "another pydra is reached beside the vendored engine")\n'
    '            versions["pydra"] = None\n'
    "        else:\n"
    '            versions["pydra"] = __identity__\n'
    "    return dict(sorted(versions.items()))",
)
"""The pin of `pydra_rewrite.TEMPORARY_UNTIL_R6`, a reviewed pydra behaviour change pending upstream."""
TEMPORARY_CUT = 6
"""The integration cut from which `TEMPORARY_UNTIL_R6` is refused."""
PINNED = (
    (
        "utils/hash.py",
        'parts[0] == "pydra" and (len(parts) == 1 or parts[1] in ENGINE_PACKAGES)',
        'parts[:3] == ["senselab_core", "vendor", "pydra"] and (len(parts) == 3 or parts[3] in ENGINE_PACKAGES)',
    ),
    TEMPORARY_UNTIL_R6,
    (
        "compose/base/task.py",
        'if parts[:2] == ["pydra", "compose"]:\n                return parts[2]',
        'if parts[:4] == ["senselab_core", "vendor", "pydra", "compose"]:\n                return parts[4]',
    ),
)
"""The substitutions the copy may carry beyond self-name edits, `(path, old, new)`: the checker's own pin of
`pydra_rewrite.STRUCTURAL`, changed only with an amendment of ADR-009."""
SKIPPED = frozenset({tokenize.NL, tokenize.COMMENT})
BINDING = tuple((tokenize.NAME, t) for t in ("from", "senselab_core")) + (
    (tokenize.OP, "."),
    (tokenize.NAME, "vendor"),
    (tokenize.NAME, "import"),
    (tokenize.NAME, "pydra"),
    (tokenize.NEWLINE, "\n"),
)
ROOT_NAME = ((tokenize.NAME, "senselab_core"), (tokenize.OP, "."), (tokenize.NAME, "vendor"), (tokenize.OP, "."))
PREFIX = "senselab_core.vendor."
CODE = re.compile(r"(?:(?:(?<![\w.])from|(?<![\w.])import)\s+|(?<![\w-])-m\s*)(pydra(?:\.[A-Za-z_]\w*)*)(?!\w)")
IMPORT_CALLS = frozenset({"files", "import_module", "__import__", "find_spec"})
ROOT_TUPLES = frozenset({"LIBRARY_PACKAGES"})
BINDING_LINE = re.compile(r"\n[ \t]*from senselab_core\.vendor import pydra(?=\n)")
PARTS_LIST = re.compile(r"""(["'])senselab_core\1, \1vendor\1, \1pydra\1""")
STRING_TYPES = frozenset({tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", tokenize.STRING)})


class SourceError(Exception):
    """The source record cannot be derived from the commit."""


def git_bytes(cwd: Path, *args: str) -> bytes:
    """Run git in `cwd` and return its standard output.

    Raises:
        RuntimeError: naming the command and git's message, when git fails.
    """
    done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, check=False)
    if done.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {done.stderr.decode().strip()}")
    return done.stdout


def git(cwd: Path, *args: str) -> str:
    """Run git in `cwd` and return its standard output as text."""
    return git_bytes(cwd, *args).decode()


def blob_id(data: bytes) -> str:
    """Git's blob id of `data`."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def tree_id(files: Mapping[str, tuple[str, bytes]]) -> str:
    """Git's tree id of ``{path: (mode, data)}``, computed without git."""
    entries: dict[str, tuple[str, bytes]] = {}
    children: dict[str, dict[str, tuple[str, bytes]]] = {}
    for path, (mode, data) in files.items():
        head, sep, rest = path.partition("/")
        if sep:
            children.setdefault(head, {})[rest] = (mode, data)
        else:
            entries[head] = (mode, bytes.fromhex(blob_id(data)))
    for name, sub in children.items():
        entries[name] = ("40000", bytes.fromhex(tree_id(sub)))
    body = b"".join(
        f"{mode} {name}\0".encode() + digest
        for name, (mode, digest) in sorted(entries.items(), key=lambda e: e[0] + ("/" if e[1][0] == "40000" else ""))
    )
    return hashlib.sha1(b"tree %d\0" % len(body) + body, usedforsecurity=False).hexdigest()


def files_on_disk(directory: Path) -> dict[str, tuple[str, bytes]]:
    """``{path: (mode, data)}`` of the copy's package files under `directory`; caches and the record left out."""
    out = {}
    for path in sorted(directory.rglob("*")):
        rel = path.relative_to(directory).as_posix()
        if not path.is_file() or "__pycache__" in rel.split("/") or rel in UNTRACKED:
            continue
        out[rel] = ("100755" if path.stat().st_mode & 0o111 else FILE_MODE, path.read_bytes())
    return out


def as_files(tree: Mapping[str, bytes]) -> dict[str, tuple[str, bytes]]:
    """A rewritten tree as ``{path: (mode, data)}``, every file a regular one."""
    return {path: (FILE_MODE, data) for path, data in tree.items()}


def sha256(data: bytes) -> str:
    """The hex sha256 of `data`."""
    return hashlib.sha256(data).hexdigest()


def read_record(root: Path) -> dict[str, object]:
    """The SOURCE.json of the copy under `root`."""
    record: dict[str, object] = json.loads((root / SOURCE).read_text())
    return record


def pinned_problems() -> list[str]:
    """The `pydra_rewrite.STRUCTURAL` entries that are not `PINNED`, and the pins it lacks."""
    table = {(e.path, e.old, e.new) for e in pydra_rewrite.STRUCTURAL}
    extra = sorted(table - set(PINNED))
    missing = sorted(set(PINNED) - table)
    return [
        f"{REWRITE} substitutes {p}: {o!r} -> {n!r}, which is not pinned; pydra changes go through nipype/pydra"
        for p, o, n in extra
    ] + [f"{REWRITE} lacks the pinned substitution in {p}" for p, _, _ in missing]


def expired(record: Mapping[str, object]) -> list[str]:
    """`TEMPORARY_UNTIL_R6` still pinned while the record names an integration branch of r6 or later."""
    cut = int(str(record.get("branch", "r0")).rpartition("r")[2] or 0)
    if cut >= TEMPORARY_CUT and TEMPORARY_UNTIL_R6 in PINNED:
        return [
            f"TEMPORARY_UNTIL_R6 is still pinned at {record.get('branch')}; remove it, pydra records its engine now"
        ]
    return []


def check_tree(root: Path = ROOT) -> list[str]:
    """The ways the copy under `root` differs from its record, and unpinned or expired substitutions; empty when none."""
    record = read_record(root)
    on_disk = files_on_disk(root / VENDORED)
    problems = pinned_problems() + expired(record) + self_check({p: d for p, (_, d) in on_disk.items()}, record)
    problems += [] if record.get("format") == FORMAT else [f"{SOURCE} is not {FORMAT}"]
    if tree_id(on_disk) != record.get("vendored_tree"):
        problems.append(f"{VENDORED} is not the recorded vendored_tree; refresh it with scripts/vendor_pydra.py")
    if blob_id((root / LICENSE).read_bytes()) != record.get("license_blob"):
        problems.append(f"{LICENSE} is not the recorded license_blob")
    if sha256((root / REWRITE).read_bytes()) != record.get("rewrite"):
        problems.append(f"{REWRITE} is not the recorded rewrite; refresh the copy with scripts/vendor_pydra.py")
    return problems


def _record_at(root: Path, spec: str) -> dict[str, object]:
    try:
        record: dict[str, object] = json.loads(git(root, "show", spec))
    except RuntimeError:
        return {}
    return record


def check_staged(root: Path = ROOT) -> list[str]:
    """A staged change to the copy or the rewrite without a new `commit` or `rewrite` in SOURCE.json."""
    staged = git(root, "diff", "--cached", "--name-only").splitlines()
    if not any(p.startswith(f"{VENDORED}/") or p == REWRITE for p in staged):
        return pinned_problems()
    before, after = _record_at(root, f"HEAD:{SOURCE}"), _record_at(root, f":{SOURCE}")
    if after and any(before.get(k) != after.get(k) for k in ("commit", "rewrite")):
        on_disk = {p: data for p, (_, data) in files_on_disk(root / VENDORED).items()}
        return pinned_problems() + self_check(on_disk, after)
    return [f"{VENDORED} is written only by scripts/vendor_pydra.py; a pydra change goes through nipype/pydra"]


def fetch(repository: str, into: Path, refspec: str) -> None:
    """Fetch `refspec` and the tags of `repository` into a new repository at `into`."""
    git(into, "init", "-q")
    git(into, "fetch", "-q", "--tags", repository, refspec)


def archive(clone: Path, commit: str, directory: str) -> dict[str, bytes]:
    """``{path: data}`` of `directory` at `commit`, paths relative to it."""
    data = git_bytes(clone, "archive", "--format=tar", commit, directory)
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for member in tar.getmembers():
            if member.isfile():
                extracted = tar.extractfile(member)
                assert extracted is not None
                out[member.name.removeprefix(f"{directory}/")] = extracted.read()
    return out


def next_dev_version(described: str, commit: str) -> str:
    """The version hatch-vcs's ``guess-next-dev`` scheme gives a commit ``git describe --long`` printed as `described`.

    Raises:
        SourceError: if `described` is not ``<tag>-<distance>-g<sha>``.
    """
    match = DESCRIBE.fullmatch(described)
    if match is None:
        raise SourceError(f"cannot read a version from git describe output {described!r}")
    tag, distance = Version(match["tag"]), int(match["distance"])
    if distance == 0:
        return str(tag)
    if tag.pre is not None:
        bumped = f"{tag.base_version}{tag.pre[0]}{tag.pre[1] + 1}"
    else:
        bumped = ".".join(map(str, (*tag.release[:-1], tag.release[-1] + 1)))
    return f"{bumped}.dev{distance}+g{commit[:9]}"


def tagged_version(clone: Path, commit: str, tag: str | None) -> tuple[str, str]:
    """``(tag, version)`` of `commit`: `tag` when given (it must be an ancestor), else the one ``git describe`` finds.

    Raises:
        SourceError: if `tag` is not a tag of the repository or not an ancestor of `commit`.
    """
    if tag is None:
        described = git(clone, "describe", "--tags", "--long", "--match", "*[0-9]*", commit).strip()
        tag = described.rsplit("-", 2)[0]
    try:
        git(clone, "merge-base", "--is-ancestor", f"refs/tags/{tag}", commit)
    except RuntimeError:
        raise SourceError(f"{tag!r} is not a tag of the repository that is an ancestor of {commit}") from None
    distance = git(clone, "rev-list", "--count", f"refs/tags/{tag}..{commit}").strip()
    return tag, next_dev_version(f"{tag}-{distance}-g{commit[:9]}", commit)


def version_file(record: Mapping[str, object]) -> bytes:
    """The ``utils/_version.py`` a copy of `record` carries: its three assignments, rendered here, nothing else."""
    version, commit = str(record["version"]), str(record["commit"])
    requires = tuple(str(d) for d in record["dependencies"])  # type: ignore[attr-defined]
    return f'__version__ = version = "{version}"\n__identity__ = "{version}@{commit}"\n__requires__ = {requires!r}\n'.encode()


def derive(
    clone: Path, commit: str, repository: str, tag: str | None = None
) -> tuple[dict[str, object], dict[str, bytes], bytes]:
    """The source record of `commit` in `clone` (all but `branch`), its upstream ``pydra/`` tree and its licence.

    The version is counted from `tag`, or from the tag ``git describe`` finds when it is None.
    """
    project = tomllib.loads(git(clone, "show", f"{commit}:pyproject.toml"))["project"]
    dependencies = [str(d) for d in project["dependencies"]]
    tag, version = tagged_version(clone, commit, tag)
    upstream = archive(clone, commit, "pydra")
    license_text = git_bytes(clone, "show", f"{commit}:LICENSE")
    record: dict[str, object] = {
        "format": FORMAT,
        "repository": repository,
        "commit": commit,
        "upstream_tree": git(clone, "rev-parse", f"{commit}:pydra").strip(),
        "vendored_tree": tree_id(as_files(pydra_rewrite.rewrite(upstream, version, commit, dependencies))),
        "rewrite": sha256(Path(pydra_rewrite.__file__).read_bytes()),
        "license_blob": blob_id(license_text),
        "version": version,
        "version_tag": tag,
        "dependencies": dependencies,
        "requires_python": project["requires-python"],
    }
    return record, upstream, license_text


def _tokens(text: str) -> list[tuple[int, str]]:
    return [(t.type, t.string) for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type not in SKIPPED]


@dataclass
class _Shape:
    """What upstream's syntax says each token must become, by token start."""

    names: frozenset[str]
    prefixed: set[tuple[int, int]] = field(default_factory=set)
    bound: set[tuple[int, int]] = field(default_factory=set)
    root: set[tuple[int, int]] = field(default_factory=set)
    parts: set[tuple[int, int]] = field(default_factory=set)
    docs: set[tuple[int, int]] = field(default_factory=set)


def _start(lines: list[str], node: ast.expr | ast.stmt | ast.alias) -> tuple[int, int]:
    return node.lineno, len(lines[node.lineno - 1].encode()[: node.col_offset].decode())


def _shape(text: str, names: frozenset[str]) -> _Shape:
    """Read from upstream's AST which imports, bare roots, module-parts lists and docstrings each token belongs to."""
    shape, lines = _Shape(names), text.splitlines(keepends=True)
    tree = ast.parse(text)
    parents = {id(c): n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "") in names:
            shape.prefixed.add(_after_from(text, node, lines))
        elif isinstance(node, ast.Import):
            aliases = [a for a in node.names if a.name in names]
            shape.prefixed |= {_start(lines, a) for a in aliases}
            shape.bound |= {(node.end_lineno or node.lineno, 0)} if any(a.asname is None for a in aliases) else set()
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            shape.docs.add(_start(lines, node))
        elif isinstance(node, ast.Constant) and node.value == "pydra":
            _bare_root(shape, node, parents, lines)
    return shape


def _after_from(text: str, node: ast.ImportFrom, lines: list[str]) -> tuple[int, int]:
    row, col = _start(lines, node)
    line = lines[row - 1]
    return row, line.index("pydra", col + len("from"))


def _bare_root(shape: _Shape, node: ast.Constant, parents: dict[int, ast.AST], lines: list[str]) -> None:
    parent = parents.get(id(node))
    func = parent.func if isinstance(parent, ast.Call) else None
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
    assign = parents.get(id(parent)) if isinstance(parent, (ast.Tuple, ast.List)) else None
    if name in IMPORT_CALLS or (
        isinstance(assign, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ROOT_TUPLES for t in assign.targets)
    ):
        shape.root.add(_start(lines, node))
    elif isinstance(parent, (ast.List, ast.Tuple)) and parent.elts and parent.elts[0] is node:
        compare = parents.get(id(parent))
        if isinstance(compare, ast.Compare) and _open_slice(compare):
            shape.parts.add(_start(lines, node))


def _open_slice(compare: ast.Compare) -> bool:
    for side in (compare.left, *compare.comparators):
        if isinstance(side, ast.Subscript) and isinstance(side.slice, ast.Slice):
            upper = side.slice.upper
            return not (isinstance(upper, ast.Constant) and isinstance(upper.value, int) and upper.value >= 0)
    return False


def _string(token: str, shape: _Shape) -> str:
    """What an upstream string token must read in the copy: a module path of the tree, or one in code text, prefixed."""
    prefix = re.match(r"[A-Za-z]*", token).group(0)  # type: ignore[union-attr]
    if "b" in prefix.lower():
        return token
    body = token[len(prefix) :].strip("'\"")
    module, _, attr = body.partition(":")
    if module != "pydra" and module in shape.names and (not attr or re.fullmatch(r"[\w.]+", attr)):
        return token.replace("pydra", pydra_rewrite.ROOT, 1)
    return _code(token, shape)


def _code(text: str, shape: _Shape) -> str:
    """`text` with each module path of the tree in code text (``from``/``import``/``-m``) prefixed."""

    def prefixed(m: re.Match[str]) -> str:
        return m.group(0).replace(m.group(1), PREFIX + m.group(1)) if m.group(1) in shape.names else m.group(0)

    return CODE.sub(prefixed, text)


def _expected(text: str, names: frozenset[str]) -> list[tuple[int, str]]:
    """The tokens of the copy of upstream `text`, decided from upstream's shape alone."""
    shape = _shape(text, names)
    out: list[tuple[int, str]] = []
    fstring_head = False
    for t in tokenize.generate_tokens(io.StringIO(text).readline):
        if t.type in SKIPPED:
            continue
        if t.type == tokenize.NAME and t.start in shape.prefixed:
            out += ROOT_NAME
        out += _expected_token(t, shape, fstring_head)
        fstring_head = t.type == getattr(tokenize, "FSTRING_START", -1)
        if t.type == tokenize.NEWLINE and (t.start[0], 0) in shape.bound:
            out += BINDING
    return out


def _expected_token(t: tokenize.TokenInfo, shape: _Shape, fstring_head: bool) -> list[tuple[int, str]]:
    if t.type == tokenize.STRING:
        return _expected_string(t, shape)
    if t.type in STRING_TYPES:
        head = re.fullmatch(r"pydra(\.[A-Za-z_]\w*)*\.", t.string)
        renamed = fstring_head and head is not None and t.string[:-1] in shape.names
        return [(t.type, PREFIX + t.string if renamed else _code(t.string, shape))]
    return [(t.type, t.string)]


def _expected_string(t: tokenize.TokenInfo, shape: _Shape) -> list[tuple[int, str]]:
    if t.start in shape.docs:
        return [(t.type, t.string)]
    if t.start in shape.root:
        return [(t.type, t.string.replace("pydra", pydra_rewrite.ROOT))]
    if t.start in shape.parts:
        quote = t.string[0]
        listed = [(tokenize.STRING, f"{quote}{part}{quote}") for part in pydra_rewrite.ROOT_PARTS]
        return [x for item in listed for x in (item, (tokenize.OP, ","))][:-1]
    return [(t.type, _string(t.string, shape))]


def _upstream_form(path: str, text: str) -> str:
    """The upstream text a copied file came from, if every vendored name in it is a rename: pins undone, the binding
    lines removed, root-parts lists and the root collapsed to ``pydra``."""
    for pinned_path, old, new in PINNED:
        text = text.replace(new, old) if pinned_path == path else text
    text = BINDING_LINE.sub("", text)
    text = PARTS_LIST.sub(r"\1pydra\1", text)
    return text.replace(pydra_rewrite.ROOT, "pydra")


def self_check(vendored: Mapping[str, bytes], record: Mapping[str, object]) -> list[str]:
    """Offline: every file of the copy is what upstream's shape requires of the upstream text it implies, and its
    version file is the one `record` gives.

    A module path left unrenamed, any other string renamed, or any other version file fails.
    """
    names = frozenset().union(*pydra_rewrite._names(vendored))
    problems = []
    if vendored.get(pydra_rewrite.VERSION_FILE) != version_file(record):
        problems.append(f"{pydra_rewrite.VERSION_FILE}: not the version file of {SOURCE}")
    for path in sorted(p for p in vendored if p.endswith(".py") and p != pydra_rewrite.VERSION_FILE):
        text = vendored[path].decode()
        implied = _upstream_form(path, text)
        for pinned_path, old, new in PINNED:
            implied = implied.replace(old, new) if pinned_path == path else implied
        if _expected(implied, names) != _tokens(text):
            problems.append(
                f"{path}: not the rewrite of the upstream text it implies; refresh it with scripts/vendor_pydra.py"
            )
    return problems


def verify(upstream: Mapping[str, bytes], vendored: Mapping[str, bytes], record: Mapping[str, object]) -> list[str]:
    """Every difference of `vendored` from what upstream's shape requires: module paths renamed, all else unchanged.

    `record` gives the version file's `version`, `commit` and `dependencies`.
    """
    kept = {p for p in upstream if not pydra_rewrite._left_out(p) and p != pydra_rewrite.VERSION_FILE}
    problems = [f"{p}: not in the upstream tree" for p in sorted(set(vendored) - kept - {pydra_rewrite.VERSION_FILE})]
    problems += [f"{p}: missing from the copy" for p in sorted(kept - set(vendored))]
    if vendored.get(pydra_rewrite.VERSION_FILE) != version_file(record):
        problems.append(f"{pydra_rewrite.VERSION_FILE}: not the version file of the record")
    names = frozenset().union(*pydra_rewrite._names(upstream))
    for path in sorted(kept & set(vendored)):
        if not path.endswith(".py"):
            problems += [] if upstream[path] == vendored[path] else [f"{path}: changed"]
            continue
        text = upstream[path].decode()
        for pinned_path, old, new in PINNED:
            if pinned_path == path:
                if text.count(old) != 1:
                    problems.append(f"{path}: the pinned text occurs {text.count(old)} times upstream")
                text = text.replace(old, new)
        if _expected(text, names) != _tokens(vendored[path].decode()):
            problems.append(
                f"{path}: differs from upstream by more than its module-path renames and pinned substitutions"
            )
    return problems


def check_upstream(root: Path = ROOT, repository: str = REPOSITORY) -> list[str]:
    """The ways the copy under `root` and its record differ from the recorded commit of `repository`; empty if none."""
    record = read_record(root)
    commit, branch = str(record.get("commit")), str(record.get("branch"))
    if not BRANCH.fullmatch(branch):
        return [f"{SOURCE} branch {branch!r} is not an integration/senselab-r* branch"]
    with tempfile.TemporaryDirectory() as scratch:
        clone = Path(scratch)
        fetch(repository, clone, f"refs/heads/{branch}:refs/remotes/origin/{branch}")
        try:
            git(clone, "merge-base", "--is-ancestor", commit, f"origin/{branch}")
        except RuntimeError:
            return [f"{commit} is not reachable from {branch} of {repository}"]
        try:
            derived, upstream, _ = derive(clone, commit, repository, str(record.get("version_tag")))
        except SourceError as error:
            return [f"{SOURCE} version_tag: {error}"]
    problems = [
        f"{SOURCE} {k} is {record.get(k)!r}; the commit gives {v!r}" for k, v in derived.items() if record.get(k) != v
    ]
    on_disk = {path: data for path, (_, data) in files_on_disk(root / VENDORED).items()}
    return problems + verify(upstream, on_disk, derived)


def main(argv: list[str]) -> int:
    """Run the chosen check; print each problem; return 1 if any."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--tree", action="store_true")
    group.add_argument("--staged", action="store_true")
    group.add_argument("--upstream", action="store_true")
    args = parser.parse_args(argv)
    problems = check_tree() if args.tree else check_staged() if args.staged else check_upstream()
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
