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
import tarfile
import tempfile
import tokenize
import tomllib
from collections.abc import Mapping, Sequence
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
PINNED = (
    (
        "utils/hash.py",
        'parts[0] == "pydra" and (len(parts) == 1 or parts[1] in ENGINE_PACKAGES)',
        'parts[:3] == ["senselab_core", "vendor", "pydra"] and (len(parts) == 3 or parts[3] in ENGINE_PACKAGES)',
    ),
    (
        "engine/context.py",
        "    for module in sorted(set(modules)):\n        owners = _owners(module)",
        "    for module in sorted(set(modules)):\n"
        '        if module.split(".")[:3] == ["senselab_core", "vendor", "pydra"]:\n'
        "            from senselab_core.vendor.pydra.utils._version import __identity__\n\n"
        '            versions["pydra"] = __identity__\n'
        "            continue\n"
        "        owners = _owners(module)",
    ),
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
    return [f"{REWRITE} substitutes {p}: {o!r} -> {n!r}, which is not pinned; pydra changes go through nipype/pydra"
            for p, o, n in extra] + [f"{REWRITE} lacks the pinned substitution in {p}" for p, _, _ in missing]


def check_tree(root: Path = ROOT) -> list[str]:
    """The ways the copy under `root` differs from its record, and unpinned substitutions; empty when none."""
    record = read_record(root)
    problems = pinned_problems() + ([] if record.get("format") == FORMAT else [f"{SOURCE} is not {FORMAT}"])
    if tree_id(files_on_disk(root / VENDORED)) != record.get("vendored_tree"):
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
        return pinned_problems()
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


def derive(clone: Path, commit: str, repository: str) -> tuple[dict[str, object], dict[str, bytes], bytes]:
    """The source record of `commit` in `clone` (all but `branch`), its upstream ``pydra/`` tree and its licence."""
    project = tomllib.loads(git(clone, "show", f"{commit}:pyproject.toml"))["project"]
    version = next_dev_version(git(clone, "describe", "--tags", "--long", "--match", "*[0-9]*", commit).strip(), commit)
    upstream = archive(clone, commit, "pydra")
    license_text = git_bytes(clone, "show", f"{commit}:LICENSE")
    record: dict[str, object] = {
        "format": FORMAT,
        "repository": repository,
        "commit": commit,
        "upstream_tree": git(clone, "rev-parse", f"{commit}:pydra").strip(),
        "vendored_tree": tree_id(as_files(pydra_rewrite.rewrite(upstream, version, commit))),
        "rewrite": sha256(Path(pydra_rewrite.__file__).read_bytes()),
        "license_blob": blob_id(license_text),
        "version": version,
        "dependencies": list(project["dependencies"]),
        "requires_python": project["requires-python"],
    }
    return record, upstream, license_text


def _tokens(text: str) -> list[tuple[int, str]]:
    return [(t.type, t.string) for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type not in SKIPPED]


def _unrenamed(tokens: Sequence[tuple[int, str]]) -> list[tuple[int, str]]:
    """`tokens` with every self-name edit of the rewrite undone; anything else is left as it is."""
    out: list[tuple[int, str]] = []
    i = 0
    while i < len(tokens):
        if tuple(tokens[i : i + len(BINDING)]) == BINDING:
            i += len(BINDING)
            continue
        if tuple(tokens[i : i + len(ROOT_NAME) + 1]) == (*ROOT_NAME, (tokenize.NAME, "pydra")):
            i += len(ROOT_NAME)
            continue
        kind, text = tokens[i]
        parts = tokens[i : i + 5]
        quote = text[:1]
        listed = [(tokenize.STRING, f"{quote}{p}{quote}") for p in pydra_rewrite.ROOT_PARTS]
        if kind == tokenize.STRING and parts[::2] == listed and parts[1::2] == [(tokenize.OP, ",")] * 2:
            out.append(listed[-1])
            i += 5
            continue
        out.append((kind, text.replace(pydra_rewrite.ROOT, "pydra") if kind in STRING_TYPES else text))
        i += 1
    return out


def verify(upstream: Mapping[str, bytes], vendored: Mapping[str, bytes], version: str, commit: str) -> list[str]:
    """Every difference of `vendored` from pydra's `upstream` tree that is not a self-name edit or a `PINNED` one."""
    kept = {p for p in upstream if not pydra_rewrite._left_out(p) and p != pydra_rewrite.VERSION_FILE}
    problems = [f"{p}: not in the upstream tree" for p in sorted(set(vendored) - kept - {pydra_rewrite.VERSION_FILE})]
    problems += [f"{p}: missing from the copy" for p in sorted(kept - set(vendored))]
    if vendored.get(pydra_rewrite.VERSION_FILE) != pydra_rewrite.version_file(version, commit):
        problems.append(f"{pydra_rewrite.VERSION_FILE}: not the version file of {version} at {commit}")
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
        if _unrenamed(_tokens(text)) != _unrenamed(_tokens(vendored[path].decode())):
            problems.append(f"{path}: differs from upstream by more than self-name edits and pinned substitutions")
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
        derived, upstream, _ = derive(clone, commit, repository)
    problems = [f"{SOURCE} {k} is {record.get(k)!r}; the commit gives {v!r}" for k, v in derived.items() if record.get(k) != v]
    on_disk = {path: data for path, (_, data) in files_on_disk(root / VENDORED).items()}
    return problems + verify(upstream, on_disk, str(derived["version"]), commit)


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
