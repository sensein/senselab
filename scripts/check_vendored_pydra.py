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
from collections.abc import Mapping
from pathlib import Path

import pydra_rewrite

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


def git(cwd: Path, *args: str) -> str:
    """Run git in `cwd` and return its standard output.

    Raises:
        RuntimeError: naming the command and git's message, when git fails.
    """
    done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, check=False)
    if done.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {done.stderr.decode().strip()}")
    return done.stdout.decode()


def git_bytes(cwd: Path, *args: str) -> bytes:
    """Run git in `cwd` and return its standard output as bytes."""
    done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, check=False)
    if done.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {done.stderr.decode().strip()}")
    return done.stdout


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


def check_tree(root: Path = ROOT) -> list[str]:
    """The ways the copy under `root` differs from its record; empty when it matches."""
    record = read_record(root)
    problems = [] if record.get("format") == FORMAT else [f"{SOURCE} is not {FORMAT}"]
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
        return []
    before, after = _record_at(root, f"HEAD:{SOURCE}"), _record_at(root, f":{SOURCE}")
    if after and any(before.get(k) != after.get(k) for k in ("commit", "rewrite")):
        return []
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


def check_upstream(root: Path = ROOT, repository: str = REPOSITORY) -> list[str]:
    """The ways the record of the copy under `root` differs from `repository`; empty when it matches."""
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
        problems = []
        if git(clone, "rev-parse", f"{commit}:pydra").strip() != record.get("upstream_tree"):
            problems.append(f"upstream_tree is not the tree of pydra/ at {commit}")
        if git(clone, "rev-parse", f"{commit}:LICENSE").strip() != record.get("license_blob"):
            problems.append(f"license_blob is not LICENSE at {commit}")
        rewritten = pydra_rewrite.rewrite(archive(clone, commit, "pydra"), str(record.get("version")))
    if tree_id(as_files(rewritten)) != record.get("vendored_tree"):
        problems.append(f"the rewrite of {commit} is not the recorded vendored_tree")
    return problems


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
