"""Refresh the vendored pydra from a commit of an ``integration/senselab-r*`` branch of nipype/pydra.

Usage::

    uv run python scripts/vendor_pydra.py <40-hex commit>

Writes ``senselab_core/vendor/pydra/`` (the rewritten ``pydra/``, its ``LICENSE`` and ``SOURCE.json``), sets
senselab-core's ``pydra`` extra to pydra's dependencies and runs ``uv lock``. The only writer of that directory.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import check_vendored_pydra as check
import pydra_rewrite
from packaging.version import Version

CORE_PYPROJECT = "packages/senselab-core/pyproject.toml"
EXTRA = re.compile(r"^pydra = \[[^\]]*\]$", re.MULTILINE)
DESCRIBE = re.compile(r"v?(?P<tag>.+)-(?P<distance>[0-9]+)-g[0-9a-f]+")


class VendorError(Exception):
    """The copy cannot be refreshed from this commit; nothing was written."""


class ShortSha(VendorError):
    """The commit is not a full 40-hex SHA."""


class NotOnIntegration(VendorError):
    """The commit is reachable from no ``integration/senselab-r*`` branch."""


class DirtyVendoredTree(VendorError):
    """The vendored tree has uncommitted changes."""


def next_dev_version(described: str, commit: str) -> str:
    """The version hatch-vcs's ``guess-next-dev`` scheme gives a commit that ``git describe --long`` printed as `described`."""
    match = DESCRIBE.fullmatch(described)
    if match is None:
        raise VendorError(f"cannot read a version from git describe output {described!r}")
    tag, distance = Version(match["tag"]), int(match["distance"])
    if distance == 0:
        return str(tag)
    if tag.pre is not None:
        bumped = f"{tag.base_version}{tag.pre[0]}{tag.pre[1] + 1}"
    else:
        bumped = ".".join(map(str, (*tag.release[:-1], tag.release[-1] + 1)))
    return f"{bumped}.dev{distance}+g{commit[:9]}"


def integration_branch(clone: Path, commit: str) -> str:
    """The lowest-numbered fetched integration branch holding `commit`.

    Raises:
        NotOnIntegration: if none holds it.
    """
    try:
        names = check.git(
            clone, "for-each-ref", "--contains", commit, "--format=%(refname:lstrip=3)", "refs/remotes/origin/"
        ).split()
    except RuntimeError:
        names = []
    held = sorted((n for n in names if check.BRANCH.fullmatch(n)), key=lambda n: int(n.rpartition("r")[2]))
    if not held:
        raise NotOnIntegration(f"{commit} is on no integration/senselab-r* branch; cut it into one first")
    return held[0]


def set_extra(root: Path, dependencies: list[str]) -> None:
    """Set senselab-core's ``pydra`` extra to `dependencies`."""
    path = root / CORE_PYPROJECT
    listed = ",\n".join(f'  "{d}"' for d in dependencies)
    text, count = EXTRA.subn(f"pydra = [\n{listed}\n]", path.read_text())
    if count != 1:
        raise VendorError(f"{CORE_PYPROJECT} has no single pydra extra to set")
    path.write_text(text)


def write_copy(root: Path, tree: dict[str, bytes], license_text: bytes, record: dict[str, object]) -> None:
    """Replace the vendored directory with `tree`, `license_text` and `record`."""
    target = root / check.VENDORED
    if target.exists():
        shutil.rmtree(target)
    for path, data in tree.items():
        (target / path).parent.mkdir(parents=True, exist_ok=True)
        (target / path).write_bytes(data)
        (target / path).chmod(0o644)
    (root / check.LICENSE).write_bytes(license_text)
    (root / check.SOURCE).write_text(json.dumps(record, indent=4) + "\n")


def vendor(commit: str, root: Path = check.ROOT, repository: str = check.REPOSITORY, lock: bool = True) -> None:
    """Refresh the copy under `root` from `commit` of `repository`.

    Raises:
        ShortSha: if `commit` is not 40 hex digits.
        DirtyVendoredTree: if the copy has uncommitted changes.
        NotOnIntegration: if no integration branch holds `commit`.
    """
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ShortSha(f"{commit!r} is not a full 40-hex commit SHA")
    if check.git(root, "status", "--porcelain", "--", check.VENDORED).strip():
        raise DirtyVendoredTree(f"{check.VENDORED} has uncommitted changes; commit or discard them first")
    with tempfile.TemporaryDirectory() as scratch:
        clone = Path(scratch)
        check.fetch(repository, clone, "refs/heads/integration/senselab-r*:refs/remotes/origin/integration/senselab-r*")
        branch = integration_branch(clone, commit)
        project = tomllib.loads(check.git(clone, "show", f"{commit}:pyproject.toml"))["project"]
        described = check.git(clone, "describe", "--tags", "--long", "--match", "*[0-9]*", commit).strip()
        version = next_dev_version(described, commit)
        tree = pydra_rewrite.rewrite(check.archive(clone, commit, "pydra"), version)
        license_text = check.git_bytes(clone, "show", f"{commit}:LICENSE")
        record: dict[str, object] = {
            "format": check.FORMAT,
            "repository": repository,
            "commit": commit,
            "branch": branch,
            "upstream_tree": check.git(clone, "rev-parse", f"{commit}:pydra").strip(),
            "vendored_tree": check.tree_id(check.as_files(tree)),
            "rewrite": check.sha256(Path(pydra_rewrite.__file__).read_bytes()),
            "license_blob": check.blob_id(license_text),
            "version": version,
            "dependencies": list(project["dependencies"]),
            "requires_python": project["requires-python"],
        }
    write_copy(root, tree, license_text, record)
    set_extra(root, list(project["dependencies"]))
    if lock:
        subprocess.run(["uv", "lock"], cwd=root, check=True)


def main(argv: list[str]) -> int:
    """Refresh the copy from the commit in `argv`; return 1 with the reason when it is refused."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("commit")
    args = parser.parse_args(argv)
    try:
        vendor(args.commit)
    except VendorError as error:
        print(error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
