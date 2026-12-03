"""Refresh the vendored pydra from a commit of an ``integration/senselab-r*`` branch of the pydra fork.

Usage::

    uv run python scripts/vendor_pydra.py <40-hex commit>

Writes ``senselab_core/vendor/pydra/`` (the rewritten ``pydra/``, its ``LICENSE`` and ``SOURCE.json``), sets
senselab-core's ``vendored`` dependencies to pydra's and runs ``uv lock``. The only writer of that directory.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import check_vendored_pydra as check
import pydra_rewrite

CORE_PYPROJECT = "packages/senselab-core/pyproject.toml"
VENDORED_DEPENDENCIES = re.compile(r"^vendored = \[[^\]]*\]$", re.MULTILINE)
RECORD_ORDER = (
    "format",
    "repository",
    "commit",
    "branch",
    "upstream_tree",
    "vendored_tree",
    "rewrite",
    "license_blob",
    "version",
    "version_tag",
    "dependencies",
    "requires_python",
)


class VendorError(Exception):
    """The copy cannot be refreshed from this commit; nothing was written."""


class ShortSha(VendorError):
    """The commit is not a full 40-hex SHA."""


class NotOnIntegration(VendorError):
    """The commit is reachable from no ``integration/senselab-r*`` branch."""


class DirtyVendoredTree(VendorError):
    """The vendored tree has uncommitted changes."""


class UnpinnedEdit(VendorError):
    """The rewrite makes an edit that is neither a self-name edit nor pinned."""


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


def set_dependencies(root: Path, dependencies: list[str]) -> None:
    """Set senselab-core's ``vendored`` dependencies, which its metadata hook adds to its own, to `dependencies`."""
    path = root / CORE_PYPROJECT
    listed = ",\n".join(f'  "{d}"' for d in dependencies)
    text, count = VENDORED_DEPENDENCIES.subn(f"vendored = [\n{listed}\n]", path.read_text())
    if count != 1:
        raise VendorError(f"{CORE_PYPROJECT} has no single vendored dependency list to set")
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
        UnpinnedEdit: if the rewrite changes anything but self-names and the pinned substitutions.
    """
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ShortSha(f"{commit!r} is not a full 40-hex commit SHA")
    if check.git(root, "status", "--porcelain", "--", check.VENDORED).strip():
        raise DirtyVendoredTree(f"{check.VENDORED} has uncommitted changes; commit or discard them first")
    with tempfile.TemporaryDirectory() as scratch:
        clone = Path(scratch)
        check.fetch(repository, clone, "refs/heads/integration/senselab-r*:refs/remotes/origin/integration/senselab-r*")
        branch = integration_branch(clone, commit)
        derived, upstream, license_text = check.derive(clone, commit, repository)
    dependencies = [str(d) for d in derived["dependencies"]]  # type: ignore[attr-defined]
    tree = pydra_rewrite.rewrite(upstream, str(derived["version"]), commit, dependencies)
    problems = check.pinned_problems() + check.verify(upstream, tree, derived)
    if problems:
        raise UnpinnedEdit("; ".join(problems))
    record = {**derived, "branch": branch}
    write_copy(root, tree, license_text, {k: record[k] for k in RECORD_ORDER})
    set_dependencies(root, dependencies)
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
