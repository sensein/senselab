"""Fail when a file tracked under ``packages/`` breaks the fixture budget.

The budget is read from the git index: no tracked file under ``packages/`` exceeds the per-file limit, the data
files (every file that is not ``.py``, ``.pyi`` or ``.ipynb``) stay within the total, and no tracked entry is a
symlink or submodule. The two limits and the exempt paths are in ``scripts/data/fixture_budget.yaml``.

Usage::

    uv run python scripts/check_fixture_budget.py
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
BUDGET = Path(__file__).resolve().parent / "data" / "fixture_budget.yaml"
BUDGET_FORMAT = "fixture-budget@3.0"
BUDGETED = "packages/"
CODE_SUFFIXES = (".py", ".pyi", ".ipynb")
REGULAR_MODES = frozenset({"100644", "100755"})
SYMLINK_MODE = "120000"
GITLINK_MODE = "160000"
_FIX = "generate it with senselab_core.testing.synth, or pull it through a data manifest"


def load_budget(path: Path = BUDGET) -> dict[str, int]:
    """Return each limit in the budget file at ``path``; a limit that is not a positive integer is refused."""
    raw = yaml.safe_load(path.read_text())
    if raw.get("format") != BUDGET_FORMAT:
        raise ValueError(f"{path}: format is {raw.get('format')!r}, not {BUDGET_FORMAT!r}")
    limits = {}
    for name in ("file_max_bytes", "data_total_max_bytes"):
        value = raw.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{path}: {name} is not a positive integer")
        limits[name] = value
    return limits


def load_exempt(path: Path = BUDGET) -> tuple[str, ...]:
    """Return the paths the budget does not count, a folder ending in ``/``; an empty list or entry is refused."""
    value = yaml.safe_load(path.read_text()).get("exempt")
    if not isinstance(value, list) or not value or not all(isinstance(entry, str) and entry for entry in value):
        raise ValueError(f"{path}: exempt needs a list of paths, none of them empty")
    return tuple(value)


_LIMITS = load_budget()
EXEMPT = load_exempt()
FILE_MAX_BYTES = _LIMITS["file_max_bytes"]
DATA_TOTAL_MAX_BYTES = _LIMITS["data_total_max_bytes"]


class TrackedObject(NamedTuple):
    """One entry of the git index: its path, mode and size in bytes (0 for a submodule)."""

    path: str
    mode: str
    size: int


def indexed_objects(root: Path) -> list[TrackedObject]:
    """Every entry of the git index of ``root``, with the size of its blob."""
    listing = subprocess.run(["git", "ls-files", "-s", "-z"], cwd=root, capture_output=True, check=True)
    rows = []
    for line in listing.stdout.decode().split("\0"):
        if line:
            meta, _, path = line.partition("\t")
            mode, oid, _stage = meta.split()
            rows.append((path, mode, oid))
    blobs = [oid for _, mode, oid in rows if mode != GITLINK_MODE]
    stdin = "".join(f"{oid}\n" for oid in blobs).encode()
    sizes = subprocess.run(
        ["git", "cat-file", "--batch-check=%(objectsize)"], cwd=root, capture_output=True, check=True, input=stdin
    ).stdout.split()
    by_oid = dict(zip(blobs, (int(s) for s in sizes), strict=True))
    return [TrackedObject(path, mode, by_oid.get(oid, 0)) for path, mode, oid in rows]


def is_exempt(path: str) -> bool:
    """Whether ``path`` is an exempt file, or lies in an exempt folder."""
    return any(path.startswith(entry) if entry.endswith("/") else path == entry for entry in EXEMPT)


def check(objects: Sequence[TrackedObject]) -> list[str]:
    """Return one message per violation among ``objects``."""
    out: list[str] = []
    total = 0
    for o in objects:
        if o.mode == SYMLINK_MODE:
            out.append(f"{o.path}: tracked symlink; commit the file itself")
        elif o.mode == GITLINK_MODE:
            out.append(f"{o.path}: tracked submodule; pull its data through a manifest")
        elif o.mode not in REGULAR_MODES:
            out.append(f"{o.path}: tracked object of mode {o.mode}; only regular files may be committed")
        elif o.path.startswith(BUDGETED) and not is_exempt(o.path):
            if o.size > FILE_MAX_BYTES:
                out.append(f"{o.path}: {o.size} bytes exceeds the {FILE_MAX_BYTES} byte per-file limit; {_FIX}")
            if not o.path.endswith(CODE_SUFFIXES):
                total += o.size
    if total > DATA_TOTAL_MAX_BYTES:
        out.append(f"total of data files under {BUDGETED}: {total} bytes exceeds the {DATA_TOTAL_MAX_BYTES} byte limit; {_FIX}")
    return out


def main(root: Path = ROOT) -> int:
    """Run the check over the index of ``root``; return the exit status."""
    violations = check(indexed_objects(root))
    for v in violations:
        print(v)
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
