#!/usr/bin/env python3
"""Compile or check the env locks under packages/senselab/src/senselab/data/env_locks/.

    uv run python scripts/lock_envs.py [NAME ...] [--check]

A NAME is a group of `env_grouping.yaml`, or an env of `inputs.yaml` in no group; with no NAME, every one is used.
A group is locked from the union of its members' requirements. The default compiles each lock at the pinned
`exclude_newer` (needs network: submit it to ORCD). `--check` compiles nothing and exits non-zero when a lock's
`# identity-digest:` is missing or does not match its inputs, or, with no NAME, a lock file belongs to no group.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from senselab_core.runtime.envs import (
    LOCK_DIGEST_TAG,
    EnvGrouping,
    EnvLockError,
    compile_lock,
    grouped_inputs,
    lock_digest,
    lock_identity_digest,
    read_lock_inputs,
)

DATA = Path(__file__).resolve().parents[1] / "packages/senselab/src/senselab/data"
LOCK_DIR = DATA / "env_locks"
GROUPING = DATA / "env_grouping.yaml"


_COMPILE_PATH = re.compile(r"(?<=-[rc] )\S*/(?=(?:requirements\.in|constraints\.txt)\b)")


def without_compile_paths(body: str) -> str:
    """Return `body` with the directory the lock was compiled in taken out of its `-r` and `-c` annotations."""
    return _COMPILE_PATH.sub("", body)


def main(argv: list[str] | None = None) -> int:
    """Lock or check the requested envs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        grouping = EnvGrouping.parse(GROUPING.read_text("utf-8"))
        inputs = grouped_inputs(read_lock_inputs(LOCK_DIR / "inputs.yaml"), grouping)
    except EnvLockError as error:
        print(f"FAILED  {error}", file=sys.stderr)
        return 2
    names = args.names or sorted(inputs)
    unknown = [n for n in names if n not in inputs]
    if unknown:
        print(f"unknown env names: {unknown}; known: {sorted(inputs)}", file=sys.stderr)
        return 2
    failed = 0
    if args.check and not args.names:
        orphans = sorted(p.stem for p in LOCK_DIR.glob("*.txt") if p.stem not in inputs)
        failed += len(orphans)
        for orphan in orphans:
            print(f"ORPHAN  {orphan}: no group or env of that name")
    for name in names:
        path = LOCK_DIR / f"{name}.txt"
        try:
            if args.check:
                stale = lock_identity_digest(path) != (LOCK_DIGEST_TAG, lock_digest(inputs[name]))
                failed += stale
                print(f"{'STALE' if stale else 'ok':8}{name}")
            else:
                path.write_text(without_compile_paths(compile_lock(inputs[name])), "utf-8")
                print(f"locked  {name}")
        except (EnvLockError, RuntimeError, OSError) as error:
            failed += 1
            print(f"FAILED  {name}: {error}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
