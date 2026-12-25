"""Whether 2.x CI runs the core tests beyond the lint shard, for the push or pull request in the environment.

Standard library only, so a workflow runs it before any environment exists. Prints ``core=true`` or ``core=false``
from ``GITHUB_EVENT_NAME``, ``GITHUB_REF_NAME``, ``BASE_REF`` (a pull request's base branch), ``BEFORE`` (a push's
previous head) and ``CALLED_REF`` (the ``ref`` a calling workflow passed).

Core runs unless every changed path is under ``packages/senselab/`` and no core or worker test outside the lint shard
names it in a string literal; core and worker never import senselab (``.importlinter``). A pull request is compared with its merge base on
its base branch; a push with its previous head, or, when the clone lacks that, with its merge base on the phase
branch. A call, a dispatch and a push to the integration or the phase branch always run core.

Usage::

    python3 scripts/ci_scope.py [--root DIR]
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from limits_scope import changed_since, phase_branch

ROOT = Path(__file__).resolve().parents[1]
SENSELAB = "packages/senselab/"
INTEGRATION = "2.x"
CORE_TESTS = ("packages/senselab-core/tests", "packages/senselab-worker/tests")
LINT = "packages/senselab-core/tests/lint"
"""The core shard that runs on every change; its tests are not scanned."""
GIT_TIMEOUT_S = 60
"""A bound on one local git query, which reads only the clone."""


def named_paths(root: Path = ROOT) -> frozenset[str]:
    """The paths under ``packages/senselab/`` that a string literal in a core or worker test outside `LINT` names."""
    found = set()
    for tests in CORE_TESTS:
        for path in (root / tests).rglob("*.py"):
            if (root / LINT) in path.parents:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and SENSELAB in node.value:
                    named = node.value[node.value.index(SENSELAB) :].rstrip("/")
                    if len(named) >= len(SENSELAB) and not any(c.isspace() for c in named):
                        found.add(named)
    return frozenset(found)


def needs_core(changed: list[str], named: frozenset[str]) -> bool:
    """Whether a changed path lies outside the senselab package or is, or is under, a path a core test names."""
    return any(
        not path.startswith(SENSELAB) or any(path == n or path.startswith(f"{n}/") for n in named) for path in changed
    )


def _merge_base(rev: str, root: Path) -> str:
    done = subprocess.run(
        ["git", "merge-base", "HEAD", rev], cwd=root, capture_output=True, text=True, timeout=GIT_TIMEOUT_S, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else ""


@dataclass(frozen=True)
class Event:
    """The workflow event: its name, ref name, base branch, previous head and the ref a caller passed."""

    name: str
    ref_name: str
    base_ref: str = ""
    before: str = ""
    called_ref: str = ""

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Event:
        """The event in the environment a workflow step sets."""
        return cls(env["GITHUB_EVENT_NAME"], env["GITHUB_REF_NAME"], env["BASE_REF"], env["BEFORE"], env["CALLED_REF"])


def core_runs(event: Event, root: Path = ROOT, phase: str | None = None) -> bool:
    """Whether core runs; `phase` is the phase branch, read from ``origin`` when None."""
    if event.called_ref or event.name not in ("push", "pull_request"):
        return True
    base_ref = event.base_ref
    if event.name == "push":
        base_ref = phase or phase_branch(root)
        if event.ref_name in (INTEGRATION, base_ref):
            return True
    changed = changed_since(event.before, root) if event.name == "push" and event.before else None
    if changed is None:
        base = _merge_base(f"origin/{base_ref}", root)
        changed = changed_since(base, root) if base else None
    return changed is None or needs_core(changed, named_paths(root))


def main(argv: list[str] | None = None) -> int:
    """Print the ``core=`` output line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    print(f"core={str(core_runs(Event.from_env(os.environ), args.root)).lower()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
