"""Run the docs' question examples and record each one's output with the provenance needed to reproduce it.

Each ``docs_site/examples/<question>.py`` whose ``# runs-on:`` line matches ``--runs-on`` is run in its own process,
and ``<out>/<question>.json`` records its stdout, exit status and stderr tail, the senselab commit that ran and the
one it was built from (``SOURCE_COMMIT``, a pull request's head; else the same), the example
dataset and the commit it was read at, each task the example calls with its version and default model, the
platform, and the CI run when there is one. The docs build shows a recorded output beside its example.

Usage::

    uv run python scripts/record_example_outputs.py --runs-on cpu [--out docs_site/example_outputs]
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

from senselab._api.information import EXAMPLE_DATASET

import senselab

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "docs_site" / "examples"
RUNS_ON = re.compile(r"^# runs-on: (cpu|gpu)\b", re.MULTILINE)
CALLS = re.compile(r"\bsl\.([a-z]+)\.([a-z_]+)\(")


def _commit() -> str:
    """The commit checked out, which ran: for a pull request, its merge with the base."""
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def _ci_run() -> str | None:
    keys = ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")
    if not all(os.environ.get(k) for k in keys):
        return None
    return "{}/{}/actions/runs/{}".format(*(os.environ[k] for k in keys))


def _tasks(source: str) -> dict[str, dict[str, str | None]]:
    found = {}
    for namespace, function in CALLS.findall(source):
        described = senselab.describe(f"{namespace}.{function}")
        found[described["task"]] = {"version": described["version"], "default_model": described["default_model"]}
    return found


def record(example: Path, timeout_s: float, stderr_lines: int) -> dict[str, object]:
    """Run `example` and return its record."""
    source = example.read_text("utf-8")
    runs_on = RUNS_ON.search(source)
    started = datetime.datetime.now(datetime.UTC)
    try:
        done = subprocess.run(
            [sys.executable, example.name], cwd=example.parent, capture_output=True, text=True, timeout=timeout_s, check=False
        )
        returncode, stdout, stderr = done.returncode, done.stdout, done.stderr
    except subprocess.TimeoutExpired as err:
        returncode, stdout, stderr = None, str(err.stdout or ""), f"timed out after {timeout_s} s"
    repo, revision = EXAMPLE_DATASET
    return {
        "question": example.stem,
        "example": str(example.relative_to(ROOT)),
        "runs_on": runs_on[1] if runs_on else None,
        "returncode": returncode,
        "stdout": stdout,
        "stderr_tail": "\n".join(stderr.splitlines()[-stderr_lines:]),
        "started": started.isoformat(timespec="seconds"),
        "seconds": round((datetime.datetime.now(datetime.UTC) - started).total_seconds(), 1),
        "senselab_commit": _commit(),
        "source_commit": os.environ.get("SOURCE_COMMIT") or _commit(),
        "dataset": {"repo": repo, "revision": revision},
        "tasks": _tasks(source),
        "platform": {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version()},
        "ci_run": _ci_run(),
    }


def main(argv: list[str] | None = None) -> int:
    """Record every selected example; return 1 when one failed."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs-on", choices=("cpu", "gpu", "all"), required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "docs_site" / "example_outputs")
    parser.add_argument("--timeout-s", type=float, default=1800.0, help="per example; a model's first download counts")
    parser.add_argument("--stderr-lines", type=int, default=40, help="stderr lines kept for a failed example")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    failed = []
    for example in sorted(EXAMPLES.glob("[!_]*.py")):
        found = RUNS_ON.search(example.read_text("utf-8"))
        if found is None or args.runs_on not in ("all", found[1]):
            continue
        result = record(example, args.timeout_s, args.stderr_lines)
        (args.out / f"{example.stem}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"{example.stem}: exit {result['returncode']} in {result['seconds']} s")
        if result["returncode"] != 0:
            failed.append(example.stem)
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
