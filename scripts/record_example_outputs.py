"""Run the docs' question examples and record each one's output with what ran, so the pages can show it.

Each ``docs_site/examples/<question>.py`` whose ``# runs-on:`` line matches ``--runs-on`` runs in its own process,
which records every task call it makes from the call's own result: the task and its version, the backend and its
version, the device and the model. Of a pipeline's run, it also records which step read what. ``<out>/<question>.json`` holds its stdout, exit status and stderr tail, those
calls, the sha256 of the example's source, the dataset and its revision, the commit that ran (a pull request's merge
commit) and the one it was built from (``SOURCE_COMMIT``, else the same), whether the checkout had local
modifications, the platform and the CI run. An example whose ``# runs-on:`` line says ``needs HF_TOKEN`` is skipped,
recording nothing, when ``HF_TOKEN`` is unset (a fork's pull request). A GPU record is refused from a modified
checkout. The docs build shows a record only beside the example source and dataset revision it was made from.

Usage::

    uv run python scripts/record_example_outputs.py --runs-on cpu|gpu --timeout-s S [--out DIR]

A record goes to ``docs_site/example_outputs/`` for a CPU example (a CI artifact, never committed) and to
``docs_site/example_records/`` for a GPU example (made on a cluster and committed), unless ``--out`` is given.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

from senselab_core.runtime.execution.ancestry import EntryNode
from senselab_core.runtime.execution.results import Output, ResultSet

from senselab._api.information import EXAMPLE_DATASET
from senselab.reference._diagram import provenance
from senselab.reference._site import EXAMPLES, OUTPUTS, RUNS_ON, SOURCES, git, record_path, source_commit

import senselab

ROOT = Path(__file__).resolve().parents[1]


def _steps(results: ResultSet) -> list[dict[str, Any]]:
    """Return each step behind the outputs of a pipeline's run, once each, as `_child` records a call."""
    found: list[dict[str, Any]] = []
    made = [(name, record.id) for record, given in results if isinstance(given, Output) for name in given.outputs]
    for output, record_id in [*made, *((name, None) for name in results.shared)]:
        for node in results.lineage(output, record_id).nodes:
            if not isinstance(node, EntryNode):
                continue
            call, model = node.call, node.call.model
            step = {
                "task": call.task,
                "version": call.task_version,
                "backend": call.backend,
                "backend_version": call.backend_version,
                "device": str(node.context.numerics.get("device_kind", "cpu")),
                "env_lock": node.context.env_lock,
                "model": None if model is None else f"{model.id}@{model.identity}",
                "model_given": True,
                "reused": None,
            }
            if step not in found:
                found.append(step)
    return found


def _child(example: Path, calls_file: Path) -> None:
    """Run `example` as `__main__`, recording the task, backend, device, and model of each call and pipeline step."""
    from senselab._api import call  # noqa: PLC0415 - imported in the child process only

    calls: list[dict[str, Any]] = []
    made: dict[str, Any] | None = None
    run = call.ConfiguredTask._run  # noqa: SLF001 - the one method every single task call returns through

    def recorded(self: call.ConfiguredTask, inputs: Any) -> Any:  # noqa: ANN401 - the method's own types
        result = run(self, inputs)
        backend = result.placement.backend
        given = self._model  # noqa: SLF001 - the model the call was configured with; None takes the default
        model = senselab.describe(self.spec.name)["default_model"] if given is None else str(given)
        calls.append(
            {
                "task": self.spec.name,
                "version": self.spec.version,
                "backend": backend.name,
                "backend_version": backend.version,
                "device": result.placement.device,
                "env_lock": result.context.env_lock,
                "model": model,
                "model_given": given is not None,
                "reused": None if result.reused is None else str(result.reused),
            }
        )
        return result

    call.ConfiguredTask._run = recorded  # type: ignore[method-assign]  # noqa: SLF001
    try:
        names = runpy.run_path(str(example), run_name="__main__")
        runs = [value for value in names.values() if isinstance(value, ResultSet)]
        for results in runs:
            calls += [step for step in _steps(results) if step not in calls]
        made = provenance(runs[0]) if len(runs) == 1 else None
    finally:
        calls_file.write_text(json.dumps({"calls": calls, "provenance": made}), encoding="utf-8")


def _dirty() -> bool:
    return bool(git(ROOT, "status", "--porcelain", "--", ".", f":!{SOURCES}/{OUTPUTS}"))


def _ci_run() -> str | None:
    keys = ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")
    if not all(os.environ.get(k) for k in keys):
        return None
    return "{}/{}/actions/runs/{}".format(*(os.environ[k] for k in keys))


def record(example: Path, out: Path, timeout_s: float, stderr_lines: int) -> dict[str, Any]:
    """Run `example` in a child process and return its record."""
    source = example.read_text("utf-8")
    runs_on = RUNS_ON.search(source)
    calls_file = out / f"{example.stem}.calls.json"
    calls_file.unlink(missing_ok=True)
    started = datetime.datetime.now(datetime.UTC)
    command = [sys.executable, __file__, "--child", str(example), str(calls_file)]
    try:
        done = subprocess.run(command, cwd=example.parent, capture_output=True, text=True, timeout=timeout_s, check=False)
        returncode, stdout, stderr = done.returncode, done.stdout, done.stderr
    except subprocess.TimeoutExpired as err:
        returncode, stdout, stderr = None, str(err.stdout or ""), f"timed out after {timeout_s} s"
    ran = json.loads(calls_file.read_text("utf-8")) if calls_file.is_file() else {"calls": [], "provenance": None}
    calls_file.unlink(missing_ok=True)
    repo, revision = EXAMPLE_DATASET
    return {
        "question": example.stem,
        "example": str(example.relative_to(ROOT)),
        "example_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "runs_on": runs_on[1] if runs_on else None,
        "returncode": returncode,
        "stdout": stdout,
        "stderr_tail": "\n".join(stderr.splitlines()[-stderr_lines:]),
        **ran,
        "started": started.isoformat(timespec="seconds"),
        "seconds": round((datetime.datetime.now(datetime.UTC) - started).total_seconds(), 1),
        "senselab_commit": git(ROOT, "rev-parse", "HEAD"),
        "source_commit": source_commit(ROOT),
        "dirty": _dirty(),
        "dataset": {"repo": repo, "revision": revision},
        "platform": {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version()},
        "ci_run": _ci_run(),
    }


def main(argv: list[str] | None = None) -> int:
    """Record every selected example; return 1 when one failed or a GPU record would come from a modified tree."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs-on", choices=("cpu", "gpu", "all"))
    parser.add_argument("--out", type=Path, help="one directory for every record; by default each example's own")
    parser.add_argument("--timeout-s", type=float, required=False, help="per example; its step's timeout bounds the sum")
    parser.add_argument("--stderr-lines", type=int, default=40, help="the stderr lines kept in a record")
    parser.add_argument("--child", nargs=2, type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        _child(*args.child)
        return 0
    if args.runs_on is None or args.timeout_s is None:
        parser.error("--runs-on and --timeout-s are required")
    if args.runs_on != "cpu" and _dirty():
        print("refused: a GPU record must come from a checkout without local modifications", file=sys.stderr)
        return 1
    failed = []
    for example in sorted((ROOT / SOURCES / EXAMPLES).glob("*.py")):
        found = RUNS_ON.search(example.read_text("utf-8"))
        if found is None or args.runs_on not in ("all", found[1]):
            continue
        if "needs HF_TOKEN" in found[2] and not os.environ.get("HF_TOKEN"):
            print(f"{example.stem}: skipped, HF_TOKEN is not set")
            continue
        target = (
            args.out / f"{example.stem}.json"
            if args.out
            else record_path(ROOT, example.stem, example.read_text("utf-8"))
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        result = record(example, target.parent, args.timeout_s, args.stderr_lines)
        target.write_text(json.dumps(result, indent=4) + "\n", encoding="utf-8")
        print(f"{example.stem}: exit {result['returncode']} in {result['seconds']} s, {len(result['calls'])} calls")
        if result["returncode"] != 0 or not result["calls"]:
            failed.append(example.stem)
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
