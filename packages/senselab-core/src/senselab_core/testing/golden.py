"""The 1.x goldens a parity test meets: the interpreter of a synced 1.x checkout and a generator run in it."""

import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def check_reference(python: str, commit: str, module: str) -> str:
    """Return `python` once it imports the 1.x module `module`, which a 2.x checkout lacks.

    Raises:
        AssertionError: the interpreter cannot import `module`, so it is not a synced checkout of alpha `commit`.
    """
    probe = subprocess.run(  # noqa: S603 - the interpreter the run names
        [python, "-c", f"import {module}"], capture_output=True, text=True, check=False
    )
    assert probe.returncode == 0, f"{python} is not a 1.x interpreter (alpha {commit}): {probe.stderr[-200:]}"
    return python


def reference_python(variable: str, commit: str, module: str) -> str:
    """Return the interpreter the environment variable `variable` names, checked by `check_reference`.

    Raises:
        AssertionError: the variable is unset, or as `check_reference`.
    """
    python = os.environ.get(variable)
    assert python, f"set {variable} to the interpreter of a synced checkout of alpha {commit}"
    return check_reference(python, commit, module)


def check_resolved(golden: Mapping[str, Any], pins: Mapping[str, str]) -> None:
    """Check that 1.x, loading by `main`, resolved each repository of `pins` to its pinned commit.

    Raises:
        AssertionError: a repository resolved to another commit, or not at all.
    """
    for repo, sha in pins.items():
        found = golden.get("resolved", {}).get(repo)
        assert found == sha, f"1.x resolved {repo} to {found}, not {sha}"


def run_golden(  # noqa: PLR0913 - the interpreter, the generator, its inputs and output, its arguments and the device
    python: str, generator: Path, archive: Path, count: int, out: Path, *args: str, device: str | None = None
) -> dict[str, Any]:
    """Run `generator` under `python` on the first `count` utterances of `archive` and return its record at `out`.

    The generator takes `OUT ARCHIVE COUNT` then `args`; its record holds an `items` list. For `device` `cpu` it runs
    with no CUDA device visible, so 1.x cannot fall back to cuda behind a recorded `cpu`; any other `device` inherits
    this process's environment.

    Raises:
        subprocess.CalledProcessError: the generator failed.
        AssertionError: the record holds another number of items than `count`.
    """
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""} if device == "cpu" else None
    subprocess.run(  # noqa: S603 - the 1.x interpreter and our generator, both named by the run
        [python, str(generator), str(out), str(archive), str(count), *args], check=True, env=environment
    )
    record: dict[str, Any] = json.loads(out.read_text())
    assert len(record["items"]) == count, f"the generator returned {len(record['items'])} items, not {count}"
    return record
