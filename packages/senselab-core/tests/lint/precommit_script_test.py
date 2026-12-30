"""Tests for `.github/scripts/run-pre-commit.sh`, run with a stand-in ``uv``."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / ".github" / "scripts" / "run-pre-commit.sh"
APART = ["duplicate-code-src", "duplicate-code-tests"]
# Logs one line for each call, and fails the call whose line holds $FAIL.
STAND_IN = """#!/usr/bin/env bash
line="SKIP=${SKIP:-} $*"
echo "$line" >> "$CALLS"
echo "output of $line"
[[ -z "${FAIL:-}" || "$line" != *"$FAIL"* ]]
"""
ALL_RUNS = [f"SKIP= run --no-sync pre-commit run {alias} --all-files" for alias in APART] + [
    f"SKIP={','.join(APART)} run --no-sync pre-commit run --all-files"
]


def _run(tmp_path: Path, fail: str = "") -> tuple[subprocess.CompletedProcess[str], list[str]]:
    uv = tmp_path / "uv"
    uv.write_text(STAND_IN)
    uv.chmod(0o755)
    calls = tmp_path / "calls"
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "CALLS": str(calls), "FAIL": fail}
    env.pop("SKIP", None)
    done = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60, check=False)
    return done, calls.read_text().splitlines() if calls.exists() else []


@pytest.mark.logic
def test_every_hook_runs_once_and_the_output_of_each_run_is_shown(tmp_path: Path) -> None:
    """The hooks are installed, then the two duplicate-code hooks run beside the run of all the others."""
    done, calls = _run(tmp_path)
    assert done.returncode == 0
    assert calls[0] == "SKIP= run --no-sync pre-commit install-hooks"
    assert sorted(calls[1:]) == sorted(ALL_RUNS)
    assert all(f"output of {line}" in done.stdout for line in ALL_RUNS)


@pytest.mark.logic
@pytest.mark.parametrize("fail", ["install-hooks", *[line.split(" run --no-sync ")[1] for line in ALL_RUNS]])
def test_a_failure_of_any_run_fails_the_script(tmp_path: Path, fail: str) -> None:
    """A failed install or a failed run is the script's failure."""
    assert _run(tmp_path, fail)[0].returncode != 0


@pytest.mark.logic
def test_the_hooks_run_apart_are_hooks_of_the_config_and_the_job_runs_the_script() -> None:
    """An alias the config lacks would skip nothing and run nothing."""
    config = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text())
    assert set(APART) <= {hook.get("alias") for repo in config["repos"] for hook in repo["hooks"]}
    workflow = yaml.safe_load((REPO / ".github" / "workflows" / "2x-tests.yaml").read_text())
    runs = [step.get("run", "") for step in workflow["jobs"]["pre-commit"]["steps"]]
    assert "bash .github/scripts/run-pre-commit.sh" in runs
