"""The workflow that uploads test builds: when it runs, what it uploads, and in which order."""

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[4] / ".github" / "workflows"
UPLOADS = {"upload-worker": "senselab_worker", "upload-core": "senselab_core", "upload-senselab": "senselab"}
"""The jobs that upload, each with the distribution it uploads, in the order they must run."""


def _load(name: str) -> dict[str, Any]:
    return dict(yaml.safe_load((WORKFLOWS / name).read_text()))


def _triggers(workflow: dict[Any, Any]) -> dict[str, Any]:
    return dict(workflow.get("on") or workflow[True])  # PyYAML reads the key `on` as true


@pytest.fixture(name="workflow")
def _workflow() -> dict[str, Any]:
    return _load("2x-publish.yaml")


@pytest.mark.logic
def test_only_a_push_to_the_phase_branch_starts_it_and_that_push_is_tested_once(workflow: dict[str, Any]) -> None:
    """No pull request, tag, dispatch or other branch starts it, and 2x-tests.yaml leaves that branch to it."""
    branches = ["2x/phase-4"]
    assert _triggers(workflow) == {"push": {"branches": branches}}
    tested = _triggers(_load("2x-tests.yaml"))["push"]["branches"]
    assert [b for b in tested if b.startswith("!2x/phase-")] == [f"!{b}" for b in branches]


@pytest.mark.logic
def test_an_upload_waits_for_the_tests_the_build_and_the_switch(workflow: dict[str, Any]) -> None:
    """The first upload needs every check of the commit and the variable; no condition overrides a failed need."""
    jobs = workflow["jobs"]
    first = jobs["upload-worker"]
    assert set(first["needs"]) == {"tests", "build", "code"} == set(jobs) - set(UPLOADS)
    assert first["if"].split(" && ") == [
        "github.repository == 'sensein/senselab'",
        "vars.PUBLISH_TEST_BUILDS == 'true'",
        "needs.code.outputs.changed == 'true'",
    ]
    assert jobs["tests"]["uses"] == "./.github/workflows/2x-tests.yaml" and "with" not in jobs["tests"]
    assert jobs["build"]["uses"] == "./.github/workflows/2x-build.yaml"
    assert jobs["build"]["with"] == {"pypi": True}
    assert not any("if" in jobs[name] or "continue-on-error" in jobs[name] for name in set(jobs) - {"upload-worker"})


@pytest.mark.logic
def test_the_parts_go_up_before_senselab(workflow: dict[str, Any]) -> None:
    """Worker, core, senselab: each job needs the one before, so no senselab is up without its exact parts."""
    jobs, before = workflow["jobs"], "upload-worker"
    for name in list(UPLOADS)[1:]:
        assert jobs[name]["needs"] == ["build", before]
        before = name
    assert {name: jobs[name]["env"]["DISTRIBUTION"] for name in UPLOADS} == UPLOADS


@pytest.mark.logic
def test_an_upload_job_sends_the_checked_files_and_can_do_nothing_else(workflow: dict[str, Any]) -> None:
    """Each runs none of the repository's code, holds the OIDC permission alone, and has an environment of its own."""
    assert workflow["permissions"] == {"contents": "read"}
    assert not any("permissions" in job for name, job in workflow["jobs"].items() if name not in UPLOADS)
    for name, distribution in UPLOADS.items():
        job = workflow["jobs"][name]
        assert job["permissions"] == {"id-token": "write"}
        assert job["environment"] == f"pypi-{distribution.replace('_', '-')}"
        download, _uv, upload = job["steps"]
        assert download["uses"].startswith("actions/download-artifact@")
        assert download["with"] == {"name": "${{ needs.build.outputs.artifact }}", "path": "dist"}
        assert upload["run"].endswith('dist/"$DISTRIBUTION"-*') and "--trusted-publishing always" in upload["run"]
        assert "--check-url https://pypi.org/simple/" in upload["run"]


@pytest.mark.logic
def test_the_build_job_hands_over_the_files_it_checked() -> None:
    """`2x-build.yaml` numbers the build for PyPI only when called to, and names the artifact it keeps last."""
    workflow = _load("2x-build.yaml")
    call, job = _triggers(workflow)["workflow_call"], workflow["jobs"]["build"]
    assert call["inputs"] == {"pypi": {"type": "boolean", "default": False}}
    assert call["outputs"]["artifact"]["value"] == "${{ jobs.build.outputs.artifact }}"
    runs = [step.get("run", "") for step in job["steps"]]
    gate = next(i for i, run in enumerate(runs) if "release_gate.py" in run)
    installed = next(i for i, run in enumerate(runs) if "check_installed.py" in run)
    assert job["steps"][gate]["env"]["PYPI"] == "${{ inputs.pypi && '--pypi' || '' }}" and "$PYPI" in runs[gate]
    assert gate < installed < len(runs) - 1
    assert job["steps"][-1]["with"]["name"] == job["outputs"]["artifact"]
    assert "github.sha" in workflow["concurrency"]["group"]  # a second merge does not cancel the first one's build


@pytest.mark.logic
@pytest.mark.parametrize(
    ("path", "changed"),
    [
        ("packages/senselab/src/senselab/new.py", "true"),
        ("pyproject.toml", "true"),
        ("hatch_version.py", "true"),
        ("docs_site/install.md", "false"),
        ("README.md", "false"),
        ("specs/a/hatch_note.py", "false"),
    ],
)
def test_a_push_of_documents_alone_changes_no_code(
    path: str, changed: str, workflow: dict[str, Any], tmp_path: Path
) -> None:
    """The step's own script, run on a repository, tells a change of the packages; an unknown base counts as one."""
    (script,) = [step for step in workflow["jobs"]["code"]["steps"] if "run" in step]
    repo, output = tmp_path / "repo", tmp_path / "output"
    repo.mkdir()
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GITHUB_OUTPUT": str(output)}

    def git(*args: str) -> str:
        identity = ("-c", "user.name=t", "-c", "user.email=t@t")
        done = subprocess.run(["git", *identity, *args], cwd=repo, env=env, check=True, capture_output=True, text=True)
        return done.stdout.strip()

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "before")
    before = git("rev-parse", "HEAD")
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text("x\n")
    git("add", "-A")
    git("commit", "-q", "-m", "after")
    for base, expected in ((before, changed), ("0" * 40, "true")):
        output.write_text("")
        subprocess.run(["bash", "-e", "-c", script["run"]], cwd=repo, env={**env, "BEFORE": base}, check=True)
        assert output.read_text() == f"changed={expected}\n"
