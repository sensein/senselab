"""The workflow that uploads test builds: when it runs, what it uploads, and in which order."""

import os
import re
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
def test_every_upload_waits_for_the_tests_the_build_and_the_switch(workflow: dict[str, Any]) -> None:
    """The first upload needs every check of the commit; each reads the switch, as a rerun may start at any of them."""
    jobs = workflow["jobs"]
    assert set(jobs["upload-worker"]["needs"]) == {"tests", "build", "code"} == set(jobs) - set(UPLOADS)
    for name in UPLOADS:
        assert jobs[name]["if"].split(" && ") == [
            "github.repository == 'sensein/senselab'",
            "vars.PUBLISH_TEST_BUILDS == 'true'",
            "needs.code.outputs.changed == 'true'",
        ]
    assert jobs["tests"]["uses"] == "./.github/workflows/2x-tests.yaml" and "with" not in jobs["tests"]
    assert jobs["build"]["uses"] == "./.github/workflows/2x-build.yaml"
    assert jobs["build"]["with"] == {"pypi": True}
    assert not any("if" in jobs[name] or "continue-on-error" in jobs[name] for name in set(jobs) - set(UPLOADS))


@pytest.mark.logic
def test_the_parts_go_up_before_senselab(workflow: dict[str, Any]) -> None:
    """Worker, core, senselab: each job needs the one before, so no senselab is up without its exact parts."""
    jobs, before = workflow["jobs"], "upload-worker"
    for name in list(UPLOADS)[1:]:
        assert jobs[name]["needs"] == ["build", "code", before]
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
        assert download["with"] == {"artifact-ids": "${{ needs.build.outputs.artifact-id }}", "path": "dist"}
        assert upload["run"].endswith('dist/"$DISTRIBUTION"-*') and "--trusted-publishing always" in upload["run"]
        assert "--check-url https://pypi.org/simple/" in upload["run"]


@pytest.mark.logic
def test_the_jobs_that_make_or_send_the_uploaded_files_use_actions_by_commit_and_no_shared_cache() -> None:
    """A tag can be moved to other code, and any job of a branch can write its cache."""
    sending = [
        job
        for path in WORKFLOWS.glob("2x-*.yaml")
        for workflow in [_load(path.name)]
        for job in workflow["jobs"].values()
        if job.get("permissions", workflow.get("permissions", {})).get("id-token") == "write"
    ]
    assert len(sending) == len(UPLOADS)
    steps = [s for job in [*sending, _load("2x-build.yaml")["jobs"]["build"]] for s in job["steps"] if "uses" in s]
    assert all(re.fullmatch(r"[\w-]+/[\w-]+@[0-9a-f]{40}", step["uses"]) for step in steps)
    assert all(step["with"]["enable-cache"] is False for step in steps if "setup-uv" in step["uses"])


@pytest.mark.logic
def test_the_files_are_kept_before_any_dependency_runs_and_the_kept_copy_is_checked() -> None:
    """The job that builds installs nothing; the next one gates, installs and runs the artifact, by its id."""
    workflow = _load("2x-build.yaml")
    call, jobs = _triggers(workflow)["workflow_call"], workflow["jobs"]
    assert call["inputs"] == {"pypi": {"type": "boolean", "default": False}}
    assert call["outputs"] == {"artifact-id": {"value": "${{ jobs.build.outputs.artifact-id }}"}}
    build, installed = jobs["build"], jobs["installed"]
    for job in (build, installed):
        (gate,) = [step for step in job["steps"] if "release_gate.py" in step.get("run", "")]
        assert gate["env"]["PYPI"] == "${{ inputs.pypi && '--pypi' || '' }}" and "$PYPI" in gate["run"]
        assert ("--build --skip-installs" in gate["run"]) == (job is build) == ("--build" in gate["run"])
    assert not any("pip install" in step.get("run", "") for step in build["steps"])
    kept = build["steps"][-1]
    assert build["outputs"] == {"artifact-id": f"${{{{ steps.{kept['id']}.outputs.artifact-id }}}}"}
    (download,) = [step for step in installed["steps"] if "download-artifact" in step.get("uses", "")]
    assert installed["needs"] == "build"
    assert download["with"] == {"artifact-ids": "${{ needs.build.outputs.artifact-id }}", "path": "dist"}
    assert "check_installed.py" in installed["steps"][-1]["run"]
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
