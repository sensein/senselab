"""The workflow that uploads test builds: when it runs, what it uploads, and in which order."""

import re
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
    assert set(jobs) == {"tests", "plan", "build", "tag", *UPLOADS}
    assert jobs["build"]["needs"] == "plan" and jobs["tag"]["needs"] == ["tests", "plan", "build"]
    for name in ("tag", *UPLOADS):
        assert jobs[name]["if"].split(" && ") == [
            "github.repository == 'sensein/senselab'",
            "vars.PUBLISH_TEST_BUILDS == 'true'",
            "needs.plan.outputs.version != ''",
        ]
    assert jobs["tests"]["uses"] == "./.github/workflows/2x-tests.yaml" and "with" not in jobs["tests"]
    assert jobs["build"]["uses"] == "./.github/workflows/2x-build.yaml"
    assert jobs["build"]["with"] == {"version": "${{ needs.plan.outputs.version }}"}
    assert not any("if" in jobs[name] or "continue-on-error" in jobs[name] for name in ("tests", "plan", "build"))


@pytest.mark.logic
def test_uploading_runs_wait_in_one_queue_and_none_is_canceled(workflow: dict[str, Any]) -> None:
    """A number is free until its tag is set, so runs take turns; switched off, no run waits for another."""
    assert workflow["concurrency"] == {
        "group": "test-builds-${{ vars.PUBLISH_TEST_BUILDS == 'true' && 'queue' || github.sha }}",
        "queue": "max",
    }


@pytest.mark.logic
def test_the_parts_go_up_before_senselab(workflow: dict[str, Any]) -> None:
    """The tag, worker, core, senselab: each job needs the one before, so no senselab is up without its exact parts."""
    jobs, before = workflow["jobs"], "tag"
    for name in UPLOADS:
        assert jobs[name]["needs"] == ["plan", "build", before]
        before = name
    assert {name: jobs[name]["env"]["DISTRIBUTION"] for name in UPLOADS} == UPLOADS


@pytest.mark.logic
def test_an_upload_job_sends_the_checked_files_and_can_do_nothing_else(workflow: dict[str, Any]) -> None:
    """Each runs none of the repository's code, holds the OIDC permission alone, and has an environment of its own."""
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"].items()
    others = {n: job["permissions"] for n, job in jobs if n not in UPLOADS and "permissions" in job}
    assert others == {"plan": {"contents": "read", "pull-requests": "read"}, "tag": {"contents": "write"}}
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
def test_the_jobs_that_make_tag_or_send_the_uploaded_files_use_actions_by_commit_and_no_shared_cache() -> None:
    """A tag can be moved to other code, and any job of a branch can write its cache."""
    sending = [
        job
        for path in WORKFLOWS.glob("2x-*.yaml")
        for workflow in [_load(path.name)]
        for job in workflow["jobs"].values()
        if job.get("permissions", workflow.get("permissions", {})).get("id-token") == "write"
    ]
    assert len(sending) == len(UPLOADS)
    publish = _load("2x-publish.yaml")["jobs"]
    making = _load("2x-build.yaml")["jobs"]["build"], publish["plan"], publish["tag"]
    steps = [s for job in (*sending, *making) for s in job["steps"] if "uses" in s]
    assert all(re.fullmatch(r"[\w-]+/[\w-]+@[0-9a-f]{40}", step["uses"]) for step in steps)
    assert all(step["with"]["enable-cache"] is False for step in steps if "setup-uv" in step["uses"])


@pytest.mark.logic
def test_the_files_are_kept_before_any_dependency_runs_and_the_kept_copy_is_checked() -> None:
    """The job that builds installs nothing; the next one gates, installs and runs the artifact, by its id."""
    workflow = _load("2x-build.yaml")
    call, jobs = _triggers(workflow)["workflow_call"], workflow["jobs"]
    assert call["inputs"] == {"version": {"type": "string", "default": ""}}
    assert call["outputs"] == {"artifact-id": {"value": "${{ jobs.build.outputs.artifact-id }}"}}
    build, installed = jobs["build"], jobs["installed"]
    for job in (build, installed):
        (gate,) = [step for step in job["steps"] if "release_gate.py" in step.get("run", "")]
        assert gate["env"]["VERSION"] == "${{ inputs.version }}" and '${VERSION:+--version "$VERSION"}' in gate["run"]
        assert ("--build --skip-installs" in gate["run"]) == (job is build) == ("--build" in gate["run"])
    assert not any("pip install" in step.get("run", "") for step in build["steps"])
    kept = build["steps"][-1]
    assert build["outputs"] == {"artifact-id": f"${{{{ steps.{kept['id']}.outputs.artifact-id }}}}"}
    (download,) = [step for step in installed["steps"] if "download-artifact" in step.get("uses", "")]
    assert installed["needs"] == "build"
    assert download["with"] == {"artifact-ids": "${{ needs.build.outputs.artifact-id }}", "path": "dist"}
    assert "check_installed.py" in installed["steps"][-1]["run"]
    assert "github.sha" in workflow["concurrency"]["group"]  # a second merge does not cancel the first one's build
