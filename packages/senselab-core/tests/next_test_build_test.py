"""Which merge is uploaded as a test build, and the number it gets, on temporary repositories."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
BRANCH = "2x/phase-4"


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gate = _script("release_gate")
build = _script("next_test_build")


def git(root: Path, *args: str) -> str:
    """Run git in the temporary repository `root` with no user configuration."""
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args]
    return subprocess.run(command, cwd=root, env=env, check=True, capture_output=True, text=True).stdout.strip()


def commit(root: Path, path: str = "packages/a.py") -> str:
    """Commit a change of `path` and return the commit."""
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    with (root / path).open("a") as handle:
        handle.write("x\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", path)
    return git(root, "rev-parse", "HEAD")


def merged(sha: str, *labels: str, **changes: Any) -> dict[str, Any]:  # noqa: ANN401
    """The pull request GitHub lists for the merge commit `sha`, as far as the script reads it."""
    pull = {"merge_commit_sha": sha, "merged_at": "2026-01-01T00:00:00Z", "base": {"ref": BRANCH}}
    return {**pull, "labels": [{"name": label} for label in labels], **changes}


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with one commit of the packages and an alpha tag of 1.x."""
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", BRANCH)
    commit(root)
    git(root, "tag", "1.4.0-alpha.14")
    return root


def decide(root: Path, *labels: str) -> str:
    """The version the merge at HEAD is uploaded as; empty when it is not uploaded."""
    sha = git(root, "rev-parse", "HEAD")
    return str(build.decide(root, [merged(sha, *labels)], sha, BRANCH)[0])


@pytest.mark.logic
def test_each_uploaded_merge_gets_the_next_number_and_a_rerun_the_same(repo: Path) -> None:
    """1, 2, ..., 10, 11, also past a commit that got none; a commit that has its tag keeps the number."""
    assert decide(repo) == decide(repo) == "2.0.0.dev1"
    for number in range(1, 12):
        assert decide(repo) == f"2.0.0.dev{number}"
        git(repo, "tag", f"v2.0.0.dev{number}")
        assert decide(repo) == f"2.0.0.dev{number}"
        commit(repo)
        commit(repo)


@pytest.mark.logic
def test_only_a_merge_that_changed_the_packages_since_the_last_upload_is_uploaded(repo: Path) -> None:
    """Documents alone are not, unless a change of the packages before them is still to go up."""
    git(repo, "tag", "v2.0.0.dev1")
    commit(repo, "README.md")
    commit(repo, "specs/hatch_note.py")
    assert decide(repo) == ""
    for number, path in enumerate(("hatch_version.py", "LICENSE.md"), start=2):
        commit(repo, path)
        commit(repo, "docs_site/install.md")
        assert decide(repo) == f"2.0.0.dev{number}"
        git(repo, "tag", f"v2.0.0.dev{number}")


@pytest.mark.logic
def test_the_label_and_a_push_without_a_merged_pull_request_publish_nothing(repo: Path) -> None:
    """Only the pull request that this very commit merged into this branch counts."""
    assert decide(repo, "patch") == "2.0.0.dev1" and decide(repo, "patch", "skip-release") == ""
    sha = git(repo, "rev-parse", "HEAD")
    other = merged("0" * 40), merged(sha, merged_at=None), merged(sha, base={"ref": "2x/phase-5"})
    for pulls in ([], [other[0]], [other[1]], [other[2]]):
        assert build.decide(repo, pulls, sha, BRANCH)[0] == ""
    assert build.decide(repo, [merged("0" * 40, "skip-release"), merged(sha)], sha, BRANCH)[0] == "2.0.0.dev1"


@pytest.mark.logic
def test_an_upload_that_began_is_finished_whatever_the_label_says(repo: Path) -> None:
    """A commit with its tag keeps its number in a rerun, also when the label came later or a release was tagged."""
    git(repo, "tag", "v2.0.0.dev4")
    git(repo, "tag", "v2.0.0a1")
    assert decide(repo, "skip-release") == decide(repo) == "2.0.0.dev4"


@pytest.mark.logic
def test_no_number_is_guessed(repo: Path, tmp_path: Path) -> None:
    """A later upload, a tag that sorts after every dev version and a shallow clone each stop with the reason."""
    old = git(repo, "rev-parse", "HEAD")
    commit(repo)
    git(repo, "tag", "v2.0.0.dev7")
    git(repo, "checkout", "-q", old)
    with pytest.raises(gate.GateError, match=r"v2\.0\.0\.dev7 .* not in the history"):
        decide(repo)
    git(repo, "checkout", "-q", BRANCH)
    commit(repo)
    git(tmp_path, "clone", "-q", "--depth", "1", repo.as_uri(), "shallow")
    with pytest.raises(gate.GateError, match="shallow"):
        decide(tmp_path / "shallow")
    git(repo, "tag", "v2.0.0a1", old)
    with pytest.raises(gate.GateError, match=r"sorts? before v2\.0\.0a1"):
        decide(repo)


def _run(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gh: str, switch: str) -> tuple[int, str]:
    """Run ``main`` with a stand-in for the gh command, whose shell body is `gh`; return its status and output."""
    tools, output = tmp_path / "tools", tmp_path / "output"
    tools.mkdir(exist_ok=True)
    (tools / "gh").write_text(f"#!/bin/sh\n{gh}\n")
    (tools / "gh").chmod(0o755)
    output.write_text("")
    sha = git(repo, "rev-parse", "HEAD")
    env = {"GITHUB_REPOSITORY": "o/r", "GITHUB_REF_NAME": BRANCH, "GITHUB_SHA": sha, "PUBLISH_TEST_BUILDS": switch}
    for name, value in {**env, "GITHUB_OUTPUT": str(output), "PATH": f"{tools}:{os.environ['PATH']}"}.items():
        monkeypatch.setenv(name, value)
    return build.main(repo), output.read_text()


@pytest.mark.logic
@pytest.mark.parametrize("gh", ['echo \'{"message": "Not Found"}\'; exit 1', "echo '{}'", "echo '[{}]'", "echo oops"])
def test_a_label_that_cannot_be_read_stops_the_upload(
    gh: str, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed call or an answer of another shape fails the job; with the switch off it is only reported."""
    assert _run(repo, tmp_path, monkeypatch, gh, "true") == (1, "")
    assert _run(repo, tmp_path, monkeypatch, gh, "") == (0, "version=\n")


@pytest.mark.logic
def test_the_switch_decides_whether_the_number_is_handed_on(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Off, the number is only said, so no build carries one that it does not use up."""
    pulls = json.dumps([merged(git(repo, "rev-parse", "HEAD"))])
    gh = f"""test "$*" = "api repos/o/r/commits/$GITHUB_SHA/pulls" && echo '{pulls}'"""
    assert _run(repo, tmp_path, monkeypatch, gh, "true") == (0, "version=2.0.0.dev1\n")
    capsys.readouterr()
    assert _run(repo, tmp_path, monkeypatch, gh, "false") == (0, "version=\n")
    assert "2.0.0.dev1" in capsys.readouterr().out


@pytest.mark.logic
def test_the_tag_job_takes_a_number_once(repo: Path, tmp_path: Path) -> None:
    """The step's own script sets the tag on the commit, again without a change, and never moves it."""
    workflow = yaml.safe_load((REPO / ".github/workflows/2x-publish.yaml").read_text())
    (script,) = [step["run"] for step in workflow["jobs"]["tag"]["steps"] if "run" in step]
    git(tmp_path, "init", "-q", "--bare", "origin")
    git(repo, "remote", "add", "origin", str(tmp_path / "origin"))
    first, second = git(repo, "rev-parse", "HEAD"), commit(repo)

    def push(sha: str) -> int:
        env = {**os.environ, "GITHUB_SHA": sha, "VERSION": "2.0.0.dev1"}
        return subprocess.run(
            ["bash", "-e", "-c", script], cwd=repo, env=env, capture_output=True, check=False
        ).returncode

    assert push(first) == push(first) == 0 != push(second)
    assert git(tmp_path / "origin", "rev-parse", "refs/tags/v2.0.0.dev1") == first
