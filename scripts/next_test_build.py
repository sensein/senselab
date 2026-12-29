"""Say whether the merge at HEAD is uploaded to PyPI as a test build, and under which version.

Usage, in a job of 2x-publish.yaml whose checkout has the whole history and all tags::

    uv run --no-project --with packaging python scripts/next_test_build.py

It reads the merged pull request with ``gh api`` and writes ``version=`` to ``GITHUB_OUTPUT``: ``X.Y.Z.devN``, or
nothing when the merge is not uploaded. While ``PUBLISH_TEST_BUILDS`` is not ``true`` it only says what it would do.
Exit status 1 means that no safe answer exists, for example because the pull request cannot be read.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from packaging.version import Version
from release_gate import ROOT, GateError, _run, release_floor

SKIP_LABEL = "skip-release"
"""The label that 1.x also uses for a merge without a release."""
CODE = ("packages", "pyproject.toml", ":(glob)hatch_*.py", "LICENSE.md")
"""The paths of what the packages do and allow. ``README.md``, ``SECURITY.md`` and ``uv.lock`` go along, but are no
reason to upload."""


def numbers(root: Path, *where: str) -> dict[int, str]:
    """Return the test builds tagged ``vX.Y.Z.devN``, by N; `where` limits the tags, as in ``git tag``."""
    grammar = re.compile(rf"v{re.escape(release_floor().base_version)}\.dev([1-9][0-9]*)")
    tags = _run("git", "tag", "--list", "v2.*", *where, cwd=str(root)).split()
    return {int(found[1]): tag for tag in tags if (found := grammar.fullmatch(tag))}


def next_version(root: Path) -> tuple[str, str | None]:
    """Return ``(version, last tag)`` for HEAD: one more than the last test build, which must be in HEAD's history.

    Raises:
        GateError: If the clone is shallow, the last tag is not in HEAD's history, or a ``v2.*`` tag sorts later.
    """

    def git(*args: str) -> str:
        return _run("git", *args, cwd=str(root))

    if git("rev-parse", "--is-shallow-repository").strip() == "true":
        raise GateError("a shallow clone may lack tags: fetch the whole history")
    found = numbers(root)
    number = max(found, default=0)
    version, last = f"{release_floor().base_version}.dev{number + 1}", found.get(number)
    if later := [tag for tag in git("tag", "--list", "v2.*").split() if Version(tag[1:]) > Version(version)]:
        raise GateError(f"{version} sorts before {later[0]}: decide in {Path(__file__).name} how later builds are numbered")
    if last and number not in numbers(root, "--merged", "HEAD"):
        raise GateError(f"{last} is a later upload, not in the history of this commit, which is too old for {version}")
    return version, last


def decide(root: Path, pulls: list[dict[str, Any]], sha: str, branch: str) -> tuple[str, str]:
    """Return ``(version, reason)`` for HEAD, the commit `sha` of `branch`; the version is empty when it stays here.

    `pulls` is GitHub's list of the pull requests of that commit; those it did not merge into `branch` do not count.
    """
    merged = [p for p in pulls if p["merge_commit_sha"] == sha and p["merged_at"] and p["base"]["ref"] == branch]
    if not merged:
        return "", "no pull request was merged by this commit"
    if begun := numbers(root, "--points-at", "HEAD"):
        return begun[max(begun)][1:], "this commit has the tag, so its upload began"
    if SKIP_LABEL in {label["name"] for pull in merged for label in pull["labels"]}:
        return "", f"the pull request has the label {SKIP_LABEL}"
    version, last = next_version(root)
    if last and not _run("git", "diff", "--name-only", last, "HEAD", "--", *CODE, cwd=str(root)):
        return "", f"the packages are those of {last}"
    return version, f"the packages changed since {last or 'before the first test build'}"


def main(root: Path = ROOT) -> int:
    """Decide for the commit of the workflow run, print why, and write the version; return 1 when that fails."""
    env, on = os.environ, os.environ.get("PUBLISH_TEST_BUILDS") == "true"
    try:
        call = f"repos/{env['GITHUB_REPOSITORY']}/commits/{env['GITHUB_SHA']}/pulls"
        pulls = json.loads(_run("gh", "api", call, cwd=str(root)))
        if not isinstance(pulls, list):
            raise GateError(f"GitHub did not list the pull requests of the commit: {pulls}")
        version, reason = decide(root, pulls, env["GITHUB_SHA"], env["GITHUB_REF_NAME"])
    except (GateError, ValueError, KeyError, TypeError) as exc:
        if on:
            print(f"no test build: {exc!r}", file=sys.stderr)
            return 1
        version, reason = "", f"{exc!r}"
    print(
        f"{version or 'not uploaded'}: {reason}" + ("" if on else " (PUBLISH_TEST_BUILDS is off: nothing is uploaded)")
    )
    with Path(env["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"version={version if on else ''}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
