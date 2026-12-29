"""The one version of the three distributions, from the nearest ``v2.*`` tag; run by hatchling's ``code`` source.

On a tag it is the tag, the highest if there are several. N commits after ``v2.0.0.dev1`` it is
``2.0.0.dev1+N.g<commit>``, and with no such tag ``2.0.0.dev0+N.g<commit>``, N commits from the first. Uncommitted
changes add ``.dirty``.
"""

import subprocess
from pathlib import Path

from packaging.version import Version
from setuptools_scm import ScmVersion, get_version

ROOT = Path(__file__).resolve().parent
UNTAGGED = "2.0.0.dev0"
TAGS = "v2.*"
"""The pattern of the tags that count."""


def tag() -> str:
    """Return the highest tag of the nearest commit that has any, or the pattern `TAGS` where there is none."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout

    try:
        nearest = git("describe", "--tags", "--abbrev=0", "--match", TAGS).strip()
    except (OSError, subprocess.CalledProcessError):
        return TAGS
    beside = git("tag", "--list", TAGS, "--points-at", f"{nearest}^{{commit}}").split()
    return max(beside, key=lambda name: Version(name[1:]))


def commit(version: ScmVersion) -> str:
    """Return the local segment of a commit described as `version`: empty on a tag."""
    return "" if version.exact else version.format_choice("+{distance}.{node}", "+{distance}.{node}.dirty")


def read() -> str:
    """Return the version of the checkout this file is in; `UNTAGGED` outside git."""
    return get_version(
        root=str(ROOT),
        version_scheme="only-version",
        local_scheme=commit,
        git_describe_command=["git", "describe", "--dirty", "--tags", "--long", "--abbrev=10", "--match", tag()],
        fallback_version=UNTAGGED,
    )
