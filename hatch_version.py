"""The one version of the three distributions, from the nearest ``v2.*`` tag; run by hatchling's ``code`` source.

On a tag it is the tag. N commits after ``v2.0.0.dev1`` it is ``2.0.0.dev1+N.g<commit>``, and with no such tag
``2.0.0.dev0+N.g<commit>``, N commits from the first. Uncommitted changes add ``.dirty``.
"""

from pathlib import Path

from setuptools_scm import ScmVersion, get_version

UNTAGGED = "2.0.0.dev0"


def commit(version: ScmVersion) -> str:
    """Return the local segment of a commit described as `version`: empty on a tag."""
    return "" if version.exact else version.format_choice("+{distance}.{node}", "+{distance}.{node}.dirty")


def read() -> str:
    """Return the version of the checkout this file is in; `UNTAGGED` outside git."""
    return get_version(
        root=str(Path(__file__).resolve().parent),
        version_scheme="only-version",
        local_scheme=commit,
        git_describe_command=["git", "describe", "--dirty", "--tags", "--long", "--abbrev=10", "--match", "v2.*"],
        fallback_version=UNTAGGED,
    )
