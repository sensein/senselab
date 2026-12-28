"""The one version of the three distributions, from the nearest ``v2.*`` tag; run by hatchling's ``code`` source.

On a tag it is the tag. N commits after ``v2.0.0.dev1`` it is ``2.0.0a0.devN``; after any other tag it is what
setuptools-scm's ``guess-next-dev`` gives. With no such tag it is `UNTAGGED`.
"""

from pathlib import Path

from setuptools_scm import ScmVersion, get_version
from setuptools_scm.version import guess_next_dev_version

UNTAGGED = "2.0.0.dev0"


def next_version(version: ScmVersion) -> str:
    """Return the version of a commit described as `version`."""
    tag = version.tag
    if str(tag) == UNTAGGED:
        return UNTAGGED
    if version.exact or tag.dev is None or tag.pre is not None:
        return guess_next_dev_version(version)
    return version.format_next_version(lambda after: f"{after.tag.base_version}a0")


def read() -> str:
    """Return the version of the checkout this file is in."""
    return get_version(
        root=str(Path(__file__).resolve().parent),
        version_scheme=next_version,
        local_scheme="no-local-version",
        git_describe_command=["git", "describe", "--dirty", "--tags", "--long", "--match", "v2.*"],
        fallback_version=UNTAGGED,
    )
