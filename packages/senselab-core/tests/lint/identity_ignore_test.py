"""Every kernel type with an `identity` leaf lists it, with the anchor a recording carries, in every identity policy."""

import pytest
from senselab_core.kernel.identity import IdentityPolicy, TypeHasher
from senselab_core.kernel.wire import WIRE_FORMATS
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.identity_policies import packaged_policies

pytestmark = pytest.mark.logic

IDENTITY_LEAF = "identity"
ANCHOR = "anchor.*"


TYPES = {tag.split(".", 1)[0]: cls for tag, cls in WIRE_FORMATS.items() if IDENTITY_LEAF in cls.model_fields}


def unlisted(policy: IdentityPolicy) -> list[str]:
    """Return what `policy` fails to ignore: the `identity` leaf of each type with one, and a recording's anchor."""
    needed = {tag: [IDENTITY_LEAF, *([ANCHOR] if "anchor" in cls.model_fields else [])] for tag, cls in TYPES.items()}
    return [
        f"{policy.name}: {tag} does not ignore {leaf}"
        for tag, leaves in sorted(needed.items())
        for leaf in leaves
        if leaf not in policy.hasher(tag).ignore
    ]


def test_the_types_with_an_identity_leaf_are_the_signals() -> None:
    """The lint covers audio, recording and text; a new type with an `identity` leaf joins it by its field."""
    assert sorted(TYPES) == ["audio@3", "recording@3", "text@1"]


def test_identity_leaf_listed_in_ignore() -> None:
    """Every packaged policy ignores the `identity` leaf of every type that has one (P-14)."""
    for policy in packaged_policies(RunConfigFile.load().thresholds).values():
        assert unlisted(policy) == []


def test_the_lint_finds_a_policy_that_lists_nothing() -> None:
    """A policy that names a type's hasher without the `identity` leaf or the anchor is reported for each."""
    bare = IdentityPolicy(name="bare", types={"audio@3": TypeHasher()})
    found = unlisted(bare)
    assert "bare: audio@3 does not ignore identity" in found
    assert "bare: audio@3 does not ignore anchor.*" in found
    assert "bare: text@1 does not ignore identity" in found
