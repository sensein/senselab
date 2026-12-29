"""Every kernel type with an `identity` leaf declares that it is left out of the content identity (P-14)."""

from typing import ClassVar

import pytest
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.wire import WIRE_FORMATS

pytestmark = pytest.mark.logic

IDENTITY_LEAF = "identity"
ANCHOR = "anchor.*"


def undeclared(types: dict[str, type[Frozen]]) -> list[str]:
    """Return what each type fails to declare in `identity_ignore`: its `identity` leaf and any `anchor`."""
    out = []
    for tag, cls in sorted(types.items()):
        if IDENTITY_LEAF not in cls.model_fields:
            continue
        needed = [IDENTITY_LEAF, *([ANCHOR] if "anchor" in cls.model_fields else [])]
        out += [f"{tag} does not ignore {leaf}" for leaf in needed if leaf not in cls.identity_ignore]
    return out


def test_the_types_with_an_identity_leaf_are_the_signals() -> None:
    """The lint covers the signals and text; a new type with an `identity` leaf joins it by its field."""
    assert sorted(t for t, c in WIRE_FORMATS.items() if IDENTITY_LEAF in c.model_fields) == [
        "accelerometry@1.0",
        "audio@5.0",
        "recording@3.0",
        "regular-recording@1.0",
        "text@1.0",
        "video@3.0",
    ]


def test_identity_leaf_listed_in_ignore() -> None:
    """Every kernel type with an `identity` leaf declares it left out, and a recording its anchor."""
    assert undeclared(dict(WIRE_FORMATS)) == []


def test_the_lint_finds_a_type_that_declares_nothing() -> None:
    """A type with an `identity` leaf and an `anchor` that declares nothing is reported for each."""

    class Bare(Frozen):
        identity: str
        anchor: str

    class Half(Frozen):
        identity: str
        identity_ignore: ClassVar[tuple[str, ...]] = ("identity",)

    found = undeclared({"bare@1.0": Bare, "half@1.0": Half})
    assert found == ["bare@1.0 does not ignore identity", "bare@1.0 does not ignore anchor.*"]
