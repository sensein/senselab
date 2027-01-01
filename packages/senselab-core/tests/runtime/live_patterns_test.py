"""Every field pattern of the comparison table and every precision of an identity policy meets a field of its type."""

from collections.abc import Iterator, Mapping
from typing import Any, cast

import numpy
import pytest
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.content import canonical_form, content_identity
from senselab_core.kernel.identity import Grid, IdentityPolicy, TypeHasher, field_pattern, index_free
from senselab_core.kernel.media import ClipSpan, Video, VideoBlob
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.wire import WIRE_FORMATS, from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.compare import COMPARISONS, RunConfigFile, compare, flatten
from senselab_core.runtime.identity_policies import packaged_policies
from senselab_core.testing.values import samples_of

pytestmark = pytest.mark.logic

THRESHOLDS = RunConfigFile.load().thresholds
POLICIES = packaged_policies(THRESHOLDS)
NOT_HELD = {tag: {"groups.*.timestamps_ns"} for tag in ("audio@5", "regular-recording@1")}
"""The patterns a type shares with a wider one and holds no field of: every group of these types is regular."""


def _values(tag: str) -> Iterator[Frozen]:
    """The registered samples of the type `tag`, and one with each optional part they lack."""
    cls = next(c for t, c in WIRE_FORMATS.items() if t.split(".")[0] == tag)
    held = samples_of(cls)
    yield from held
    if cls is Transcript:
        yield Transcript(segments=[TranscriptNode(text="untimed", no_speech_prob=0.1, token_entropy=0.1)])
    if cls in (Video, VideoBlob):
        clip = {"span": ClipSpan(start_ns=0, end_ns=1), "frames_root": "f" * 64}
        yield cls.model_validate({**{k: v for k, v in dict(held[0]).items() if k != "identity"}, **clip})


def _raised(node: object) -> object:
    """`node` with every number 3 higher, so none is 0."""
    if isinstance(node, Mapping):
        return {k: _raised(v) for k, v in node.items()}
    if isinstance(node, list | tuple):
        return [_raised(v) for v in node]
    number = isinstance(node, int | float) and not isinstance(node, bool)
    if number or (isinstance(node, numpy.ndarray) and node.dtype.kind in "iuf"):
        return cast(Any, node) + 3
    return node


@pytest.mark.parametrize("tag", sorted(COMPARISONS))
def test_every_comparison_pattern_is_the_rule_of_a_field(tag: str) -> None:
    """Each pattern is the first to match some field of a value of its type, and `holds` matches one."""
    table = COMPARISONS[tag]
    paths = {index_free(path) for value in _values(tag) for path in flatten(wire_form(value, READER))}
    patterns = [pattern for pattern, _ in table.fields]
    met = {next((p for p in patterns if field_pattern(p).fullmatch(path)), None) for path in paths}
    assert set(patterns) - met == NOT_HELD.get(tag, set())
    assert table.holds is None or any(field_pattern(table.holds).fullmatch(path) for path in paths)


@pytest.mark.parametrize(
    ("policy", "tag"), [(p, tag) for p in POLICIES.values() for tag in p.types], ids=lambda v: getattr(v, "name", v)
)
def test_every_precision_rounds_a_field(policy: IdentityPolicy, tag: str) -> None:
    """Each precision, alone and coarse, changes the canonical form of a value of its type whose numbers are not 0."""
    forms = [_raised(wire_form(value, READER)) for value in _values(tag)]
    unmet = {
        pattern
        for pattern in policy.hasher(tag).precision
        for coarse in [TypeHasher(canonical="quantised", precision={pattern: Grid(step=1e30, relative=0)})]
        if all(repr(canonical_form(form, coarse)) == repr(canonical_form(form)) for form in forms)
    }
    assert unmet == NOT_HELD.get(tag, set())


@pytest.mark.parametrize(("later_ns", "agree"), [(1, True), (2_000_000, False)])
def test_the_times_of_a_word_agreement_are_the_same_within_the_threshold(later_ns: int, agree: bool) -> None:
    """A word's end 1 ns later agrees and keeps the identity under `close`; 2 ms later it does neither."""
    form = wire_form(next(_values("word-agreement@1")))
    moved = wire_form(from_wire_form(form))
    moved["span"][0]["end_ns"] += later_ns
    assert compare(form, moved, THRESHOLDS).agree is agree
    identities = [content_identity(from_wire_form(f), POLICIES["close"]) for f in (form, moved)]
    assert (identities[0] == identities[1]) is agree
