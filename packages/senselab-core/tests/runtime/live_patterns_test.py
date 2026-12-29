"""Every field pattern of the comparison table and every precision of an identity policy meets a field of its type."""

from collections.abc import Iterator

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
NOT_HELD = {"audio@3": {"groups.*.timestamps_ns"}}
"""The patterns a type shares with a wider one and holds no field of: every group of an `Audio` is regular."""


def _values(tag: str) -> Iterator[Frozen]:
    """The registered samples of the type `tag`, and one with each optional part they lack."""
    cls = next(c for t, c in WIRE_FORMATS.items() if t.split(".")[0] == tag)
    held = samples_of(cls)
    yield from held
    if cls is Transcript:
        yield Transcript(segments=[TranscriptNode(text="untimed")])
    if cls in (Video, VideoBlob):
        clip = {"span": ClipSpan(start_ns=0, end_ns=1), "frames_root": "f" * 64}
        yield cls.model_validate({**{k: v for k, v in dict(held[0]).items() if k != "identity"}, **clip})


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
def test_every_precision_rounds_a_field(policy: IdentityPolicy, tag: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each precision matches some number the canonical form of a value of its type asks a grid for."""
    asked: set[str] = set()
    grid = TypeHasher.grid

    def spy(self: TypeHasher, path: str, time_step_ns: int | None = None) -> Grid | None:
        asked.add(index_free(path))
        return grid(self, path, time_step_ns)

    monkeypatch.setattr(TypeHasher, "grid", spy)
    hasher = policy.hasher(tag)
    for value in _values(tag):
        canonical_form(value, hasher)
    unmet = {p for p in hasher.precision if not any(field_pattern(p).fullmatch(path) for path in asked)}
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
