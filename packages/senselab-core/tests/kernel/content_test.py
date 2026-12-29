"""Content identity: the canonical form of a value under a hasher, the type invariants and the source rule."""

import shutil
import tracemalloc
from pathlib import Path

import numpy
import pytest
import soundfile
from senselab_core.kernel._base import value_digest
from senselab_core.kernel.content import (
    canonical_form,
    content_identity,
    effective_hasher,
    input_identity,
    source_identity,
)
from senselab_core.kernel.identity import BLOCK, EXACT, EXACT_SLICE, Grid, IdentityPolicy, TypeHasher, quantised
from senselab_core.kernel.results import Annotation, Embedding
from senselab_core.kernel.signals import (
    Audio,
    ChannelInfo,
    PlainText,
    Recording,
    RegularGroup,
)
from senselab_core.kernel.time import Span, TimeAnchor
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.audio_io import READER, open_audio
from senselab_core.runtime.store import output_identity

pytestmark = pytest.mark.logic

SAMPLES = Grid(step=1e-6, relative=0.0)
AUDIO_HASHER = TypeHasher(canonical="quantised", precision={"groups.*.data": SAMPLES})


def _audio(samples: numpy.ndarray, anchor: TimeAnchor | None = None) -> Audio:
    held = Audio.from_array(samples.astype(numpy.float32), 8000)
    return held if anchor is None else Audio(groups=held.groups, anchor=anchor)


def _centres(n: int = 64, step: float = 1e-6) -> numpy.ndarray:
    """Samples at bucket centres of a `step` grid, so a perturbation far below `step` cannot cross an edge."""
    return (numpy.arange(1, n + 1) + 0.5) * step


def _wav(path: Path) -> Path:
    soundfile.write(path, numpy.sin(numpy.arange(800) / 10).astype(numpy.float32), 8000, subtype="FLOAT")
    return path


def _anchor(clock: str, start: int | None = None) -> TimeAnchor:
    return TimeAnchor(clock_id=clock, absolute_start_ns=start)


def test_there_is_one_exact_rule() -> None:
    """Without a hasher a value is hashed as under `EXACT`, whatever its type."""
    for value in (_audio(_centres()), Embedding(vector=numpy.arange(4, dtype=numpy.float32), space="s"), {"a": [1]}, 7):
        assert input_identity(value) == input_identity(value, EXACT)


def test_a_text_keeps_its_own_identity_under_every_hasher() -> None:
    """A `PlainText` is identified by its content whatever the hasher."""
    text = PlainText(content="hello")
    assert input_identity(text) == input_identity(text, AUDIO_HASHER) == text.identity


@pytest.mark.parametrize("hasher", [EXACT, AUDIO_HASHER])
def test_file_backed_identity_ignores_path(tmp_path: Path, hasher: TypeHasher) -> None:
    """One file at two paths is one identity, for a recording, its undecoded group and its decoded group."""
    a, b = _wav(tmp_path / "a.wav"), tmp_path / "b.wav"
    shutil.copy(a, b)
    first, second = open_audio(a), open_audio(b)
    assert input_identity(first, hasher) == input_identity(second, hasher) == first.identity
    g1, g2 = first.group, second.group
    assert input_identity(g1, hasher) == input_identity(g2, hasher)
    d1, d2 = RegularGroup.decoded_from(g1, READER), RegularGroup.decoded_from(g2, READER)
    assert input_identity(d1, hasher) == input_identity(d2, hasher) == input_identity(g1, hasher)


def test_a_source_changes_identity_when_its_bytes_do(tmp_path: Path) -> None:
    """Content, not place: two files with different samples have different identities."""
    a = _wav(tmp_path / "a.wav")
    b = tmp_path / "b.wav"
    soundfile.write(b, numpy.cos(numpy.arange(800) / 10).astype(numpy.float32), 8000, subtype="FLOAT")
    assert input_identity(open_audio(a)) != input_identity(open_audio(b))


@pytest.mark.parametrize("hasher", [EXACT, AUDIO_HASHER])
def test_a_source_is_hashed_exact_whatever_the_hasher(tmp_path: Path, hasher: TypeHasher) -> None:
    """The hasher actually applied to a source or a text is `EXACT`, so a source-only job slices the same under any."""
    source = open_audio(_wav(tmp_path / "s.wav"))
    assert source_identity(source) == source.identity
    assert effective_hasher(source, hasher) == EXACT == effective_hasher(source.group, hasher)
    assert effective_hasher(PlainText(content="x"), hasher) == EXACT
    assert effective_hasher(_audio(_centres()), hasher) == hasher


def test_a_recording_with_a_sourced_and_a_held_group_is_a_source(tmp_path: Path) -> None:
    """One stamped group makes the recording a source, whose identity covers its held group too."""
    stamped = open_audio(_wav(tmp_path / "s.wav")).group
    held = RegularGroup(
        channels=(ChannelInfo(name="e", type="ecg", units="mV"),),
        sampling_rate=100.0,
        data=numpy.ones((1, 8), dtype=numpy.float32),
    )
    mixed = Recording(groups={"a": stamped, "b": held}, anchor=_anchor("c"))
    other = Recording(
        groups={"a": stamped, "b": held.model_copy(update={"data": numpy.zeros((1, 8), numpy.float32)})},
        anchor=_anchor("c"),
    )
    assert input_identity(mixed, AUDIO_HASHER) == mixed.identity != other.identity == input_identity(other)


def test_a_recording_is_its_samples_not_its_place() -> None:
    """Equal samples on two clocks have one identity under every hasher, and no hasher restores the place."""
    samples = _centres()
    here, there = _audio(samples, _anchor("clock-a", 0)), _audio(samples, _anchor("clock-b", 5_000_000_000))
    for hasher in (EXACT, AUDIO_HASHER):
        assert input_identity(here, hasher) == input_identity(there, hasher)


def test_a_generic_recording_ignores_its_anchor_too() -> None:
    """The invariant is the type's: a `Recording` that is not audio has it as well."""
    data = numpy.ones((1, 8), dtype=numpy.float32)
    group = RegularGroup(channels=(ChannelInfo(name="e", type="ecg", units="mV"),), sampling_rate=100.0, data=data)
    one = Recording(groups={"e": group}, anchor=_anchor("a", 1))
    two = Recording(groups={"e": group}, anchor=_anchor("b", 2))
    assert input_identity(one) == input_identity(two)


def test_kernel_values_in_a_list_are_projected() -> None:
    """Two equal-sample audios on different clocks hash equal inside a list or a mapping."""
    samples = _centres()
    one, two = _audio(samples, _anchor("a")), _audio(samples, _anchor("b", 9))
    assert input_identity([one], AUDIO_HASHER) == input_identity([two], AUDIO_HASHER)
    assert input_identity({"k": [one]}) == input_identity({"k": [two]})
    assert input_identity([one]) != input_identity([_audio(samples + 2e-6)])


def test_an_integer_leaf_takes_the_integer_rule_in_a_value() -> None:
    """A scalar `*_ns` on a frame multiple is mid-bucket: 999 999 ns and 1 000 000 ns hash equal."""
    hasher = TypeHasher(canonical="quantised", precision={"span.*_ns": Grid(step=1_000_000.0, relative=0.0)})

    def annotation(start: int) -> Annotation:
        span = Span(start_ns=start, end_ns=start + 5_000_000, clock_id="c")
        return Annotation(span=span, label="x", value=None, score=None, producer="p")

    assert input_identity(annotation(999_999), hasher) == input_identity(annotation(1_000_000), hasher)
    assert input_identity(annotation(1_499_999), hasher) != input_identity(annotation(1_500_000), hasher)
    assert input_identity(annotation(999_999)) != input_identity(annotation(1_000_000))


def test_the_hasher_is_in_the_identity() -> None:
    """A value whose bucket indices equal its raw values still has another identity under another hasher."""
    unit = TypeHasher(canonical="quantised", precision={"x": Grid(step=1.0, relative=0.0)})
    assert canonical_form({"x": 3}, unit) == canonical_form({"x": 3}, EXACT)
    assert input_identity({"x": 3}, unit) != input_identity({"x": 3}, EXACT)
    assert input_identity({"x": 3}, unit) == input_identity(
        {"x": 3}, TypeHasher(canonical="quantised", precision={"x": Grid(step=1.0, relative=0.0)})
    )


def test_a_hasher_for_another_type_leaves_a_value_exact() -> None:
    """Patterns that match no leaf of a value change nothing about its form, only its hasher's mark."""
    other = TypeHasher(canonical="quantised", precision={"nothing.here": Grid(step=1.0, relative=0.0)})
    value = Embedding(vector=numpy.array([1.0, 2.0 + 1e-12]), space="s")
    assert canonical_form(value, other) == canonical_form(value, EXACT)


def test_values_differing_far_below_precision_hash_equal() -> None:
    """Samples that differ by a thousandth of the step, as one process on two platforms differs, hash equal."""
    samples = _centres()
    nudged = samples + 1e-9 * numpy.where(numpy.arange(samples.size) % 2 == 0, 1, -1)
    assert input_identity(_audio(samples), AUDIO_HASHER) == input_identity(_audio(nudged), AUDIO_HASHER)
    assert input_identity(_audio(samples)) != input_identity(_audio(nudged))


def test_values_differing_beyond_precision_hash_apart() -> None:
    """Samples that differ by two steps hash apart."""
    samples = _centres()
    assert input_identity(_audio(samples), AUDIO_HASHER) != input_identity(_audio(samples + 2e-6), AUDIO_HASHER)


def test_an_exact_hash_sees_any_change() -> None:
    """Under `EXACT` a change of one part in 10**12 is a change."""
    one = Embedding(vector=numpy.array([1.0, 2.0], dtype=numpy.float64), space="s")
    two = Embedding(vector=numpy.array([1.0, 2.0 + 1e-12], dtype=numpy.float64), space="s")
    assert input_identity(one) != input_identity(two)
    assert input_identity(one) == input_identity(one.model_copy())


def test_a_kernel_value_without_a_wire_form_is_hashed_by_its_canonical_digest() -> None:
    """A value no port carries (`TypeHasher` here) has no wire form: it is exact, equal when its fields are."""
    one = TypeHasher(canonical="quantised", precision={"x": SAMPLES})
    other = TypeHasher(canonical="quantised", precision={"x": Grid(step=1e-3, relative=0.0)})
    assert input_identity(one, AUDIO_HASHER) == input_identity(one.model_copy(), AUDIO_HASHER)
    assert input_identity(one) != input_identity(other)
    assert input_identity([one]) != input_identity([other])


def test_content_identity_hashes_each_kernel_value_by_its_own_type() -> None:
    """Each kernel value takes its own type's hasher wherever it is held; every other leaf is exact."""
    samples = _centres()
    near = samples + 1e-9
    policy = IdentityPolicy(name="p", types={"audio@5": AUDIO_HASHER})
    one, two = content_identity(_audio(samples), policy), content_identity(_audio(near), policy)
    assert (
        one.identity == two.identity != content_identity(_audio(samples), IdentityPolicy(name="b", types={})).identity
    )
    assert one.hasher != EXACT_SLICE
    for wrap in (lambda a: [a, 1], lambda a: {"k": a}, lambda a: [{"k": [a]}]):
        assert content_identity(wrap(_audio(samples)), policy) == content_identity(wrap(_audio(near)), policy)
    assert content_identity({"x": 1}, policy) == (input_identity({"x": 1}), EXACT_SLICE)
    mixed = [_audio(samples), Recording(groups=_audio(samples).groups, anchor=_audio(samples).anchor)]
    assert content_identity(mixed, IdentityPolicy(name="b", types={})) == (input_identity(mixed), EXACT_SLICE)
    assert content_identity(mixed, policy).hasher == one.hasher


def test_a_raw_number_beside_a_kernel_value_stays_exact() -> None:
    """A policy's `*` precision applies inside a kernel value only: `[emb, 0.1]` and `[emb, 0.4]` differ."""
    coarse = TypeHasher(canonical="quantised", precision={"*": Grid(step=1.0, relative=0.0)})
    policy = IdentityPolicy(name="star", types={"embedding@1": coarse})
    emb = Embedding(vector=numpy.array([0.25]), space="s")
    assert content_identity([emb, 0.1], policy).identity != content_identity([emb, 0.4], policy).identity
    assert content_identity(emb, policy) == content_identity(Embedding(vector=numpy.array([0.5]), space="s"), policy)


@pytest.mark.parametrize("frames", [1, BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK + 7])
@pytest.mark.parametrize("grid", [SAMPLES, Grid(step=1e-6, relative=1e-3), Grid(step=1e-9, relative=0.0)])
def test_a_quantised_array_of_any_length_is_digested_as_its_buckets(frames: int, grid: Grid) -> None:
    """Also where the last value alone is one the grid does not resolve, which keeps all of them exact."""
    values = numpy.random.default_rng(frames).uniform(-1, 1, (3, frames)).astype(numpy.float32)
    values[-1, -1] = 1e7
    hasher = TypeHasher(canonical="quantised", precision={"x": grid})
    form = {"hasher": hasher.model_dump(), "form": {"x": quantised(values, grid)}}
    assert input_identity({"x": values}, hasher) == "content:" + value_digest("identity-form", form)


def test_what_an_identity_holds_at_once_does_not_grow_with_the_sound() -> None:
    """Exact, in buckets, and as an output of a job: the most memory held at a time is that of some blocks."""
    held, samples = [], numpy.full((2, 64 * BLOCK), 0.25, dtype=numpy.float32)
    for hasher in (EXACT, AUDIO_HASHER, None):
        audio = _audio(samples)
        form = wire_form(audio)
        tracemalloc.start()
        try:
            _ = output_identity({"audio": form}) if hasher is None else input_identity(audio, hasher)
            held.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    assert max(held) < 16 * BLOCK * numpy.dtype(numpy.float64).itemsize < samples.nbytes, held
