"""`audio.redact`: the words a text span touches, masked in the audio, and what is refused rather than left unmasked."""

from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy
import pytest
import redact_fixture as fx
import soundfile
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.audio.tasks.redact import mask
from senselab.audio.tasks.speech_to_text import qwen_asr
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals, Transcript
from senselab_core.kernel.signals import Audio, RegularGroup
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
MEMBERS = Path(__file__).parents[3] / "consolidation" / "members.yaml"
SPEECH = Path(__file__).parents[6] / "tutorial_audio_files" / "sample_speech.wav"
WORDS = "my name is Alice Smith today"
MS = fx.MS


def _rows(found: Intervals) -> list[tuple[int, int, str]]:
    return list(zip(found.start_ns.tolist(), found.end_ns.tolist(), found.label.tolist(), strict=True))


def _zeroed(x: numpy.ndarray) -> numpy.ndarray:
    return numpy.flatnonzero((x == 0).all(axis=0))


@pytest.mark.logic
def test_the_words_a_span_touches_are_silenced_and_nothing_else_changes() -> None:
    """A span over "Alice Smith" zeroes those two words' samples in every channel; the rest is bit-identical."""
    audio = fx.audio(channels=2)
    out, masked = fx.redact(audio, fx.words(WORDS), [fx.over(WORDS, "Alice Smith", "NAME")], pad_s=0.0)
    before, after = fx.samples(audio), fx.samples(out)
    assert (after[:, 300:500] == 0).all()
    assert numpy.array_equal(after[:, :300], before[:, :300]) and numpy.array_equal(after[:, 500:], before[:, 500:])
    assert _rows(masked) == [(300 * MS, 500 * MS, "NAME")]
    assert masked.clock_id == audio.anchor.clock_id


@pytest.mark.logic
def test_a_span_inside_a_word_masks_the_whole_word() -> None:
    """Three characters of "Alice" mask all of "Alice", and only it."""
    audio = fx.audio()
    out, masked = fx.redact(audio, fx.words(WORDS), [fx.over(WORDS, "lic", "NAME")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(300, 400))
    assert _rows(masked) == [(300 * MS, 400 * MS, "NAME")]


@pytest.mark.logic
def test_a_span_that_selects_no_word_fails_its_item() -> None:
    """The space between two words, an empty span inside a word and a span past the text select nothing to mask."""
    audio = fx.audio()
    space = WORDS.index("is ") + 2
    for span in ((space, space + 1), (WORDS.index("Alice") + 2,) * 2):
        error = fx.refused(audio, fx.words(WORDS), [fx.chars(WORDS, *span, "NAME")], pad_s=0.0)
        assert isinstance(error, ContentFault) and "no word to mask" in str(error)


@pytest.mark.logic
def test_no_spans_returns_the_audio_unchanged_and_no_intervals() -> None:
    """A text with nothing found is redacted by nothing."""
    audio = fx.audio()
    out, masked = fx.redact(audio, fx.words(WORDS), [], pad_s=0.5)
    assert numpy.array_equal(fx.samples(out), fx.samples(audio)) and not len(masked.start_ns)


@pytest.mark.logic
def test_padding_grows_both_sides_and_stops_at_the_recording() -> None:
    """0.05 s of padding takes "Alice" from [300, 400) ms to [250, 450); a word at either end stops at it."""
    audio = fx.audio()
    out, masked = fx.redact(audio, fx.words(WORDS), [fx.over(WORDS, "Alice", "NAME")], pad_s=0.05)
    assert _zeroed(fx.samples(out)).tolist() == list(range(250, 450))
    assert _rows(masked) == [(250 * MS, 450 * MS, "NAME")]
    ends = fx.words(WORDS, times={"my": (0, 100 * MS), "today": (1900 * MS, 2000 * MS)})
    out, masked = fx.redact(audio, ends, [fx.over(WORDS, "my", "A"), fx.over(WORDS, "today", "B")], pad_s=0.05)
    assert _rows(masked) == [(0, 150 * MS, "A"), (1850 * MS, 2000 * MS, "B")]
    assert _zeroed(fx.samples(out)).tolist() == [*range(150), *range(1850, 2000)]


@pytest.mark.logic
def test_padded_spans_that_overlap_merge_and_join_their_labels_once_in_order() -> None:
    """Padded 0.01 s, words [100, 200), [200, 300) and [300, 400) are one mask; "today" [500, 600) is its own row."""
    spans = [
        fx.over(WORDS, "is", "DATE"),
        fx.over(WORDS, "name", "NAME"),
        fx.over(WORDS, "Alice", "NAME"),
        fx.over(WORDS, "today", "NAME"),
    ]
    _, masked = fx.redact(fx.audio(), fx.words(WORDS), spans, pad_s=0.01)
    assert _rows(masked) == [(90 * MS, 410 * MS, "NAME+DATE"), (490 * MS, 610 * MS, "NAME")]


@pytest.mark.logic
def test_padded_spans_that_touch_merge_and_ones_a_sample_apart_stay_two_rows() -> None:
    """Words "name" [100, 200), "Alice" [300, 400) padded 0.05 s meet at 250 ms and merge; at 0.0499 s two rows."""
    spans = [fx.over(WORDS, "name", "A"), fx.over(WORDS, "Alice", "B")]
    _, merged = fx.redact(fx.audio(), fx.words(WORDS), spans, pad_s=0.05)
    assert _rows(merged) == [(50 * MS, 450 * MS, "A+B")]
    _, apart = fx.redact(fx.audio(), fx.words(WORDS), spans, pad_s=0.0499)
    assert _rows(apart) == [(50 * MS, 250 * MS, "A"), (250 * MS, 450 * MS, "B")]


@pytest.mark.logic
def test_the_mask_rounds_outward_to_whole_samples() -> None:
    """Words [100.4, 200.6) and [300.6, 400.4) ms at 1 kHz mask samples 100-200 and 300-400, the partly covered too."""
    transcript = fx.words(WORDS, times={"name": (100_400_000, 200_600_000), "Alice": (300_600_000, 400_400_000)})
    spans = [fx.over(WORDS, "name", "N"), fx.over(WORDS, "Alice", "M")]
    out, masked = fx.redact(fx.audio(), transcript, spans, pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == [*range(100, 201), *range(300, 401)]
    assert _rows(masked) == [(100 * MS, 201 * MS, "N"), (300 * MS, 401 * MS, "M")]


@pytest.mark.logic
def test_a_boundary_on_a_sample_is_not_moved_by_float_error() -> None:
    """At 48 kHz 0.009 s is sample 432 exactly, though `int(0.009 * 48000)` is 431: the mask starts at 432."""
    rate = 48_000.0
    assert int(0.009 * rate) == 431
    audio = fx.audio(frames=20_000, rate=rate)
    transcript = fx.words("a b", times={"a": (9 * MS, 109 * MS)}, frames=20_000, rate=rate)
    out, masked = fx.redact(audio, transcript, [fx.over("a b", "a", "L")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(432, 5232))
    assert _rows(masked) == [(9 * MS, 109 * MS, "L")]


@pytest.mark.logic
def test_the_mask_widens_by_the_time_step_the_transcript_declares() -> None:
    """Word times known to 80 ms may be that wrong either way: "Alice" [300, 400) masks [220, 480) at that grid."""
    audio = fx.audio()
    out, masked = fx.redact(audio, fx.words(WORDS, step_ns=80 * MS), [fx.over(WORDS, "Alice", "NAME")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(220, 480))
    assert _rows(masked) == [(220 * MS, 480 * MS, "NAME")]


@pytest.mark.logic
def test_a_segment_without_words_is_masked_over_its_own_span() -> None:
    """A segment timed as a whole, with no words, is masked whole when a span touches any of it."""
    audio = fx.audio()
    out, masked = fx.redact(
        audio,
        fx.segments(("first part", 100, 600), ("second part", 600, 900)),
        [fx.over("first part second part", "second", "X")],
        pad_s=0.0,
    )
    assert _zeroed(fx.samples(out)).tolist() == list(range(0, 2000))
    assert _rows(masked) == [(0, 2000 * MS, "X")]


@pytest.mark.logic
def test_spans_are_read_over_segments_joined_by_one_space() -> None:
    """Offsets run over the segments' texts joined by one space: a span in the second segment finds its word."""
    audio = fx.audio()
    transcript = fx.words_in_segments(["hello there", "Alice Smith"], start_ms=0, word_ms=100)
    text = "hello there Alice Smith"
    out, masked = fx.redact(audio, transcript, [fx.over(text, "Smith", "NAME")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(300, 400))


@pytest.mark.logic
def test_a_span_over_a_word_and_its_comma_masks_the_word_and_a_comma_alone_is_refused() -> None:
    """Punctuation is not spoken: "Smith," masks "Smith"; a span over the comma alone selects no word."""
    text = "Dr Smith, please"
    audio = fx.audio()
    transcript = fx.words(text, words=["Dr", "Smith", "please"])
    out, _ = fx.redact(audio, transcript, [fx.chars(text, 3, 9, "N")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(100, 200))
    assert isinstance(fx.refused(audio, transcript, [fx.chars(text, 8, 9, "N")], pad_s=0.0), ContentFault)


@pytest.mark.logic
def test_bleep_is_a_tone_at_the_peak_of_what_it_masks_and_restarts_in_each_mask() -> None:
    """The masked samples are `peak * sin(2 pi hz t)` from the mask's own start, per mask, the same in all channels."""
    audio = fx.audio(channels=2)
    spans = [fx.over(WORDS, "name", "A"), fx.over(WORDS, "Alice", "B")]
    out, masked = fx.redact(audio, fx.words(WORDS), spans, pad_s=0.0, fill="bleep", bleep_hz=100.0)
    before, after = fx.samples(audio), fx.samples(out)
    for lo, hi in ((100, 200), (300, 400)):
        peak = numpy.abs(before[:, lo:hi]).max()
        t = numpy.arange(hi - lo, dtype=numpy.float32) / 1000.0
        expected = (peak * numpy.sin(2.0 * numpy.pi * 100.0 * t)).astype(numpy.float32)
        for channel in (0, 1):
            assert numpy.allclose(after[channel, lo:hi], expected, atol=1e-6)
    assert numpy.array_equal(after[:, :100], before[:, :100]) and len(masked.start_ns) == 2


@pytest.mark.logic
def test_what_a_mask_holds_depends_on_the_masked_samples_only_through_their_peak() -> None:
    """Two recordings that differ everywhere inside the span, with the same peak there, mask to the same samples."""
    first, second = fx.audio(seed=1), fx.audio(seed=2)
    one, two = fx.samples(first).copy(), fx.samples(second).copy()
    one[:, 300:400], two[:, 300:400] = one[:, 300:400] * 0.5, -two[:, 300:400][:, ::-1] * 0.25
    one[0, 350], two[0, 399] = 0.7, 0.7
    one[0, 300:400] = numpy.clip(one[0, 300:400], -0.7, 0.7)
    two[0, 300:400] = numpy.clip(two[0, 300:400], -0.7, 0.7)
    a, b = fx.audio_of(one, 1000.0), fx.audio_of(two, 1000.0)
    assert not numpy.array_equal(one[:, 300:400], two[:, 300:400])
    for fill, hz in (("silence", None), ("bleep", 100.0)):
        out_a, _ = fx.redact(a, fx.words(WORDS), [fx.over(WORDS, "Alice", "N")], pad_s=0.0, fill=fill, bleep_hz=hz)
        out_b, _ = fx.redact(b, fx.words(WORDS), [fx.over(WORDS, "Alice", "N")], pad_s=0.0, fill=fill, bleep_hz=hz)
        assert numpy.array_equal(fx.samples(out_a)[:, 300:400], fx.samples(out_b)[:, 300:400]), fill


@pytest.mark.logic
@pytest.mark.parametrize("fill,hz", [("silence", None), ("bleep", 440.0)])
def test_real_speech_is_gone_from_what_is_masked_and_untouched_elsewhere(
    fill: str, hz: float | None, tmp_path: Path
) -> None:
    """On a speech recording, nothing correlates with the original inside the masks, even after a 16-bit round trip."""
    samples, rate = soundfile.read(SPEECH, dtype="float32", always_2d=True)
    audio = Audio.from_array(samples.T, float(rate))
    words = [(f"w{i}", i * 0.5, i * 0.5 + 0.4) for i in range(int(samples.shape[0] / rate / 0.5) - 1)]
    transcript = fx.timed_words(audio, words)
    text = " ".join(w for w, _, _ in words)
    spans = [fx.over(text, w, "PII") for w, _, _ in words[1::3]]
    out, masked = fx.redact(audio, transcript, spans, pad_s=0.0, fill=fill, bleep_hz=hz)
    before, after = fx.samples(audio), fx.samples(out)
    inside = numpy.zeros(before.shape[1], dtype=bool)
    for lo, hi in zip(masked.start_ns.tolist(), masked.end_ns.tolist(), strict=True):
        inside[round(lo * rate / 1e9) : round(hi * rate / 1e9)] = True
    assert inside.any() and not inside.all()
    assert numpy.array_equal(after[:, ~inside], before[:, ~inside])
    soundfile.write(tmp_path / "out.wav", after.T, rate, subtype="PCM_16")
    again, _ = soundfile.read(tmp_path / "out.wav", dtype="float32", always_2d=True)
    for channel in range(before.shape[0]):
        original, kept = before[channel][inside], again[:, channel][inside]
        if fill == "silence":
            assert not kept.any()
        else:
            assert abs(float(numpy.corrcoef(original, kept)[0, 1])) < 0.1
    group = out.groups["audio"]
    assert isinstance(group, RegularGroup) and group.source is None


@pytest.mark.logic
@given(
    starts=st.lists(st.integers(0, 1900), min_size=1, max_size=6, unique=True),
    durations=st.lists(st.integers(1, 100), min_size=6, max_size=6),
    pad_ms=st.integers(0, 40),
    offset_us=st.integers(0, 999),
)
@settings(max_examples=40, deadline=None)
def test_every_sample_of_every_padded_word_is_masked_and_none_a_sample_beyond(
    starts: list[int], durations: list[int], pad_ms: int, offset_us: int
) -> None:
    """For any words, padding and sub-sample offset, the mask holds each padded word and goes under a sample past it."""
    frames = 2100
    spans = [(s * MS + offset_us * 1000, (s + d) * MS + offset_us * 1000) for s, d in zip(sorted(starts), durations)]
    audio = fx.audio(frames=frames)
    texts = [f"w{i}" for i in range(len(spans))]
    transcript = fx.timed_words(audio, [(t, 0.0, 0.0) for t in texts], exact_ns=spans)
    text = " ".join(texts)
    out, _ = fx.redact(audio, transcript, [fx.over(text, t, "X") for t in texts], pad_s=pad_ms / 1000)
    zero = numpy.zeros(frames, dtype=bool)
    zero[_zeroed(fx.samples(out))] = True
    want, near = numpy.zeros(frames, dtype=bool), numpy.zeros(frames, dtype=bool)
    for a, b in spans:
        lo, hi = max(0, a - pad_ms * MS), min(frames * MS, b + pad_ms * MS)
        first, stop = lo // MS, -(-hi // MS)
        want[first:stop] = True
        near[max(0, first - 1) : min(frames, stop + 1)] = True
    assert (zero | ~want).all(), "a sample of a padded word is not masked"
    assert (near | ~zero).all(), "a sample more than one past a padded word is masked"
    assert zero.sum() >= 1


@pytest.mark.logic
def test_params_have_no_default_for_the_padding_or_the_fill_and_a_bleep_needs_its_frequency() -> None:
    """`pad_s` and `fill` are required; `bleep_hz` is given with a bleep and only then, above 0."""
    ok = {"pad_s": 0.1, "fill": "silence"}
    assert mask.RedactParams.model_validate(ok).bleep_hz is None
    for bad in (
        {"fill": "silence"},
        {"pad_s": 0.1},
        {**ok, "fill": "noise"},
        {**ok, "pad_s": -0.1},
        {**ok, "fill": "bleep"},
        {**ok, "bleep_hz": 440.0},
        {**ok, "fill": "bleep", "bleep_hz": 0.0},
        {**ok, "unknown": 1},
    ):
        with pytest.raises(ValidationError):
            mask.RedactParams.model_validate(bad)
    assert mask.RedactParams.model_validate({**ok, "fill": "bleep", "bleep_hz": 440.0}).bleep_hz == 440.0


@pytest.mark.logic
def test_a_bleep_at_or_above_half_the_sampling_rate_is_refused() -> None:
    """500 Hz at 1 kHz is a tone that aliases to nothing it names: refused, with the rate in the message."""
    error = fx.refused(
        fx.audio(), fx.words(WORDS), [fx.over(WORDS, "Alice", "N")], pad_s=0.0, fill="bleep", bleep_hz=500.0
    )
    assert isinstance(error, ContentFault) and "1000" in str(error)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("untimed word", "a word with no time"),
        ("unmatched token", "no word of the transcript matches"),
        ("other text", "another text"),
        ("other clock", "a clock the audio is not on"),
        ("beyond the audio", "a word outside the audio"),
        ("no duration", "a word with no duration"),
        ("untimed segment", "a word with no time"),
    ],
)
def test_a_span_that_cannot_be_placed_fails_its_item_and_never_returns_unmasked_audio(case: str, reason: str) -> None:
    """Each reason a touched word has no place in the audio is a content fault with no output, naming no text."""
    transcript, spans, text = fx.unplaceable(case)
    error = fx.refused(fx.audio(), transcript, spans, text, pad_s=0.0)
    assert isinstance(error, ContentFault) and reason in str(error), error
    assert fx.SECRET not in str(error)


@pytest.mark.logic
def test_a_span_over_several_words_masks_the_pauses_between_them() -> None:
    """Words "Alice" [300, 400) and "Smith" [450, 500) under one span are masked from 300 to 500, the pause too."""
    transcript = fx.words(WORDS, times={"Smith": (450 * MS, 500 * MS)})
    out, masked = fx.redact(fx.audio(), transcript, [fx.over(WORDS, "Alice Smith", "NAME")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(300, 500))
    assert _rows(masked) == [(300 * MS, 500 * MS, "NAME")]


@pytest.mark.logic
def test_masks_that_share_a_sample_are_one_row() -> None:
    """Words 100 ns apart do not touch in ns but round out to share sample 200 at 1 kHz: one row, one tone."""
    times = {"name": (100 * MS, 200 * MS + 100), "is": (200 * MS + 200, 300 * MS)}
    spans = [fx.over(WORDS, "name", "A"), fx.over(WORDS, "is", "B")]
    out, masked = fx.redact(fx.audio(), fx.words(WORDS, times=times), spans, pad_s=0.0, fill="bleep", bleep_hz=100.0)
    assert _rows(masked) == [(100 * MS, 300 * MS, "A+B")]
    t = numpy.arange(200, dtype=numpy.float32) / 1000.0
    peak = numpy.abs(fx.samples(fx.audio())[:, 100:300]).max()
    assert numpy.allclose(fx.samples(out)[0, 100:300], peak * numpy.sin(2.0 * numpy.pi * 100.0 * t), atol=1e-6)


@pytest.mark.logic
def test_the_reported_interval_covers_every_masked_sample_at_a_rate_not_dividing_a_second() -> None:
    """At 44.1 kHz a sample is not whole ns: the interval covers the first masked sample and the last, fully."""
    rate = 44_100.0
    audio = fx.audio(frames=20_000, rate=rate)
    transcript = fx.words("a b", times={"a": (10_000_001, 90_000_003)}, frames=20_000, rate=rate)
    out, masked = fx.redact(audio, transcript, [fx.over("a b", "a", "L")], pad_s=0.0)
    zero = _zeroed(fx.samples(out))
    [(start, end, _)] = _rows(masked)
    assert Fraction(start) <= Fraction(int(zero[0])) * 10**9 / Fraction(rate)
    assert Fraction(end) >= Fraction(int(zero[-1]) + 1) * 10**9 / Fraction(rate)
    assert zero.tolist() == list(range(int(zero[0]), int(zero[-1]) + 1))


@pytest.mark.logic
def test_a_word_the_spans_do_not_touch_may_be_unplaceable() -> None:
    """An untimed word elsewhere in the text is not a reason to refuse a span on a timed one."""
    audio = fx.audio()
    transcript = fx.words(WORDS, times={"today": None})
    out, masked = fx.redact(audio, transcript, [fx.over(WORDS, "Alice", "NAME")], pad_s=0.0)
    assert _rows(masked) == [(300 * MS, 400 * MS, "NAME")]
    assert _zeroed(fx.samples(out)).tolist() == list(range(300, 400))


@pytest.mark.logic
def test_an_item_that_fails_leaves_the_others_of_its_batch_as_they_would_be() -> None:
    """Items are redacted alone: one with an unplaceable span fails, the item beside it is masked."""
    audio = fx.audio()
    good = fx.item("good", audio, fx.words(WORDS), [fx.over(WORDS, "Alice", "N")])
    transcript, spans, text = fx.unplaceable("untimed word")
    bad = fx.item("bad", audio, transcript, spans, text)
    first, second = mask.handle(None, [bad, good], {"pad_s": 0.0, "fill": "silence", "backend_params": {}})
    assert isinstance(first["error"], ContentFault) and "outputs" not in first
    alone = mask.handle(None, [good], {"pad_s": 0.0, "fill": "silence", "backend_params": {}})[0]
    assert fx.same(second, alone)


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """The two 1.x members of C-12 are ported; `padding_ms` and `fill` had no default and `bleep_hz` was None."""
    group = next(g for g in load_inventory(MEMBERS).groups if g.id == "C-12")
    members = {m.name: m for m in group.members}
    assert sorted(members) == ["apply_redactions", "plan_redactions"]
    assert all(m.task == "audio.redact" and m.status == "ported" and m.owner == "29a" for m in members.values())
    assert members["apply_redactions"].former_defaults == {"bleep_hz": "None"}
    assert members["plan_redactions"].former_defaults == {}
    fields = mask.RedactParams.model_fields
    assert fields["pad_s"].is_required() and fields["fill"].is_required() and fields["bleep_hz"].default is None


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.redact::", "audio.redact/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()


def _covers(transcript: Transcript, text: str, part: str, wanted: range) -> None:
    """Check the span over the last `part` of `text` masks the samples `wanted` at least, or is refused."""
    at = text.rindex(part)
    out = fx.attempt(fx.audio(), transcript, [fx.chars(text, at, at + len(part), "N")], pad_s=0.0)
    assert out is None or set(wanted) <= set(_zeroed(fx.samples(out)).tolist())


@pytest.mark.logic
def test_a_word_that_misses_its_token_never_takes_a_later_token_of_the_same_text() -> None:
    """Text "Smith's dog met Smith" with words "Smith dog met Smith": the last name is masked at 300-400 ms."""
    text = "Smith's dog met Smith"
    transcript = fx.words(text, words=["Smith", "dog", "met", "Smith"])
    _covers(transcript, text, "Smith", range(300, 400))
    out, _ = fx.redact(fx.audio(), transcript, [fx.chars(text, 0, 7, "N")], pad_s=0.0)
    assert set(range(0, 100)) <= set(_zeroed(fx.samples(out)).tolist())


@pytest.mark.logic
def test_a_word_in_another_case_is_placed_in_order() -> None:
    """Text "Bob told bob" with words "bob told bob": the span over the last name masks 200 to 300 ms only."""
    text = "Bob told bob"
    last = text.rindex("bob")
    transcript = fx.words(text, words=["bob", "told", "bob"])
    out, _ = fx.redact(fx.audio(), transcript, [fx.chars(text, last, last + 3, "N")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(200, 300))


@pytest.mark.logic
def test_a_possessive_is_placed_by_its_segment() -> None:
    """The text has "Smith's" where the words have "Smith": the extra letter is masked with the segment."""
    text = "Smith's car"
    transcript = fx.words(text, words=["Smith", "car"])
    out, _ = fx.redact(fx.audio(), transcript, [fx.chars(text, 0, 7, "N")], pad_s=0.0)
    assert set(range(0, 100)) <= set(_zeroed(fx.samples(out)).tolist())
    out, _ = fx.redact(fx.audio(), transcript, [fx.chars(text, 6, 7, "N")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(0, 2000))


@pytest.mark.logic
@pytest.mark.parametrize(
    ("text", "words", "part", "want"),
    [
        ("Call O'Brien now", ["Call", "O", "Brien", "now"], "Brien", (200, 300)),
        ("the U.S. now", ["the", "US", "now"], "U.S.", (100, 200)),
        ("Dr SMITH, please", ["dr", "smith", "please"], "SMITH", (100, 200)),
        ("Call Ｓｍｉｔｈ now", ["Call", "Smith", "now"], "Ｓｍｉｔｈ", (100, 200)),
    ],
)
def test_spelling_that_differs_in_case_and_punctuation_is_placed_word_by_word(
    text: str, words: list[str], part: str, want: tuple[int, int]
) -> None:
    """Case, apostrophes and full stops do not change what is said: each word owns its own letters."""
    out, _ = fx.redact(fx.audio(), fx.words(text, words=words), [fx.over(text, part, "N")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(*want))


@pytest.mark.logic
def test_a_script_without_spaces_is_placed_by_character() -> None:
    """A Chinese name in a text with no spaces and one word per character: the span over two characters masks theirs."""
    text = "我叫张三"
    transcript = fx.words(text, words=list(text))
    out, _ = fx.redact(fx.audio(), transcript, [fx.over(text, "张三", "N")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(200, 400))


@pytest.mark.logic
def test_words_whose_times_go_backwards_refuse_the_item() -> None:
    """Words in stream order must not start earlier than the word before; the item is refused."""
    text = "one two three"
    transcript = fx.timed_segment(text, [("one", 200, 300), ("two", 100, 200), ("three", 300, 400)])
    error = fx.refused(fx.audio(), transcript, [fx.over(text, "three", "N")], pad_s=0.0)
    assert isinstance(error, ContentFault) and "time order" in str(error)


@pytest.mark.logic
def test_a_replaced_word_is_refused_not_placed_by_the_segment() -> None:
    """Text "3" against the word "three" is a different content, not a spelling: refused."""
    text = "call 3 times"
    error = fx.refused(
        fx.audio(), fx.words(text, words=["call", "three", "times"]), [fx.over(text, "3", "N")], pad_s=0.0
    )
    assert isinstance(error, ContentFault) and "no word of the transcript matches" in str(error)


_STEMS = ["bob", "smith", "amy", "x", "ab"]


@pytest.mark.logic
@given(
    stems=st.lists(st.sampled_from(_STEMS), min_size=2, max_size=7),
    ops=st.lists(st.sampled_from(["keep", "upper", "drop", "split", "swap", "comma"]), min_size=7, max_size=7),
    hull=st.booleans(),
)
@settings(max_examples=120, deadline=None)
def test_whatever_the_words_do_every_span_is_masked_at_its_true_time_or_refused(
    stems: list[str], ops: list[str], hull: bool
) -> None:
    """Words that change case, split, drop, swap or gain punctuation never move a mask off its word."""
    text = " ".join(stems)
    emitted: list[tuple[str, int, int]] = []
    for i, (stem, op) in enumerate(zip(stems, ops, strict=False)):
        a, b = i * 100, (i + 1) * 100
        if op == "drop":
            continue
        if op == "split" and len(stem) > 1:
            emitted += [(stem[:1], a, b), (stem[1:], a, b)]
        elif op == "swap" and emitted:
            emitted.insert(len(emitted) - 1, (stem, a, b))
        else:
            emitted.append((stem.upper() if op == "upper" else stem + ("," if op == "comma" else ""), a, b))
    if not emitted:
        return
    whole = (min(a for _, a, _ in emitted), max(b for _, _, b in emitted)) if hull else (0, len(stems) * 100)
    transcript = fx.timed_segment(text, emitted, whole_ms=whole)
    audio = fx.audio(frames=len(stems) * 100 + 100)
    at = 0
    for i, stem in enumerate(stems):
        spans = [fx.chars(text, at, at + len(stem), "N")]
        out = fx.attempt(audio, transcript, spans, pad_s=0.0)
        if out is not None:
            assert set(range(i * 100, (i + 1) * 100)) <= set(_zeroed(fx.samples(out)).tolist()), (text, emitted, i)
        at += len(stem) + 1


@pytest.mark.logic
def test_a_spelling_difference_in_an_untimed_segment_is_refused() -> None:
    """With no span for the segment there is nowhere to place "Smith's" coarsely: the item is refused."""
    text = "Smith's car"
    transcript = fx.words(text, words=["Smith", "car"], segment_timed=False)
    error = fx.refused(fx.audio(), transcript, [fx.chars(text, 0, 7, "N")], pad_s=0.0)
    assert isinstance(error, ContentFault) and "no time" in str(error)


@pytest.mark.logic
def test_a_word_the_producer_left_out_of_a_segment_span_is_still_masked() -> None:
    """Text "call me Smith", words call and me, the segment span the hull of those: "Smith" at 700+ ms is masked."""
    text = "call me Smith"
    transcript = fx.timed_segment(text, [("call", 100, 400), ("me", 500, 700)], whole_ms=(100, 700))
    out, _ = fx.redact(fx.audio(), transcript, [fx.over(text, "Smith", "N")], pad_s=0.0)
    assert set(range(700, 1100)) <= set(_zeroed(fx.samples(out)).tolist())


@pytest.mark.logic
def test_a_qwen_asr_segment_with_a_collapsed_word_masks_the_word_and_keeps_the_note() -> None:
    """The real producer at segment level: "Smith", collapsed by the aligner, is masked and reported."""
    decoded = qwen_asr.Decoded("call me Smith", [("call", 0.1, 0.4), ("me", 1.2, 1.2), ("Smith", 1.2, 1.2)])
    wire, left = qwen_asr.transcript(decoded, "segment", fx.CLOCK, 32_000, 80_000_000)
    transcript = from_wire_form(wire)
    assert isinstance(transcript, Transcript) and left
    text = "call me Smith"
    out, _ = fx.redact(fx.audio(frames=32_000, rate=16_000.0), transcript, [fx.over(text, "Smith", "N")], pad_s=0.0)
    assert set(range(19_200, 32_000)) <= set(_zeroed(fx.samples(out)).tolist())


@pytest.mark.logic
def test_a_segment_without_words_is_masked_over_the_whole_recording_when_there_are_several() -> None:
    """Segments at 100-300 and 600-800 ms with no words: a span in either masks 0 to the end of the audio."""
    text = "one two three four"
    transcript = fx.segments(("one two", 100, 300), ("three four", 600, 800))
    for part in ("one", "three"):
        out, _ = fx.redact(fx.audio(), transcript, [fx.over(text, part, "N")], pad_s=0.0)
        assert _zeroed(fx.samples(out)).tolist() == list(range(0, 2000))


@pytest.mark.logic
def test_a_word_dropped_from_a_segment_that_overlaps_the_one_before_is_still_masked() -> None:
    """Dropped "Smith", spoken at 1200-1400 ms under the segment before, lies outside its hull span 1500-1800 ms."""
    transcript = fx.segmented(
        [
            ("well I think so", (0, 2000), []),
            ("Smith said yes", (1500, 1800), [("said", 1500, 1650), ("yes", 1650, 1800)]),
        ]
    )
    text = "well I think so Smith said yes"
    out, _ = fx.redact(fx.audio(frames=3000), transcript, [fx.over(text, "Smith", "N")], pad_s=0.0)
    assert set(range(1200, 1400)) <= set(_zeroed(fx.samples(out)).tolist())


@pytest.mark.logic
def test_a_hull_extent_does_not_bound_a_dropped_word() -> None:
    """The segment span and the extent both are the hull of "call me": "Smith" at 750-1100 ms is still masked."""
    text = "call me Smith"
    transcript = fx.segmented([(text, (100, 700), [("call", 100, 400), ("me", 500, 700)])], extent_ms=(100, 700))
    out, _ = fx.redact(fx.audio(frames=2000), transcript, [fx.over(text, "Smith", "N")], pad_s=0.0)
    assert set(range(750, 1100)) <= set(_zeroed(fx.samples(out)).tolist())


_LAYOUT = st.lists(
    st.tuples(
        st.lists(st.sampled_from(_STEMS), min_size=2, max_size=4),
        st.lists(st.sampled_from(["keep", "upper", "drop", "comma"]), min_size=4, max_size=4),
        st.integers(0, 600),
        st.booleans(),
        st.booleans(),
    ),
    min_size=1,
    max_size=3,
)


@pytest.mark.logic
@given(layout=_LAYOUT)
@settings(max_examples=150, deadline=None)
def test_overlapping_segments_never_move_a_mask_off_its_word(
    layout: list[tuple[list[str], list[str], int, bool, bool]],
) -> None:
    """Segments overlapping or nested, with dropped, recased or no words and hull spans, leak nothing."""
    parts, words_at, start, texts = [], [], 0, []
    for stems, ops, back, wants_hull, wordless in layout:
        hull = wants_hull
        start = max(0, start - back)
        entries, truth = [], []
        for j, (stem, op) in enumerate(zip(stems, ops, strict=False)):
            a = start + j * 100
            truth.append((a, a + 100))
            if op != "drop" and not wordless:
                entries.append((stem.upper() if op == "upper" else stem + ("," if op == "comma" else ""), a, a + 100))
        if not entries and not wordless:
            return
        if hull:
            first, last = (
                (min(a for _, a, _ in entries), max(b for _, _, b in entries))
                if entries
                else (start + 100, start + 200)
            )
        else:
            first, last = start, start + len(stems) * 100
        parts.append((" ".join(stems), (first, last), entries))
        words_at.append((stems, truth))
        texts.append(" ".join(stems))
        start += len(stems) * 100
    transcript = fx.segmented(parts)
    audio = fx.audio(frames=3000)
    text = " ".join(texts)
    at = 0
    for stems, truth in words_at:
        for stem, (a, b) in zip(stems, truth, strict=True):
            out = fx.attempt(audio, transcript, [fx.chars(text, at, at + len(stem), "N")], pad_s=0.0)
            if out is not None:
                assert set(range(a, b)) <= set(_zeroed(fx.samples(out)).tolist()), (layout, a)
            at += len(stem) + 1


@pytest.mark.logic
def test_a_word_dropped_from_a_third_segment_under_a_long_first_one_is_still_masked() -> None:
    """A spans 0-2000 ms, B and C hull-span 1500-1800 and 1900-2200 ms; C's dropped first word is at 1300-1400 ms."""
    transcript = fx.segmented(
        [
            ("well I think so", (0, 2000), []),
            ("one said yes", (1500, 1800), [("said", 1500, 1650), ("yes", 1650, 1800)]),
            ("Smith said no", (1900, 2200), [("said", 1900, 2050), ("no", 2050, 2200)]),
        ]
    )
    text = "well I think so one said yes Smith said no"
    out, _ = fx.redact(fx.audio(frames=3000), transcript, [fx.over(text, "Smith", "N")], pad_s=0.0)
    assert set(range(1300, 1400)) <= set(_zeroed(fx.samples(out)).tolist())


@pytest.mark.logic
def test_a_dropped_first_word_spoken_over_the_end_of_the_segment_before_is_still_masked() -> None:
    """B's hull starts at 600 ms but its dropped "Smith" is spoken at 400-500 ms, under the end of A (0-500 ms)."""
    transcript = fx.segmented(
        [
            ("one two", (0, 500), [("one", 0, 250), ("two", 250, 500)]),
            ("Smith said yes", (600, 900), [("said", 600, 750), ("yes", 750, 900)]),
        ]
    )
    text = "one two Smith said yes"
    out, _ = fx.redact(fx.audio(), transcript, [fx.over(text, "Smith", "N")], pad_s=0.0)
    assert set(range(400, 500)) <= set(_zeroed(fx.samples(out)).tolist())


@pytest.mark.logic
def test_a_word_dropped_under_a_neighbour_whose_hull_hides_the_overlap_is_still_masked() -> None:
    """A's dropped "x" is spoken at 200-300 ms, under B, whose hull 199-299 ms is apart from A's 0-100 ms."""
    transcript = fx.segmented(
        [
            ("amy bob x", (0, 100), [("amy,", 0, 100)]),
            ("amy bob x", (199, 299), [("amy,", 199, 299)]),
        ]
    )
    text = "amy bob x amy bob x"
    out, _ = fx.redact(fx.audio(frames=3000), transcript, [fx.chars(text, 8, 9, "N")], pad_s=0.0)
    assert set(range(200, 300)) <= set(_zeroed(fx.samples(out)).tolist())


@pytest.mark.logic
def test_wordless_segments_that_overlap_mask_the_whole_recording() -> None:
    """Segments at 100-500 and 400-800 ms overlap, a third is at 1200-1400: a span in the first masks all."""
    text = "one two three four five"
    transcript = fx.segments(("one two", 100, 500), ("three four", 400, 800), ("five", 1200, 1400))
    for part in ("one", "three"):
        out, _ = fx.redact(fx.audio(), transcript, [fx.over(text, part, "N")], pad_s=0.0)
        assert _zeroed(fx.samples(out)).tolist() == list(range(0, 2000))


@pytest.mark.logic
def test_a_word_spoken_in_a_wordless_segment_whose_hull_hides_a_nested_neighbour_is_still_masked() -> None:
    """B has no words, hull 1000-1500 ms; its "Smith" at 2600-2900 ms is past C (2000-2500 ms) nested in its turn."""
    transcript = fx.segmented(
        [
            ("hello", (0, 400), [("hello", 0, 400)]),
            ("so I told Smith", (1000, 1500), []),
            ("yeah", (2000, 2500), [("yeah", 2000, 2500)]),
        ]
    )
    text = "hello so I told Smith yeah"
    out, _ = fx.redact(fx.audio(frames=3000), transcript, [fx.over(text, "Smith", "N")], pad_s=0.0)
    assert set(range(2600, 2900)) <= set(_zeroed(fx.samples(out)).tolist())


@pytest.mark.logic
def test_a_word_spoken_in_a_wordless_segment_past_two_nested_neighbours_is_still_masked() -> None:
    """The same with a fourth segment D (2600-2700 ms) also nested: "Smith" at 3100-3300 ms is masked."""
    transcript = fx.segmented(
        [
            ("hello", (0, 400), [("hello", 0, 400)]),
            ("so I told Smith", (1000, 1500), []),
            ("yeah", (2000, 2500), [("yeah", 2000, 2500)]),
            ("okay", (2600, 2700), [("okay", 2600, 2700)]),
        ]
    )
    text = "hello so I told Smith yeah okay"
    out, _ = fx.redact(fx.audio(frames=4000), transcript, [fx.over(text, "Smith", "N")], pad_s=0.0)
    assert set(range(3100, 3300)) <= set(_zeroed(fx.samples(out)).tolist())
