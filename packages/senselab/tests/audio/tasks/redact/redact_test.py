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
@pytest.mark.parametrize(("pad_s", "first", "stop"), [(0.0, 600, 900), (0.05, 550, 950)])
def test_a_segment_without_words_is_masked_over_its_own_span_and_padding(pad_s: float, first: int, stop: int) -> None:
    """A segment timed as a whole, with no words, is masked over its span, grown by `pad_s`, and nothing more."""
    audio = fx.audio()
    out, masked = fx.redact(
        audio,
        fx.segments(("first part", 100, 600), ("second part", 600, 900)),
        [fx.over("first part second part", "second", "X")],
        pad_s=pad_s,
    )
    assert _zeroed(fx.samples(out)).tolist() == list(range(first, stop))
    assert _rows(masked) == [(first * MS, stop * MS, "X")]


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
@settings(max_examples=40)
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
        ("other text", "another text"),
        ("beyond the audio", "a word outside the audio"),
        ("no duration", "a word with no duration"),
        ("untimed segment", "no time"),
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
    transcript, spans, text = fx.unplaceable("untimed segment")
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


@pytest.mark.logic
def test_a_word_that_misses_its_token_never_takes_a_later_token_of_the_same_text() -> None:
    """Text "Smith's dog met Smith" with words "Smith dog met Smith": either name masks the segment, 0-400 ms."""
    text = "Smith's dog met Smith"
    transcript = fx.words(text, words=["Smith", "dog", "met", "Smith"])
    for first, last in ((0, 7), (text.rindex("Smith"), len(text))):
        out, _ = fx.redact(fx.audio(), transcript, [fx.chars(text, first, last, "N")], pad_s=0.0)
        assert _zeroed(fx.samples(out)).tolist() == list(range(0, 400))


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
    """The text has "Smith's" where the words have "Smith": the segment, 0-200 ms, is masked."""
    text = "Smith's car"
    transcript = fx.words(text, words=["Smith", "car"])
    out, _ = fx.redact(fx.audio(), transcript, [fx.chars(text, 0, 7, "N")], pad_s=0.0)
    assert set(range(0, 100)) <= set(_zeroed(fx.samples(out)).tolist())
    out, _ = fx.redact(fx.audio(), transcript, [fx.chars(text, 6, 7, "N")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(0, 200))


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
def test_a_replaced_word_is_masked_over_its_segment() -> None:
    """Text "3" against the word "three": the words do not spell the text, so the segment, 0-300 ms, is masked."""
    text = "call 3 times"
    out, masked = fx.redact(
        fx.audio(), fx.words(text, words=["call", "three", "times"]), [fx.over(text, "3", "N")], pad_s=0.0
    )
    assert _zeroed(fx.samples(out)).tolist() == list(range(0, 300))
    assert _rows(masked) == [(0, 300 * MS, "N")]


@pytest.mark.logic
def test_an_untimed_word_in_a_timed_segment_is_masked_over_the_segment() -> None:
    """The name has no time of its own; its segment spans 0-500 ms, and that is what a span over it masks."""
    text = f"my name is {fx.SECRET} today"
    transcript = fx.words(text, times={fx.SECRET: None})
    out, masked = fx.redact(fx.audio(), transcript, [fx.over(text, fx.SECRET, "N")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(0, 500))
    assert _rows(masked) == [(0, 500 * MS, "N")]


SEVEN = "we met Ann Smith near the lake"


@pytest.mark.logic
@pytest.mark.parametrize(
    ("within", "name", "first", "stop"),
    [(None, "Smith", 0, 700), (1, "Smith", 200, 500), (2, "Smith", 100, 600), (9, "Smith", 0, 700), (2, "we", 0, 300)],
)
def test_untimed_within_masks_an_untimed_word_from_so_many_timed_words_before_to_as_many_after(
    within: int | None, name: str, first: int, stop: int
) -> None:
    """Seven words of 100 ms: the mask runs over that many timed words on each side, or to the segment's edge."""
    transcript = fx.words(SEVEN, times={name: None})
    whole = fx.words(SEVEN).segments[0].model_copy(update={"children": transcript.segments[0].children})
    transcript = transcript.model_copy(update={"segments": (whole,)})
    out, masked = fx.redact(fx.audio(), transcript, [fx.over(SEVEN, name, "N")], pad_s=0.0, untimed_within=within)
    assert _zeroed(fx.samples(out)).tolist() == list(range(first, stop))
    assert _rows(masked) == [(first * MS, stop * MS, "N")]


@pytest.mark.logic
def test_untimed_within_counts_timed_words_only_and_leaves_a_timed_word_alone() -> None:
    """With "near" untimed too, one timed word after "Smith" is "the"; a word with a time is masked at its own."""
    transcript = fx.words(SEVEN, times={"Smith": None, "near": None})
    for name, rows in (("Smith", [(200 * MS, 600 * MS, "N")]), ("Ann", [(200 * MS, 300 * MS, "N")])):
        _, masked = fx.redact(fx.audio(), transcript, [fx.over(SEVEN, name, "N")], pad_s=0.0, untimed_within=1)
        assert _rows(masked) == rows


@pytest.mark.logic
def test_untimed_within_masks_the_segment_when_its_words_do_not_spell_it_or_the_words_beside_have_no_duration() -> None:
    """What cannot be narrowed safely is masked over the segment."""
    spans = [fx.over(SEVEN, "Smith", "N")]
    other = fx.words(SEVEN, words=["we", "met", "Ann", "Smyth", "near", "the", "lake"])
    point = (300 * MS, 300 * MS)
    empty = fx.words(SEVEN, times={"Ann": point, "Smith": None, "near": point})
    for transcript in (other, empty):
        _, masked = fx.redact(fx.audio(), transcript, spans, pad_s=0.0, untimed_within=1)
        assert _rows(masked) == [(0, 700 * MS, "N")]


@pytest.mark.logic
def test_untimed_within_is_one_word_or_more() -> None:
    """None is the whole segment, and 0 is refused."""
    ok = {"pad_s": 0.1, "fill": "silence"}
    assert mask.RedactParams.model_validate(ok).untimed_within is None
    with pytest.raises(ValidationError):
        mask.RedactParams.model_validate({**ok, "untimed_within": 0})


@pytest.mark.logic
def test_a_spelling_difference_in_an_untimed_segment_is_refused() -> None:
    """With no span for the segment there is nowhere to place "Smith's": the item is refused."""
    text = "Smith's car"
    transcript = fx.words(text, words=["Smith", "car"], segment_timed=False)
    error = fx.refused(fx.audio(), transcript, [fx.chars(text, 0, 7, "N")], pad_s=0.0)
    assert isinstance(error, ContentFault) and "no time" in str(error)


@pytest.mark.logic
def test_a_segment_masked_whole_covers_the_times_of_its_words_beyond_its_span() -> None:
    """Segment spanned 100-700 ms whose words do not spell its text, one word timed 800-900 ms: 100-900 ms is masked."""
    text = "call me Smith"
    transcript = fx.segmented([(text, (100, 700), [("call", 100, 400), ("me", 800, 900)])])
    out, masked = fx.redact(fx.audio(), transcript, [fx.over(text, "Smith", "N")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(100, 900))
    assert _rows(masked) == [(100 * MS, 900 * MS, "N")]


@pytest.mark.logic
def test_an_untimed_word_is_masked_over_its_segment_joined_with_its_words() -> None:
    """Words spell the text; "Smith" has no time, "call" lies 0-100 ms before the segment's span 200-500 ms."""
    text = "call me Smith"
    transcript = fx.segmented([(text, (200, 500), [("call", 0, 100), ("me", 200, 300), ("Smith", None, None)])])
    out, _ = fx.redact(fx.audio(), transcript, [fx.over(text, "Smith", "N")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(0, 500))


@pytest.mark.logic
def test_mismatched_words_mask_their_segment_and_not_the_recording() -> None:
    """Text "call me Smith", words call and me, spanned 100-700 ms: the span over Smith masks 100-700 ms only.

    The other segment, whose words match, is still masked word by word.
    """
    transcript = fx.segmented(
        [
            ("call me Smith", (100, 700), [("call", 100, 400), ("me", 500, 700)]),
            ("hello there", (1000, 1400), [("hello", 1000, 1200), ("there", 1200, 1400)]),
        ]
    )
    text = "call me Smith hello there"
    out, masked = fx.redact(fx.audio(), transcript, [fx.over(text, "Smith", "N")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(100, 700))
    assert _rows(masked) == [(100 * MS, 700 * MS, "N")]
    out, _ = fx.redact(fx.audio(), transcript, [fx.over(text, "there", "N")], pad_s=0.0)
    assert _zeroed(fx.samples(out)).tolist() == list(range(1200, 1400))


@pytest.mark.logic
def test_a_qwen_asr_segment_with_a_collapsed_word_masks_the_word_and_keeps_the_note() -> None:
    """The real producer at segment level spans the decode: "Smith", collapsed by the aligner, is masked."""
    decoded = qwen_asr.Decoded("call me Smith", [("call", 0.1, 0.4), ("me", 1.2, 1.2), ("Smith", 1.2, 1.2)])
    wire, left = qwen_asr.transcript(decoded, "segment", fx.CLOCK, 32_000, 80_000_000)
    transcript = from_wire_form(wire)
    assert isinstance(transcript, Transcript) and left
    text = "call me Smith"
    out, _ = fx.redact(fx.audio(frames=32_000, rate=16_000.0), transcript, [fx.over(text, "Smith", "N")], pad_s=0.0)
    assert set(range(19_200, 32_000)) <= set(_zeroed(fx.samples(out)).tolist())


@pytest.mark.logic
def test_segments_without_words_are_each_masked_over_their_own_span() -> None:
    """Segments at 100-300 and 600-800 ms with no words: a span in either masks that segment alone."""
    text = "one two three four"
    transcript = fx.segments(("one two", 100, 300), ("three four", 600, 800))
    for part, want in (("one", range(100, 300)), ("three", range(600, 800))):
        out, _ = fx.redact(fx.audio(), transcript, [fx.over(text, part, "N")], pad_s=0.0)
        assert _zeroed(fx.samples(out)).tolist() == list(want)


NEIGHBOR_CASES: dict[str, tuple[Any, str, int, tuple[int, int]]] = {
    "from the word before to the word after": (
        [("hello Alice today", (0, 700), [("hello", 0, 100), ("Alice", 300, 400), ("today", 600, 700)])],
        "Alice",
        0,
        (100, 600),
    ),
    "words that touch, only the word": (
        [("hello Alice today", (200, 500), [("hello", 200, 300), ("Alice", 300, 400), ("today", 400, 500)])],
        "Alice",
        0,
        (300, 400),
    ),
    "a long silence is masked, and widened by pad_s": (
        [("hello Alice today", (0, 1900), [("hello", 0, 100), ("Alice", 200, 300), ("today", 1800, 1900)])],
        "Alice",
        50,
        (50, 1850),
    ),
    "the first word, from the start": (
        [("Alice today", (300, 700), [("Alice", 300, 400), ("today", 600, 700)])],
        "Alice",
        0,
        (0, 600),
    ),
    "the last word, to the end": (
        [("hello Alice", (0, 400), [("hello", 0, 100), ("Alice", 300, 400)])],
        "Alice",
        0,
        (100, 2000),
    ),
    "the only word, the whole recording": ([("Alice", (300, 400), [("Alice", 300, 400)])], "Alice", 0, (0, 2000)),
    "in time, not in the order of the text": (
        [
            ("Alice", (300, 400), [("Alice", 300, 400)]),
            ("hey", (200, 350), [("hey", 200, 350)]),
            ("hello there", (0, 600), [("hello", 0, 100), ("there", 500, 600)]),
        ],
        "Alice",
        0,
        (100, 500),
    ),
    "an overlapping word before, and none earlier, to the start": (
        [("hey Alice there", (250, 600), [("hey", 250, 350), ("Alice", 300, 400), ("there", 500, 600)])],
        "Alice",
        100,
        (0, 600),
    ),
    "an overlapping word after, and none later, to the end": (
        [("hello Alice hey", (0, 450), [("hello", 0, 100), ("Alice", 300, 400), ("hey", 350, 450)])],
        "Alice",
        100,
        (0, 2000),
    ),
    "a word inside the masked word": (
        [
            ("hello Alice today", (0, 700), [("hello", 0, 100), ("Alice", 300, 400), ("today", 600, 700)]),
            ("ja", (330, 360), [("ja", 330, 360)]),
        ],
        "Alice",
        0,
        (100, 600),
    ),
    "a word of the same times": (
        [
            ("hello Alice today", (0, 700), [("hello", 0, 100), ("Alice", 300, 400), ("today", 600, 700)]),
            ("Bobby", (300, 400), [("Bobby", 300, 400)]),
        ],
        "Alice",
        0,
        (100, 600),
    ),
    "words without a time": (
        [
            (
                "a b Alice c d",
                (0, 900),
                [("a", 0, 100), ("b", None, None), ("Alice", 300, 400), ("c", None, None), ("d", 800, 900)],
            )
        ],
        "Alice",
        0,
        (100, 800),
    ),
    "words without a duration": (
        [
            (
                "a b Alice c d",
                (0, 900),
                [("a", 0, 100), ("b", 300, 300), ("Alice", 300, 400), ("c", 400, 400), ("d", 800, 900)],
            )
        ],
        "Alice",
        0,
        (100, 800),
    ),
    "a word without a letter": (
        [
            (
                "hello Alice, today",
                (0, 700),
                [("hello", 0, 100), ("Alice", 300, 400), (",", 400, 420), ("today", 600, 700)],
            )
        ],
        "Alice",
        0,
        (100, 600),
    ),
    "a segment without words": (
        [
            ("hello Alice", (0, 400), [("hello", 0, 100), ("Alice", 300, 400)]),
            ("well then", (400, 800), []),
            ("today", (900, 1000), [("today", 900, 1000)]),
        ],
        "Alice",
        0,
        (100, 900),
    ),
    "a span over a word and a segment without words": (
        [
            ("hello Alice", (0, 400), [("hello", 0, 100), ("Alice", 300, 400)]),
            ("Smith", (500, 800), []),
            ("today", (900, 1000), [("today", 900, 1000)]),
        ],
        "Alice Smith",
        0,
        (100, 900),
    ),
    "a word its segment spells differently": (
        [
            ("hello", (0, 100), [("hello", 0, 100)]),
            ("Alice", (300, 400), [("Alys", 320, 380)]),
            ("today", (600, 700), [("today", 600, 700)]),
        ],
        "Alice",
        0,
        (100, 600),
    ),
    "a span over several words": (
        [
            (
                "a Alice Smith b",
                (0, 700),
                [("a", 0, 100), ("Alice", 300, 400), ("Smith", 450, 500), ("b", 600, 700)],
            )
        ],
        "Alice Smith",
        0,
        (100, 600),
    ),
}


@pytest.mark.logic
@pytest.mark.parametrize("case", NEIGHBOR_CASES)
def test_expand_to_neighbors_masks_from_the_word_before_to_the_word_after(case: str) -> None:
    """Every sample from the one bound to the other is silent, no other is, and the interval says the same."""
    parts, name, pad_ms, (first, stop) = NEIGHBOR_CASES[case]
    transcript = fx.segmented(parts)
    spans = [fx.over(fx.joined(transcript), name, "NAME")]
    out, masked = fx.redact(fx.audio(), transcript, spans, pad_s=pad_ms / 1000, expand_to_neighbors=True)
    assert _zeroed(fx.samples(out)).tolist() == list(range(first, stop))
    assert _rows(masked) == [(first * MS, stop * MS, "NAME")]


@pytest.mark.logic
def test_expand_to_neighbors_is_off_unless_asked_for() -> None:
    """Without the option, and with it False, only the word and `pad_s` are masked."""
    transcript = fx.words(WORDS, times={"Smith": (900 * MS, 1000 * MS), "today": (1100 * MS, 1200 * MS)})
    spans = [fx.over(WORDS, "Alice", "NAME")]
    for off in ({}, {"expand_to_neighbors": False}):
        _, masked = fx.redact(fx.audio(), transcript, spans, pad_s=0.05, **off)
        assert _rows(masked) == [(250 * MS, 450 * MS, "NAME")]


@pytest.mark.logic
def test_expand_to_neighbors_makes_masked_words_in_a_row_one_mask() -> None:
    """`Alice` and `Smith`, each with its span, are one mask up to `today`: neither ends the other's mask."""
    transcript = fx.words(WORDS, times={"Smith": (450 * MS, 500 * MS), "today": (600 * MS, 700 * MS)})
    spans = [fx.over(WORDS, "Smith", "B"), fx.over(WORDS, "Alice", "A")]
    out, masked = fx.redact(fx.audio(), transcript, spans, expand_to_neighbors=True)
    assert _zeroed(fx.samples(out)).tolist() == list(range(300, 600))
    assert [(a, b, set(label.split("+"))) for a, b, label in _rows(masked)] == [(300 * MS, 600 * MS, {"A", "B"})]


@pytest.mark.logic
def test_expand_to_neighbors_widens_by_the_time_step_the_transcript_declares() -> None:
    """On a 20 ms grid the word before may end, and the word after start, a step into the mask's side."""
    entries = [("hello", 0, 100), ("Alice", 300, 400), ("today", 600, 700)]
    transcript = fx.timed_segment("hello Alice today", entries, step_ns=20 * MS)
    spans = [fx.over("hello Alice today", "Alice", "NAME")]
    _, masked = fx.redact(fx.audio(), transcript, spans, pad_s=0.01, expand_to_neighbors=True)
    assert _rows(masked) == [(70 * MS, 630 * MS, "NAME")]


@pytest.mark.logic
def test_expand_to_neighbors_bleeps_every_channel_and_ends_at_the_last_sample() -> None:
    """A bleep fills the expanded mask in both channels, to the last sample at a rate that divides no second."""
    rate, frames = 11025.0, 22051
    a = fx.audio(frames=frames, rate=rate, channels=2)
    transcript = fx.words("hello Alice", times={"hello": (0, 100 * MS), "Alice": (300 * MS, 400 * MS)})
    spans = [fx.over("hello Alice", "Alice", "NAME")]
    out, _ = fx.redact(a, transcript, spans, fill="bleep", bleep_hz=440.0, expand_to_neighbors=True)
    first = int(0.1 * rate)
    before, after = fx.samples(a), fx.samples(out)
    peak = numpy.abs(before[:, first:]).max()
    tone = peak * numpy.sin(2 * numpy.pi * 440.0 * numpy.arange(frames - first) / rate)
    assert numpy.array_equal(after[:, :first], before[:, :first])
    assert numpy.allclose(after[:, first:], tone, atol=1e-2)


_Entry = tuple[str, int | None, int | None]
_Part = tuple[str, tuple[int, int], list[_Entry]]


@st.composite
def _spoken(draw: st.DrawFn) -> tuple[list[_Part], list[str], list[int]]:
    """Return segments of words that may overlap, the segments' names in order, and the names that are masked.

    A segment has no words, words that spell another text, or words that may lack a time or a letter. The last ones
    may be one word with no duration, which is never masked.
    """
    parts: list[_Part] = []
    names: list[str] = []
    for _ in range(draw(st.integers(1, 4))):
        kind = draw(st.sampled_from(["words", "words", "wordless", "mismatched"]))
        first = at = end = draw(st.integers(0, 900))
        own: list[str] = []
        entries: list[_Entry] = []
        for _ in range(draw(st.integers(1, 4))):
            own.append(f"w{len(names) + len(own)}")
            end = at + draw(st.integers(1, 200))
            timed = kind == "mismatched" or draw(st.sampled_from([True, True, True, False]))
            said = "qq" if kind == "mismatched" and at == first else own[-1]
            entries.append((said, at, end) if timed else (said, None, None))
            if draw(st.booleans()):
                entries.append(("...", end, end + draw(st.integers(0, 30))))
            at += draw(st.integers(0, 250))
        parts.append((" ".join(own), (first, end + draw(st.integers(0, 50))), [] if kind == "wordless" else entries))
        names += own
    chosen = draw(st.lists(st.integers(0, len(names) - 1), min_size=1, max_size=4, unique=True))
    points = draw(st.lists(st.integers(0, 1900), max_size=2))
    parts += [("uh", (at, at), [("uh", at, at)]) for at in points]
    return parts, names, chosen


@pytest.mark.logic
@given(
    spoken=_spoken(),
    reach=st.integers(1, 3),
    pad_ms=st.integers(0, 120),
    step_ms=st.sampled_from([0, 20]),
)
@settings(max_examples=150)
def test_expand_to_neighbors_masks_what_its_words_say_and_never_less_than_without_it(
    spoken: tuple[list[_Part], list[str], list[int]],
    reach: int,
    pad_ms: int,
    step_ms: int,
) -> None:
    """The mask is that of each span grown to the nearest word that is not masked, and holds the mask without it."""
    parts, names, chosen = spoken
    transcript = fx.segmented(parts, step_ns=step_ms * MS or 1)
    text, audio = fx.joined(transcript), fx.audio(channels=2)
    ranges = [(i, min(i + reach, len(names))) for i in chosen]
    spans = [(text.index(names[i]), text.index(names[j - 1]) + len(names[j - 1]), "N") for i, j in ranges]
    hidden = {names[k] for i, j in ranges for k in range(i, j)}
    heard = [(a, b) for _, _, e in parts for w, a, b in e if w not in {*hidden, "...", "uh"} and a is not None and b]
    want: set[int] = set()
    for span in spans:
        own = _rows(fx.redact(audio, fx.segmented(parts), [span])[1])
        low, high = own[0][0] // MS, own[0][1] // MS
        before = max((b for _, b in heard if b <= low), default=0)
        after = min((a for a, _ in heard if a >= high), default=fx.FRAMES)
        want |= set(range(max(0, before - pad_ms - step_ms), min(fx.FRAMES, after + pad_ms + step_ms)))
    plain, _ = fx.redact(audio, transcript, spans, pad_s=pad_ms / 1000)
    out, masked = fx.redact(audio, transcript, spans, pad_s=pad_ms / 1000, expand_to_neighbors=True)
    silent = set(_zeroed(fx.samples(out)).tolist())
    assert silent == want
    assert set(_zeroed(fx.samples(plain)).tolist()) <= silent
    assert {t for a, b, _ in _rows(masked) for t in range(a // MS, b // MS)} == silent


_STEMS = ["bob", "smith", "amy", "x", "ab"]
_KINDS = ["words", "wordless", "mismatched", "untimed word"]
_FRAMES = 4000


def _segment_of(
    stems: list[str], kind: str, start: int, span: tuple[int, int]
) -> tuple[tuple[str, tuple[int, int], list[tuple[str, int | None, int | None]]], list[tuple[int, int]]]:
    """Return a segment of `stems`, words 100 ms each from `start`, spanned `span`, and where each stem is masked.

    A stem the words do not time is masked over the segment's span joined with the times of all its words.
    """
    times = [(start + 100 * j, start + 100 * (j + 1)) for j in range(len(stems))]
    entries: list[tuple[str, int | None, int | None]] = [(s, a, b) for s, (a, b) in zip(stems, times, strict=True)]
    want = list(times)
    if kind == "wordless":
        entries = []
    elif kind == "mismatched":
        entries = [("qq", *times[0]), *entries[1:]]
    elif kind == "untimed word":
        entries[0] = (stems[0], None, None)
    timed = [(a, b) for _, a, b in entries if a is not None and b is not None]
    whole = (min(a for a, _ in [span, *timed]), max(b for _, b in [span, *timed]))
    if kind in ("wordless", "mismatched"):
        want = [whole] * len(stems)
    elif kind == "untimed word":
        want[0] = whole
    return (" ".join(stems), span, entries), want


@pytest.mark.logic
@given(
    layout=st.lists(
        st.tuples(
            st.lists(st.sampled_from(_STEMS), min_size=1, max_size=4),
            st.sampled_from(_KINDS),
            st.integers(0, 300),
            st.integers(0, 200),
            st.integers(1, 600),
        ),
        min_size=1,
        max_size=3,
    ),
    pad_ms=st.integers(0, 50),
)
@settings(max_examples=150)
def test_each_mask_is_its_word_where_the_words_spell_the_text_and_its_segment_span_otherwise(
    layout: list[tuple[list[str], str, int, int, int]], pad_ms: int
) -> None:
    """Whatever span a segment is given, a span over a word masks that word, or that segment's span, plus padding."""
    parts, wanted, start = [], [], 0
    for stems, kind, gap, back, length in layout:
        start += gap
        first = max(0, start - back)
        part, want = _segment_of(stems, kind, start, (first, first + length))
        parts.append(part)
        wanted += list(zip(stems, want, strict=True))
        start += 100 * len(stems)
    transcript = fx.segmented(parts)
    text = " ".join(p[0] for p in parts)
    audio = fx.audio(frames=_FRAMES)
    at = 0
    for stem, (a, b) in wanted:
        out, masked = fx.redact(audio, transcript, [fx.chars(text, at, at + len(stem), "N")], pad_s=pad_ms / 1000)
        low, high = max(0, a - pad_ms), min(_FRAMES, b + pad_ms)
        assert _zeroed(fx.samples(out)).tolist() == list(range(low, high)), (layout, stem)
        assert _rows(masked) == [(low * MS, high * MS, "N")]
        at += len(stem) + 1


LONG = "nine more words that were said much too fast"


def _minute(*loud: tuple[int, int]) -> Audio:
    """Return a minute of faint sound that is loud between the seconds of each pair."""
    x = numpy.full((1, 60 * int(fx.RATE)), 0.001, numpy.float32)
    for start, end in loud:
        x[:, start * int(fx.RATE) : end * int(fx.RATE)] = 0.5
    return fx.audio_of(x)


@pytest.mark.logic
def test_a_name_in_a_segment_too_short_for_its_text_is_masked_to_the_segments_beside_it() -> None:
    """The name was said somewhere between the segments whose times can be right; the others stay as they are."""
    heard = fx.segments(("hello there", 0, 5000), (f"{fx.SECRET} {LONG}", 20_000, 20_100), ("good bye", 30_000, 35_000))
    sound, name = _minute((0, 35)), [fx.over(fx.joined(heard), fx.SECRET, "PERSON")]
    _, narrow = fx.redact(sound, heard, name, pad_s=0.0)
    assert _rows(narrow) == [(20_000 * MS, 20_100 * MS, "PERSON")]
    masked, wide = fx.redact(sound, heard, name, pad_s=0.0, mask_doubtful_times=True)
    assert _rows(wide) == [(5000 * MS, 30_000 * MS, "PERSON+UNRECOGNIZED_SPEECH")]
    assert not fx.samples(masked)[:, 5000:30_000].any() and fx.samples(masked)[:, 30_000:].all()


@pytest.mark.logic
def test_a_name_in_a_segment_out_of_order_is_masked_to_the_edge_when_no_segment_is_beside_it() -> None:
    """The last segment starts before the one before it, so the name can be anywhere after that one."""
    heard = fx.segments(("hello there", 10_000, 15_000), (fx.SECRET, 2000, 4000))
    _, wide = fx.redact(
        _minute((2, 15)), heard, [fx.over(fx.joined(heard), fx.SECRET, "PERSON")], pad_s=0.0, mask_doubtful_times=True
    )
    assert _rows(wide) == [(2000 * MS, 60_000 * MS, "PERSON+UNRECOGNIZED_SPEECH")]


@pytest.mark.logic
def test_speech_in_no_segment_is_masked_though_no_span_names_it() -> None:
    """Nobody searched it for names. Quiet stretches, and all of it without the setting, stay as they are."""
    heard = fx.segments(("hello there", 0, 5000), ("good bye", 30_000, 35_000))
    sound = _minute((0, 5), (12, 35))
    masked, rows = fx.redact(sound, heard, [], pad_s=0.0, mask_doubtful_times=True)
    assert _rows(rows) == [(5000 * MS, 30_000 * MS, "UNRECOGNIZED_SPEECH")]
    assert fx.samples(masked)[:, 35_000:].all()
    assert _rows(fx.redact(sound, heard, [], pad_s=0.0)[1]) == []


@pytest.mark.logic
def test_right_times_give_the_same_mask_with_the_setting() -> None:
    """A transcript with nothing to doubt is masked as without it."""
    heard = fx.segments(("hello there", 0, 5000), (fx.SECRET, 6000, 8000))
    sound, name = _minute((0, 8)), [fx.over(fx.joined(heard), fx.SECRET, "PERSON")]
    assert _rows(fx.redact(sound, heard, name, pad_s=0.1, mask_doubtful_times=True)[1]) == _rows(
        fx.redact(sound, heard, name, pad_s=0.1)[1]
    )
