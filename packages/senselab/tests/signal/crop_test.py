"""`signal.crop`: one element per interval, each its samples, on a clock of its own whose start is the span's."""

import base64
import itertools
import json
from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab.signal.tasks import crop as cr
from senselab.signal.tasks import place as pl
from senselab.signal.tasks import series as sr
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Accelerometry, Audio, RegularGroup
from senselab_core.kernel.time import TimeAnchor
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import open_audio
from senselab_core.runtime.execution.outputs import presented
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.clock_samples import stored_clocks
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_core.testing.synth import accelerometry, write_wav
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

LOCK_RECORDS = packaged_lock_records("senselab")
HERE = Path(__file__).resolve().parent
MEMBERS = HERE.parent / "consolidation" / "members.yaml"
GOLDEN = json.loads((HERE / "data" / "preprocessing_1x.json").read_text())
RATE = 1024.0
SLOW = settings(max_examples=30, deadline=None)
PERIOD_NS = NS_PER_S // 1000
"""One sample period of the 1000 Hz series the tiling test cuts: a gap of at least this holds a sample."""


def _noise(channels: int, frames: int, seed: int) -> numpy.ndarray:
    return (numpy.random.default_rng(seed).standard_normal((channels, frames)) * 0.2).astype(numpy.float32)


def _golden(key: str) -> numpy.ndarray:
    return numpy.frombuffer(base64.b64decode(GOLDEN[key]), dtype="<f4")


def _spans(pairs: list[tuple[int, int]], clock: str = "c") -> Intervals:
    start, end = (
        numpy.array([p[0] for p in pairs], dtype=numpy.int64),
        numpy.array([p[1] for p in pairs], dtype=numpy.int64),
    )
    return Intervals(start_ns=start, end_ns=end, label=numpy.array(["s"] * len(pairs)), clock_id=clock, time_step_ns=1)


def _seconds(*pairs: tuple[float, float]) -> list[tuple[int, int]]:
    return [(round(a * NS_PER_S), round(b * NS_PER_S)) for a, b in pairs]


def _crop(run: Run, series: Any, pairs: list[tuple[int, int]], pad_s: float = 0.0) -> list[Any]:  # noqa: ANN401
    clock = series.anchor.clock_id if hasattr(series, "anchor") else "c"
    clips: list[Any] = run(cr, {"pad_s": pad_s}, series=series, spans=_spans(pairs, clock))["clips"]
    return clips


@pytest.mark.logic
def test_crop_elements_keep_input_class(run: Run) -> None:
    """Audio gives a list of Audio, accelerometry a list of accelerometry, a bare group a list of bare groups."""
    pairs = _seconds((0.0, 0.2), (0.4, 0.6))
    audio = Audio.from_array(_noise(1, 1024, 1), RATE)
    assert [type(c) for c in _crop(run, audio, pairs)] == [Audio, Audio]
    accel = accelerometry(1.0, 50.0)
    assert [type(c) for c in _crop(run, accel, pairs)] == [Accelerometry, Accelerometry]
    group = RegularGroup(channels=audio.channels, sampling_rate=RATE, data=_noise(1, 1024, 1))
    assert [type(c) for c in _crop(run, group, pairs)] == [RegularGroup, RegularGroup]


@pytest.mark.logic
def test_one_element_per_interval_in_interval_order(run: Run) -> None:
    """Intervals out of order or overlapping give their own element each, in the order given."""
    audio = Audio.from_array(_noise(2, 1024, 2), RATE)
    pairs = _seconds((0.5, 0.75), (0.0, 0.25), (0.25, 0.625))
    clips = _crop(run, audio, pairs)
    assert [c.frames for c in clips] == [256, 256, 384]
    for clip, first in zip(clips, (512, 0, 256), strict=True):
        numpy.testing.assert_array_equal(clip.read(), audio.read()[:, first : first + clip.frames])
        assert clip.channels == audio.channels and clip.sampling_rate == RATE


@pytest.mark.logic
def test_no_interval_gives_an_empty_list(run: Run) -> None:
    """A diarization with no turn crops to no element."""
    assert _crop(run, Audio.from_array(_noise(1, 64, 1), RATE), []) == []


@pytest.mark.logic
@SLOW
@given(gaps=st.lists(st.integers(PERIOD_NS, 300_000_000), min_size=1, max_size=8))
def test_consecutive_spans_tile_the_series_without_loss_or_repeat(gaps: list[int]) -> None:
    """Spans that meet at any nanosecond cut partition the samples: joined, they are the series."""
    cuts = [c for c in itertools.accumulate(gaps) if c <= NS_PER_S - PERIOD_NS]
    edges = [0, *cuts, NS_PER_S]
    series = Audio.from_array(_noise(1, 1000, 3), 1000.0)
    spans = _spans(list(zip(edges[:-1], edges[1:], strict=True)), series.anchor.clock_id)
    outputs, _ = cr.crop_series(series, spans, 0.0)
    numpy.testing.assert_array_equal(numpy.concatenate([out.read() for out in outputs], axis=1), series.read())


@pytest.mark.logic
def test_an_off_grid_start_takes_the_first_sample_at_or_after_it(run: Run) -> None:
    """At 100 Hz the span [0.29, 0.5) starts at sample 29; 1.x took 28 because 0.29 * 100 is 28.999999999999996."""
    series = Audio.from_array(_noise(1, 100, 4), 100.0)
    [clip] = _crop(run, series, _seconds((0.29, 0.5)))
    numpy.testing.assert_array_equal(clip.read(), series.read()[:, 29:50])
    assert GOLDEN["off_grid_first_sample"] == 28
    assert _golden("off_grid_chunk").size == 22 and clip.frames == 21


@pytest.mark.logic
def test_pad_widens_each_span_and_stops_at_the_series(run: Run) -> None:
    """`pad_s` extends a span on both sides, clamped to the series; the element's start is the padded start."""
    series = Audio.from_array(_noise(1, 1024, 5), RATE)
    inside, at_edge = _crop(run, series, _seconds((0.25, 0.5), (0.0, 0.25)), pad_s=0.125)
    numpy.testing.assert_array_equal(inside.read(), series.read()[:, 128:640])
    numpy.testing.assert_array_equal(at_edge.read(), series.read()[:, 0:384])


def _anchored(audio: Audio, absolute_start_ns: int | None) -> Audio:
    anchor = TimeAnchor(clock_id=audio.anchor.clock_id, absolute_start_ns=absolute_start_ns)
    return Audio(groups=audio.groups, anchor=anchor, identity=audio.identity)


@pytest.mark.logic
def test_an_element_is_its_samples_on_its_own_clock_started_at_the_span(run: Run) -> None:
    """The element's clock is its identity; its absolute start is the parent's plus the padded span's start."""
    parent = _anchored(Audio.from_array(_noise(1, 1024, 6), RATE), 5 * NS_PER_S)
    [clip, again] = _crop(run, parent, _seconds((0.25, 0.5), (0.25, 0.5)), pad_s=0.0)
    assert clip.anchor.clock_id == clip.identity != parent.anchor.clock_id
    assert clip.anchor.absolute_start_ns == 5 * NS_PER_S + round(0.25 * NS_PER_S) == again.anchor.absolute_start_ns
    unknown = _crop(run, _anchored(Audio.from_array(_noise(1, 1024, 6), RATE), None), _seconds((0.25, 0.5)))
    assert unknown[0].anchor.absolute_start_ns is None


@pytest.mark.logic
def test_equal_samples_at_two_spans_are_one_identity(run: Run) -> None:
    """Two spans of a periodic series that hold the same samples give elements of one identity, not one place."""
    block = _noise(1, 256, 7)
    parent = _anchored(Audio.from_array(numpy.tile(block, (1, 4)), RATE), 0)
    first, second = _crop(run, parent, _seconds((0.0, 0.25), (0.5, 0.75)))
    assert first.identity == second.identity
    assert first.anchor.absolute_start_ns != second.anchor.absolute_start_ns


@pytest.mark.logic
@pytest.mark.parametrize(
    ("pair", "message"),
    [
        ((-NS_PER_S // 4, NS_PER_S // 4), "before the series"),
        ((NS_PER_S // 4, NS_PER_S // 4), "no samples"),
        ((NS_PER_S // 2, 2 * NS_PER_S), "after the series"),
        ((NS_PER_S // 1000, NS_PER_S // 1000 + 1), "no samples"),
    ],
)
def test_a_span_the_series_cannot_give_is_a_content_fault(
    refused: Refused, pair: tuple[int, int], message: str
) -> None:
    """A span that starts before the series, ends after it or selects no sample fails the item."""
    series = Audio.from_array(_noise(1, 1024, 8), RATE)
    error = refused(cr, {"pad_s": 0.0}, series=series, spans=_spans([pair], series.anchor.clock_id))
    assert isinstance(error, ContentFault) and message in str(error)


@pytest.mark.logic
def test_a_file_backed_series_decodes_only_the_spans(tmp_path: Path) -> None:
    """Cropping a file reads the frames of each span, never the whole file."""
    calls: list[tuple[int, int]] = []
    audio = Audio.from_array(_noise(1, 1024, 10), RATE)
    path = write_wav(audio, tmp_path / "a.wav")
    source = open_audio(path)
    real = sr.READER

    class Counting:
        def decode(self, source: Path, stamp: Any, first: int, count: int) -> numpy.ndarray:  # noqa: ANN401
            calls.append((first, count))
            return real.decode(source, stamp, first, count)

    spans = _spans(_seconds((0.25, 0.5), (0.75, 1.0)), source.anchor.clock_id)
    outputs, _ = cr.crop_series(source, spans, 0.0, Counting())
    assert calls == [(256, 256), (768, 256)] and [o.frames for o in outputs] == [256, 256]


@pytest.mark.logic
def test_extents_are_the_instants_of_the_first_sample_and_the_one_after_the_last(run: Run) -> None:
    """At 10 Hz the span [0.05, 0.31) padded by 0.1 s cuts samples 0 to 4: the extent is [0 s, 0.5 s)."""
    series = Audio.from_array(_noise(1, 20, 11), 10.0)
    out = run(cr, {"pad_s": 0.1}, series=series, spans=_spans(_seconds((0.05, 0.31)), series.anchor.clock_id))
    [clip] = out["clips"]
    extents = out["extents"]
    assert clip.frames == 5
    assert extents.start_ns.tolist() == [0] and extents.end_ns.tolist() == [500_000_000]
    assert extents.clock_id == series.anchor.clock_id and extents.time_step_ns == 100_000_000
    assert extents.label.tolist() == ["s"]


@pytest.mark.logic
def test_an_off_grid_start_puts_the_clip_at_its_first_sample(run: Run) -> None:
    """The clip's absolute start and its extent are the instant of its first sample, not the span's start."""
    series = _anchored(Audio.from_array(_noise(1, 20, 12), 10.0), 7 * NS_PER_S)
    out = run(cr, {"pad_s": 0.0}, series=series, spans=_spans(_seconds((0.05, 0.31)), series.anchor.clock_id))
    [clip] = out["clips"]
    assert clip.anchor.absolute_start_ns == 7 * NS_PER_S + 100_000_000
    assert out["extents"].start_ns.tolist() == [100_000_000]


RATES = (10.0, 250.0, 1000.0)
"""Sampling rates whose period is a whole number of nanoseconds, so a placed time is exact."""


@pytest.mark.logic
@SLOW
@given(rate=st.sampled_from(RATES), pad_s=st.sampled_from([0.0, 0.05, 0.3, 2.0]), data=st.data())
def test_crop_then_place_returns_every_sample_to_its_original_time(
    rate: float, pad_s: float, data: st.DataObject
) -> None:
    """Sample k holds k + 1; an event on each clip sample, placed, lies at k's instant: any pad, edge or phase."""
    frames = 40
    period = round(NS_PER_S / rate)
    series = Audio.from_array(numpy.arange(1, frames + 1, dtype=numpy.float32).reshape(1, -1), rate)
    start = data.draw(st.integers(0, frames * period - period))
    end = data.draw(st.integers(start + period, frames * period))
    clips, extents = cr.crop_series(series, _spans([(start, end)], series.anchor.clock_id), pad_s)
    [clip] = clips
    on_clip = [(j * period, j * period) for j in range(clip.frames)]
    placed = pl.place([_intervals_on(clip.anchor.clock_id, on_clip)], extents)
    original = [(int(v) - 1) * period for v in clip.read()[0]]
    assert placed.start_ns.tolist() == original


def _intervals_on(clock: str, pairs: list[tuple[int, int]]) -> Intervals:
    return Intervals(
        start_ns=numpy.array([a for a, _ in pairs], dtype=numpy.int64),
        end_ns=numpy.array([b for _, b in pairs], dtype=numpy.int64),
        label=numpy.array(["x"] * len(pairs)),
        clock_id=clock,
        time_step_ns=1,
    )


def _member(name: str) -> Any:  # noqa: ANN401
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == name]
    return member


@pytest.mark.logic
def test_member_chunk_audios_parity(run: Run, refused: Refused) -> None:
    """C-21's `chunk_audios` is one span of `signal.crop`: the 1.x samples, and the refusals 1.x raised."""
    member = _member("chunk_audios")
    assert (member.task, member.params, member.status) == ("signal.crop", {"pad_s": 0.0}, "ported")
    series = Audio.from_array(_noise(1, 1024, 3), RATE)
    [clip] = _crop(run, series, _seconds((0.25, 0.75)))
    numpy.testing.assert_array_equal(clip.read()[0], _golden("chunk"))
    for key, pair in (
        ("chunk_negative", (-0.25, 0.25)),
        ("chunk_empty", (0.25, 0.25)),
        ("chunk_past_end", (0.0, 2.0)),
    ):
        assert GOLDEN[key] is not None
        spans = _spans(_seconds(pair), series.anchor.clock_id)
        assert isinstance(refused(cr, {"pad_s": 0.0}, series=series, spans=spans), ContentFault)


@pytest.mark.logic
def test_member_extract_segments_parity(run: Run, refused: Refused) -> None:
    """C-21's `extract_segments` is many spans of one `signal.crop`: the 1.x segments, in order."""
    member = _member("extract_segments")
    assert (member.task, member.params, member.status) == ("signal.crop", {"pad_s": 0.0}, "ported")
    series = Audio.from_array(_noise(1, 1024, 3), RATE)
    clips = _crop(run, series, _seconds((0.0, 0.25), (0.25, 0.5)))
    assert len(clips) == len(GOLDEN["segments"]) == 2
    for clip, key in zip(clips, GOLDEN["segments"], strict=True):
        numpy.testing.assert_array_equal(clip.read()[0], numpy.frombuffer(base64.b64decode(key), dtype="<f4"))
    slow = Audio.from_array(_noise(1, 100, 4), 100.0)
    assert GOLDEN["segment_no_samples"] is not None
    spans = _spans(_seconds((0.301, 0.302)), slow.anchor.clock_id)
    assert isinstance(refused(cr, {"pad_s": 0.0}, series=slow, spans=spans), ContentFault)


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """Each C-21 member's params are `signal.crop`'s defaults, with no former default left over."""
    for name in ("chunk_audios", "extract_segments"):
        member = _member(name)
        assert cr.CropParams.model_validate(member.params) == cr.CropParams()
        assert member.former_defaults == {}


@pytest.mark.logic
def test_pad_is_a_non_negative_number_of_seconds() -> None:
    """A negative pad would shrink the span: refused at params."""
    with pytest.raises(ValueError, match="pad_s"):
        cr.CropParams(pad_s=-0.1)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.crop::", "signal.crop/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()


@pytest.mark.logic
def test_a_stored_crop_holds_no_absolute_start_and_records_each_clips_offset() -> None:
    """A clip is stored on its own clock with no start; its offset from the input's zero is recorded as a fact."""
    audio = Audio.from_array(_noise(1, 1024, 9), RATE)
    spans = _spans(_seconds((0.0, 0.25), (0.5, 0.75)), audio.identity)
    seen = presented(audio, {})
    assert isinstance(seen, Audio)
    item = {"id": "a", "inputs": {"series": wire_form(seen), "spans": wire_form(spans)}}
    [result] = cr.handle(None, [item], {"pad_s": 0.0, "backend_params": {}})
    starts, clocks = stored_clocks(REGISTRY.spec("signal.crop"), result["outputs"], audio.identity)
    extents = from_wire_form(result["outputs"]["extents"])
    assert isinstance(extents, Intervals) and starts == []
    assert [c.origin for c in clocks["clips"]] == [(audio.identity, int(s)) for s in extents.start_ns]
