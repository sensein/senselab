"""Spans that several tools found in one recording combine in a pipeline; those of another timeline are refused."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from senselab._api.call import ApiError
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.audio_io import open_audio
from senselab_core.runtime.execution.results import Output, ResultSet
from senselab_core.testing.synth_video import synth_video
from stubbed_fixture import stubbed

import senselab as sl

pytestmark = pytest.mark.logic

RATE = 16_000
MS = 10**6
LOUD = (1_000, 2_000)
"""The loud part of the recording, in ms; the 3 s around it are digital silence."""


def _recording(path: Path, hz: float = 440.0) -> str:
    """Write 3 s of silence with a tone of `hz` in its middle second and return the file."""
    t = numpy.arange(3 * RATE) / RATE
    loud = (t >= LOUD[0] / 1000) & (t < LOUD[1] / 1000)
    soundfile.write(path, numpy.where(loud, 0.3 * numpy.sin(2 * numpy.pi * hz * t), 0.0), RATE, subtype="FLOAT")
    return str(path)


def _envelope() -> Any:  # noqa: ANN401 - a task call
    return sl.signal.Envelope(method="rms", smooth_s=0.02, units="dbfs")


def _run(pipeline: sl.Pipeline, store: Path, **inputs: object) -> ResultSet:
    with sl.use(store=store):
        results: ResultSet = sl.run(pipeline, sl.Dataset.from_records([{"id": "a", "inputs": inputs}]))
    return results


def _outputs(results: ResultSet) -> Mapping[str, Any]:
    """Return the outputs of the run's one record."""
    [(_, output)] = list(results)
    assert isinstance(output, Output)
    return output.outputs


def _pairs(spans: Intervals) -> list[tuple[int, int]]:
    return list(zip(spans.start_ns, spans.end_ns, strict=True))


def _refusal(results: ResultSet) -> str:
    """Return what the run says of the one step it refused."""
    return "\n".join(str(f) for f in results.failures)


@pytest.mark.parametrize("order", [("whole", "loud"), ("loud", "whole")])
def test_spans_of_a_recording_and_of_its_envelope_combine(tmp_path: Path, order: tuple[str, str]) -> None:
    """Windows of the recording and activity of its envelope are on the recording's clock, whichever comes first."""
    file = _recording(tmp_path / "a.wav")
    pipeline = sl.Pipeline("pauses")
    audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
    envelope = pipeline.add(_envelope(), series=audio)
    found = {
        "whole": pipeline.add(sl.signal.Windows(length_s=3.0), series=audio).out.windows,
        "loud": pipeline.add(sl.signal.Activity(on_level=-40.0), series=envelope.out.envelope).out.spans,
    }
    combined = pipeline.add(sl.signal.Spans(op="subtract"), spans=[found[name] for name in order])
    pipeline.output(combined=combined.out.spans, **found)

    results = _run(pipeline, tmp_path / "store", audio=file)
    assert not results.failures, results.failures
    outputs = _outputs(results)
    assert len({outputs[name].clock_id for name in ("combined", "whole", "loud")}) == 1
    [(start, end)] = _pairs(outputs["loud"])
    assert numpy.allclose([start, end], [ms * MS for ms in LOUD], atol=30 * MS), (start, end)
    left = [(0, start), (end, 3_000 * MS)] if order[0] == "whole" else []
    assert _pairs(outputs["combined"]) == left


def _two(**series: Any) -> sl.Pipeline:  # noqa: ANN401 - how each side's series is made from its input
    """Return the union of the 1 s windows of two inputs, `left` and `right`, each through the step of `series`."""
    pipeline = sl.Pipeline("two")
    windows = []
    for side in ("left", "right"):
        read: Any = pipeline.map(pipeline.input(side, "list[Audio]"))
        if side in series:
            read = pipeline.add(series[side], id=f"{side}_step", series=read).out.channels
        windows.append(pipeline.add(sl.signal.Windows(length_s=1.0), id=side, series=read).out.windows)
    pipeline.output(union=pipeline.add(sl.signal.Spans(op="union"), spans=windows).out.spans)
    return pipeline


def test_spans_of_two_recordings_are_refused(tmp_path: Path) -> None:
    """Two recordings have two clocks, though both start at zero; the message says that they are apart."""
    files = {"left": _recording(tmp_path / "l.wav"), "right": _recording(tmp_path / "r.wav", 660.0)}
    refusal = _refusal(_run(_two(), tmp_path / "store", **files))
    assert "different clocks" in refusal and "one recording at a time" in refusal


@pytest.mark.parametrize("start", [2 * 10**15, None])
def test_spans_of_two_recordings_on_one_clock_name_at_two_starts_are_refused(tmp_path: Path, start: int | None) -> None:
    """A clock's name says that times can be compared, and a start where each is: two starts are two places on it."""
    held = {
        side: open_audio(_recording(tmp_path / f"{side}.wav", hz)).model_copy(
            update={"anchor": TimeAnchor(clock_id="session", absolute_start_ns=at)}
        )
        for side, hz, at in (("left", 440.0, 10**15), ("right", 660.0, start))
    }
    assert "different clocks" in _refusal(_run(_two(), tmp_path / "store", **held))


def test_spans_of_one_channel_and_of_all_combine(tmp_path: Path) -> None:
    """A selected channel is on its recording's clock."""
    file = tmp_path / "stereo.wav"
    noise = numpy.random.default_rng(0).normal(0, 0.1, (3 * RATE, 2))
    soundfile.write(file, noise, RATE, subtype="FLOAT")
    one = sl.signal.Channels(op="select", channels=(open_audio(str(file)).channels[1].name,))
    results = _run(_two(right=one), tmp_path / "store", left=str(file), right=str(file))
    assert not results.failures, results.failures
    assert _pairs(_outputs(results)["union"]) == [(0, 3_000 * MS)]


def test_spans_of_a_video_and_of_its_sound_combine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The sound taken from a video is on the video's clock."""
    video = tmp_path / "a.avi"
    synth_video(video, frames=12)
    pipeline = sl.Pipeline("sound_and_picture")
    picture = pipeline.map(pipeline.input("video", "list[Video]"))
    sound = pipeline.add(sl.multimodal.Demux(), video=picture).out.audio
    level = pipeline.add(_envelope(), series=sound).out.envelope
    found = {
        "picture": pipeline.add(sl.signal.Windows(length_s=60.0), series=picture).out.windows,
        "sound": pipeline.add(sl.signal.Activity(on_level=-120.0), series=level).out.spans,
    }
    both = pipeline.add(sl.signal.Spans(op="intersect"), spans=list(found.values())).out.spans
    pipeline.output(both=both, **found)
    stubs = {
        ("multimodal.demux", "pyav"): "stub_demux_fixture",
        ("signal.windows", "pyav"): "stub_windows_fixture",
    }
    with stubbed(stubs, tmp_path, monkeypatch):
        results: ResultSet = sl.run(pipeline, sl.Dataset.from_mapping({"a": {"video": str(video)}}))
    assert not results.failures, results.failures
    outputs = _outputs(results)
    [(_, end)], heard = _pairs(outputs["picture"]), _pairs(outputs["sound"])
    assert heard and _pairs(outputs["both"]) == [(a, min(b, end)) for a, b in heard if a < end]
    assert len({outputs[name].clock_id for name in outputs}) == 1


def test_spans_of_clips_combine_once_placed_on_their_recording(tmp_path: Path) -> None:
    """Each clip starts its own clock, so times on two are refused until `signal.place` moves them to the recording."""
    file = _recording(tmp_path / "a.wav")
    results = {}
    for placed in (False, True):
        cut = sl.Pipeline("cut")
        audio = cut.input("audio", "Audio")
        halves = cut.add(sl.signal.Windows(length_s=1.5), id="halves", series=audio).out.windows
        clips = cut.add(sl.signal.Crop(), series=audio, spans=halves).out
        inside = cut.add(sl.signal.Windows(length_s=0.5), id="inside", series=cut.map(clips.clips)).out.windows
        spans: Any = cut.gather(inside)
        if placed:
            moved = cut.add(sl.signal.Place(), elements=cut.gather(inside), spans=clips.extents)
            spans = [halves, moved.out.placed]
        cut.output(union=cut.add(sl.signal.Spans(op="union"), spans=spans).out.spans)
        batch = sl.Pipeline("batch")
        batch.output(union=batch.add(cut, audio=batch.map(batch.input("audio", "list[Audio]"))).out.union)
        results[placed] = _run(batch, tmp_path / "store", audio=file)
    refusal = _refusal(results[False])
    assert "input 'spans' of 'signal.spans'" in refusal and "different clocks" in refusal
    assert "`signal.place`" in refusal
    assert not results[True].failures, results[True].failures
    assert _pairs(_outputs(results[True])["union"]) == [(0, 3_000 * MS)]


def test_direct_calls_combine_and_refuse_the_same(tmp_path: Path) -> None:
    """Spans of a recording and its envelope combine, and those of a clip from its first second are refused."""
    file = _recording(tmp_path / "a.wav")
    signal: Any = sl.signal
    with sl.use(store=tmp_path / "store"):
        whole = signal.windows(file, length_s=3.0).outputs["windows"]
        envelope = signal.envelope(file, method="rms", smooth_s=0.02, units="dbfs").outputs["envelope"]
        loud = signal.activity(envelope, on_level=-40.0).outputs["spans"]
        both = signal.spans([whole, loud], op="intersect").outputs["spans"]
        assert both.clock_id == whole.clock_id and both.end_ns.tolist() == loud.end_ns.tolist()
        [clip, *_] = signal.crop(file, signal.windows(file, length_s=1.0).outputs["windows"]).outputs["clips"]
        inside = signal.windows(clip, length_s=0.5).outputs["windows"]
        with pytest.raises(ApiError, match="different clocks"):
            signal.spans([whole, inside], op="union")


BEATS = (0.25, 0.5)
"""The loud part of each half of `_beats`, in s from the start of the half."""
HALF_S = 1.5


def _beats(path: Path, hz: tuple[float, float], start: int | None) -> Any:  # noqa: ANN401 - an `Audio`
    """Return two halves of silence with a tone each, of `hz`, from `start`; equal tones make equal halves."""
    t = numpy.arange(round(HALF_S * RATE)) / RATE
    loud = (t >= BEATS[0]) & (t < BEATS[1])
    halves = [numpy.where(loud, 0.3 * numpy.sin(2 * numpy.pi * f * t), 0.0) for f in hz]
    soundfile.write(path, numpy.concatenate(halves), RATE, subtype="FLOAT")
    audio = open_audio(str(path))
    return audio.model_copy(update={"anchor": TimeAnchor(clock_id="session", absolute_start_ns=start)})


def _loud(pipeline: sl.Pipeline, series: Any) -> Any:  # noqa: ANN401 - ports
    """Return the port of the activity of the envelope of `series`."""
    envelope = pipeline.add(_envelope(), series=series).out.envelope
    return pipeline.add(sl.signal.Activity(on_level=-40.0), series=envelope).out.spans


def _in_batch(cut: sl.Pipeline, *outputs: str) -> sl.Pipeline:
    """Return `cut` over each recording of `audio`, giving its `outputs`."""
    batch = sl.Pipeline("batch")
    out = batch.add(cut, audio=batch.map(batch.input("audio", "list[Audio]"))).out
    batch.output(**{name: getattr(out, name) for name in outputs})
    return batch


def _halves(cut: sl.Pipeline) -> tuple[Any, Any]:
    """Return the two halves of the input `audio` of `cut`, one by one, and where each is."""
    audio = cut.input("audio", "Audio")
    windows = cut.add(sl.signal.Windows(length_s=HALF_S), id="halves", series=audio).out.windows
    clips = cut.add(sl.signal.Crop(), id="clips", series=audio, spans=windows).out
    return cut.map(clips.clips), clips.extents


def _beat_and_rest(pipeline: sl.Pipeline, series: Any) -> dict[str, Any]:  # noqa: ANN401 - ports
    """Return where the loud part of `series` was cut out, and its 0.5 s windows without that part.

    Both are the extents of a cut of `series`: of a chain over clips, a step that reads the clip itself can be gathered.
    """
    loud = _loud(pipeline, series)
    windows = pipeline.add(sl.signal.Windows(length_s=0.5), id="inside", series=series).out.windows
    rest = pipeline.add(sl.signal.Spans(op="subtract"), spans=[windows, loud]).out.spans
    parts = {"beat": loud, "rest": rest}
    return {n: pipeline.add(sl.signal.Crop(), id=n, series=series, spans=p).out.extents for n, p in parts.items()}


def _step_by_step(series: Any) -> dict[str, list[tuple[int, int]]]:  # noqa: ANN401 - an `Audio`
    """Return what `_beat_and_rest` finds in `series`, by direct calls."""
    signal: Any = sl.signal
    envelope = signal.envelope(series, method="rms", smooth_s=0.02, units="dbfs").outputs["envelope"]
    loud = signal.activity(envelope, on_level=-40.0).outputs["spans"]
    windows = signal.windows(series, length_s=0.5).outputs["windows"]
    rest = signal.spans([windows, loud], op="subtract").outputs["spans"]
    found = {n: signal.crop(series, spans).outputs["extents"] for n, spans in (("beat", loud), ("rest", rest))}
    return {name: list(zip(v.start_ns.tolist(), v.end_ns.tolist(), strict=True)) for name, v in found.items()}


STARTS = pytest.mark.parametrize("start", [None, 10**15], ids=["start-unknown", "start-known"])
HALVES = pytest.mark.parametrize("hz", [(440.0, 660.0), (440.0, 440.0)], ids=["different-halves", "equal-halves"])


@STARTS
@HALVES
def test_each_clip_is_cut_at_the_activity_of_its_own_envelope(
    tmp_path: Path, hz: tuple[float, float], start: int | None
) -> None:
    """Whether or not the start of the recording is known, a run gives what the steps give one by one."""
    audio = _beats(tmp_path / "a.wav", hz, start)
    cut = sl.Pipeline("cut")
    clip, extents = _halves(cut)
    found = _beat_and_rest(cut, clip)
    moved = {n: cut.add(sl.signal.Place(), id=n + "s", elements=cut.gather(p), spans=extents) for n, p in found.items()}
    cut.output(**{name: node.out.placed for name, node in moved.items()})
    results = _run(_in_batch(cut, *found), tmp_path / "store", audio=audio)
    assert not results.failures, results.failures

    signal: Any = sl.signal
    with sl.use(store=tmp_path / "other"):
        windows = signal.windows(audio, length_s=HALF_S).outputs["windows"]
        steps = [_step_by_step(clip) for clip in signal.crop(audio, windows).outputs["clips"]]
    zeros = windows.start_ns.tolist()
    for name, spans in _outputs(results).items():
        assert _pairs(spans) == [(at + a, at + b) for at, step in zip(zeros, steps, strict=True) for a, b in step[name]]


@STARTS
def test_a_recording_is_cut_at_the_activity_of_its_own_envelope(tmp_path: Path, start: int | None) -> None:
    """The whole recording, and a clip given as one, without and with a start."""
    audio = _beats(tmp_path / "a.wav", (440.0, 660.0), start)
    signal: Any = sl.signal
    with sl.use(store=tmp_path / "store"):
        windows = signal.windows(audio, length_s=HALF_S).outputs["windows"]
        _, clip = signal.crop(audio, windows).outputs["clips"]
        for series in (audio, clip):
            pipeline = sl.Pipeline("whole")
            found = _beat_and_rest(pipeline, pipeline.map(pipeline.input("audio", "list[Audio]")))
            pipeline.output(**found)
            results = _run(pipeline, tmp_path / "store", audio=series)
            assert not results.failures, results.failures
            outputs = _outputs(results)
            assert {name: _pairs(spans) for name, spans in outputs.items()} == _step_by_step(series)
            assert {spans.clock_id for spans in outputs.values()} == {series.anchor.clock_id}


@STARTS
@HALVES
def test_the_activity_of_two_clips_is_not_combined(tmp_path: Path, hz: tuple[float, float], start: int | None) -> None:
    """Clips of equal samples and unknown start are the exception: a clock names the samples, so they share one."""
    cut = sl.Pipeline("cut")
    clip, _ = _halves(cut)
    union = cut.add(sl.signal.Spans(op="union"), spans=cut.gather(_beat_and_rest(cut, clip)["beat"]))
    cut.output(union=union.out.spans)
    results = _run(_in_batch(cut, "union"), tmp_path / "store", audio=_beats(tmp_path / "a.wav", hz, start))
    if hz[0] == hz[1] and start is None:
        assert not results.failures and len(_pairs(_outputs(results)["union"])) == 1
    else:
        assert "two recordings or clips" in _refusal(results)


@STARTS
def test_a_clip_is_not_cut_at_the_activity_of_another(tmp_path: Path, start: int | None) -> None:
    """Both clips begin at zero on their own clocks."""
    signal: Any = sl.signal
    audio = _beats(tmp_path / "a.wav", (440.0, 660.0), start)
    with sl.use(store=tmp_path / "store"):
        windows = signal.windows(audio, length_s=HALF_S).outputs["windows"]
        left, right = signal.crop(audio, windows).outputs["clips"]
    pipeline = sl.Pipeline("across")
    sides = {side: pipeline.map(pipeline.input(side, "list[Audio]")) for side in ("left", "right")}
    cut = pipeline.add(sl.signal.Crop(), series=sides["left"], spans=_loud(pipeline, sides["right"]))
    pipeline.output(extents=cut.out.extents)
    assert "two recordings or clips" in _refusal(_run(pipeline, tmp_path / "store", left=left, right=right))
