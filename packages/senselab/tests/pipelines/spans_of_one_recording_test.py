"""Spans that several tools found in one recording combine in a pipeline; those of another timeline are refused."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from senselab._api.call import ApiError
from senselab_core.runtime.execution.results import Output, ResultSet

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


def _run(pipeline: sl.Pipeline, store: Path, **inputs: str) -> ResultSet:
    with sl.use(store=store):
        results: ResultSet = sl.run(pipeline, sl.Dataset.from_records([{"id": "a", "inputs": inputs}]))
    return results


def _outputs(results: ResultSet) -> Mapping[str, Any]:
    """Return the outputs of the run's one record."""
    [(_, output)] = list(results)
    assert isinstance(output, Output)
    return output.outputs


def _pairs(spans: Mapping[str, Any]) -> list[tuple[int, int]]:
    return list(zip(spans["start_ns"], spans["end_ns"], strict=True))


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
    assert len({outputs[name]["clock_id"] for name in ("combined", "whole", "loud")}) == 1
    [(start, end)] = _pairs(outputs["loud"])
    assert numpy.allclose([start, end], [ms * MS for ms in LOUD], atol=30 * MS), (start, end)
    left = [(0, start), (end, 3_000 * MS)] if order[0] == "whole" else []
    assert _pairs(outputs["combined"]) == left


def test_spans_of_two_recordings_are_refused(tmp_path: Path) -> None:
    """Two recordings have two clocks, though both start at zero; the message names both."""
    pipeline = sl.Pipeline("two")
    windows = [
        pipeline.add(
            sl.signal.Windows(length_s=1.0), id=side, series=pipeline.map(pipeline.input(side, "list[Audio]"))
        ).out.windows
        for side in ("left", "right")
    ]
    pipeline.output(union=pipeline.add(sl.signal.Spans(op="union"), spans=windows).out.spans)
    files = {"left": _recording(tmp_path / "l.wav"), "right": _recording(tmp_path / "r.wav", 660.0)}
    assert "different clocks" in _refusal(_run(pipeline, tmp_path / "store", **files))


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
    assert "input 'spans' of 'signal.spans': the values are on different clocks" in refusal
    assert "`signal.place` moves the times" in refusal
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
