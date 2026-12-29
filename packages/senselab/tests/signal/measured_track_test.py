"""The tasks that read a measured track: each takes a level or an envelope, and refuses the recording itself."""

from types import ModuleType
from typing import Any

import numpy
import pytest
from senselab.signal.tasks import (
    above_background,
    activity,
    background_level,
    channels,
    crop,
    envelope,
    resample,
    track_movement,
)
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import UnsupportedInput

RATE = 1000
TASKS: dict[ModuleType, tuple[dict[str, Any], str, str | None]] = {
    background_level: ({"window_s": 0.1}, "series", None),
    activity: ({"on_level": 0.0}, "series", None),
    above_background: ({"window_s": 0.5, "percentile": 50.0}, "series", "within"),
    track_movement: ({}, "track", "spans"),
}
"""Each task's params, the port of its track, and that of its spans."""


def _recording(count: int = 1) -> Audio:
    """Return two seconds of noise in `count` channels."""
    samples = numpy.random.default_rng(5).normal(0.0, 0.1, (count, 2 * RATE))
    return Audio.from_array(samples.astype(numpy.float32), RATE)


def _spans(audio: Any) -> Intervals:  # noqa: ANN401 - a recording or a track
    """Return the first second as a span on the clock of `audio`."""
    ends = (numpy.array([at], dtype=numpy.int64) for at in (0, 1_000_000_000))
    start, end = ends
    label = numpy.array(["a"])
    return Intervals(start_ns=start, end_ns=end, label=label, clock_id=audio.anchor.clock_id, time_step_ns=1_000_000)


def _inputs(task: ModuleType, track: Any) -> dict[str, Any]:  # noqa: ANN401 - as above
    _, port, spans = TASKS[task]
    return {port: track, **({spans: _spans(track)} if spans else {})}


def _track(run: Run, kind: str) -> Any:  # noqa: ANN401 - a track
    """Return the envelope of the recording: `linear`, in `dbfs`, or in dB above its background."""
    units = "linear" if kind == "linear" else "dbfs"
    track = run(envelope, {"method": "rms", "smooth_s": 0.05, "units": units}, series=_recording())["envelope"]
    if kind == "dB":
        params, *_ = TASKS[above_background]
        track = run(above_background, params, **_inputs(above_background, track))["above"]
    assert {c.units for g in track.groups.values() for c in g.channels} == {
        {"linear": "FS", "dbfs": "dBFS"}.get(kind, kind)
    }
    return track


@pytest.mark.logic
@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.__name__.rpartition(".")[2])
@pytest.mark.parametrize("kind", ["linear", "dbfs", "dB"])
def test_a_measured_track_is_taken_in_any_unit(run: Run, task: ModuleType, kind: str) -> None:
    """A level in dBFS, one above its background in dB, and a linear envelope."""
    assert run(task, TASKS[task][0], **_inputs(task, _track(run, kind)))


@pytest.mark.logic
@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.__name__.rpartition(".")[2])
@pytest.mark.parametrize("made_by", [None, "crop", "resample", "channels"])
def test_a_recording_is_refused_with_what_to_give_instead(
    run: Run, refused: Refused, task: ModuleType, made_by: str | None
) -> None:
    """As it is, or cut, resampled, or made mono by a tool: it is still sound."""
    sound: Any = _recording(2 if made_by == "channels" else 1)
    if made_by == "crop":
        [sound] = run(crop, {}, series=sound, spans=_spans(sound))["clips"]
    elif made_by == "resample":
        sound = run(resample, {"target_rate": 500.0}, series=sound)["series"]
    elif made_by == "channels":
        sound = run(channels, {"op": "mean", "channels": []}, series=sound)["channels"]
    error = refused(task, TASKS[task][0], **_inputs(task, sound))
    assert isinstance(error, UnsupportedInput) and "signal.envelope" in str(error)
    assert ("audio.voice_features" in str(error)) == (task is track_movement)
