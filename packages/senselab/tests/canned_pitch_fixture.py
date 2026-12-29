"""A host worker for `audio.voice_features`: the worker of `praat` with a pitch that rises an octave in 3 seconds.

Where the recording is quiet it gives no pitch.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from senselab.audio.tasks.voice_features import praat
from senselab.audio.tasks.voice_features.common import State
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.audio_io import SoundFileReader

FRAME = praat.EXPECTED_RATE // 100
QUIET = 0.01


class RisingPitch(praat.StubEngine):
    """110 Hz at 0 s, and 4 semitones more each second, in the frames of 10 ms with sound."""

    def tracks(
        self,
        samples: numpy.ndarray,
        features: Sequence[str],
        settings: praat.Settings,  # noqa: ARG002 - the pitch needs none
    ) -> dict[str, praat.Frames]:
        """Return the pitch at the middle of each frame."""
        assert list(features) == ["f0_hz"]
        frames = samples[: samples.size // FRAME * FRAME].reshape(-1, FRAME)
        times = (numpy.arange(len(frames)) + 0.5) * FRAME / praat.EXPECTED_RATE
        pitch = numpy.where(numpy.abs(frames).max(axis=1) > QUIET, 110.0 * 2 ** (times / 3), numpy.nan)
        return {"f0": (times, {"f0_hz": pitch})}


def load(init: Mapping[str, Any]) -> State:  # noqa: ARG001 - the pitch needs nothing
    """Return the state of the worker with this pitch."""
    return State(RisingPitch())


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the worker's tracks of each item, whose audio a host worker is given as an object."""
    wired = [{**i, "inputs": {"audio": wire_form(i["inputs"]["audio"], SoundFileReader())}} for i in items]
    return praat.handle(state, wired, params)
