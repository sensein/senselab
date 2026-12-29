"""The repository's public speech recording, as the samples a contract request takes."""

from pathlib import Path

import numpy
import soundfile
from senselab.signal.tasks.resample import resample_array
from senselab_core.testing.wire_inputs import AUDIO_RATE

SPEECH = next(p for p in Path(__file__).resolve().parents if (p / "tutorial_audio_files").is_dir()) / (
    "tutorial_audio_files/sample_speech.wav"
)
"""The repository's public speech fixture: one mono English utterance."""


def speech() -> numpy.ndarray:
    """Return `SPEECH` as mono samples at the contract rate."""
    samples, rate = soundfile.read(SPEECH, dtype="float32", always_2d=True)
    resampled: numpy.ndarray = resample_array(samples.mean(axis=1)[None, :], int(rate), AUDIO_RATE)[0]
    return resampled.astype(numpy.float32)
