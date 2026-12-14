"""Synthetic generators are deterministic, amplitude-respecting and shaped (channels, samples)."""

from pathlib import Path

import numpy
import pytest
import soundfile
from senselab_core.kernel.signals import AUDIO_GROUP, Audio, RegularGroup
from senselab_core.testing.synth import (
    TONE_BASE_HZ,
    TONE_STEP_HZ,
    accelerometry,
    chirp,
    noise,
    tone,
    tone_set,
    write_wav,
)

pytestmark = pytest.mark.logic


def _x(audio: Audio) -> numpy.ndarray:
    group = audio.groups[AUDIO_GROUP]
    assert isinstance(group, RegularGroup)
    return group.read()


def test_tone_frequency_peak() -> None:
    """The FFT peak lies within one bin of the requested frequency."""
    sr = 16_000
    x = _x(tone(440.0, duration_s=1.0, sampling_rate=sr, channels=2))
    assert x.shape == (2, sr) and x.dtype == numpy.float32
    assert numpy.abs(x).max() <= 0.5 + 1e-6
    spectrum = numpy.abs(numpy.fft.rfft(x[0]))
    assert abs(numpy.argmax(spectrum) * sr / x.shape[1] - 440.0) <= sr / x.shape[1]


def test_a_tone_set_steps_its_frequencies_and_cycles_its_durations() -> None:
    """The i-th tone is `tone(TONE_BASE_HZ + i * TONE_STEP_HZ)` at the i-th duration, the durations cycled."""
    made = tone_set(5, (1.0, 0.5), amplitude=0.1)
    for i, audio in enumerate(made):
        expected = tone(TONE_BASE_HZ + i * TONE_STEP_HZ, duration_s=(1.0, 0.5)[i % 2], amplitude=0.1)
        assert numpy.array_equal(_x(audio), _x(expected))


def test_noise_is_seeded() -> None:
    """Equal seeds give equal noise, different seeds differ."""
    a, b, c = (_x(noise(duration_s=0.5, seed=s)) for s in (1, 1, 2))
    assert numpy.array_equal(a, b) and not numpy.array_equal(a, c)
    assert a.dtype == numpy.float32 and numpy.abs(a).max() <= 1.0


def test_chirp_sweeps() -> None:
    """The spectral peak in each of 6 Hann-windowed segments follows `f0 + (f1 - f0) * t / T` to within one FFT bin."""
    sr, f0, f1, dur, windows = 16_000, 200.0, 2000.0, 1.0, 6
    x = _x(chirp(f0, f1, duration_s=dur, sampling_rate=sr))[0]
    size = len(x) // windows
    bin_hz = sr / size
    for k in range(windows):
        seg = x[k * size : (k + 1) * size]
        peak = numpy.argmax(numpy.abs(numpy.fft.rfft(seg * numpy.hanning(size)))) * bin_hz
        centre = (k + 0.5) * size / sr
        assert abs(peak - (f0 + (f1 - f0) * centre / dur)) <= bin_hz


def test_write_wav_roundtrip(tmp_path: Path) -> None:
    """A written WAV reads back at the same rate and length."""
    path = write_wav(tone(300.0, duration_s=0.1), tmp_path / "t.wav")
    data, sr = soundfile.read(path, dtype="float32")
    assert sr == 16_000 and data.shape == (1600,)


def test_accelerometry_is_seeded_gravity_with_an_optional_tone() -> None:
    """Three `g` axes at the rate: z carries 1 g and x the tone; the same seed gives the same samples."""
    rate = 100.0
    a = accelerometry(10.0, rate, seed=3, tone_hz=5.0)
    assert a.channels[0].units == "g" and [c.name for c in a.channels] == ["x", "y", "z"]
    x = a.read()
    assert x.shape == (3, 1000) and x.dtype == numpy.float32
    assert numpy.array_equal(x, accelerometry(10.0, rate, seed=3, tone_hz=5.0).read())
    assert not numpy.array_equal(x, accelerometry(10.0, rate, seed=4, tone_hz=5.0).read())
    assert abs(float(x[2].mean()) - 1.0) < 0.05
    spectrum = numpy.abs(numpy.fft.rfft(x[0] - x[0].mean()))
    assert abs(numpy.argmax(spectrum) * rate / x.shape[1] - 5.0) <= rate / x.shape[1]
