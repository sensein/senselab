"""Deterministic synthetic audio for tests: tones, noise and chirps, written as PCM WAV."""

from collections.abc import Sequence
from pathlib import Path

import numpy
import soundfile

from senselab_core.kernel.signals import ACCEL_TYPE, AUDIO_GROUP, Accelerometry, Audio, ChannelInfo, RegularGroup
from senselab_core.runtime.audio_io import READER


def _frames(duration_s: float, sampling_rate: int) -> int:
    return round(duration_s * sampling_rate)


def tone(
    freq_hz: float, *, duration_s: float, sampling_rate: int = 16_000, channels: int = 1, amplitude: float = 0.5
) -> Audio:
    """Return a sine tone of `freq_hz` as float32 in `[-1, 1]`, shape `(channels, samples)`, identical in each channel.

    Raises:
        ValueError: if `amplitude` is outside `[0, 1]`.
    """
    if not 0.0 <= amplitude <= 1.0:
        raise ValueError(f"amplitude must lie in [0, 1], got {amplitude}")
    t = numpy.arange(_frames(duration_s, sampling_rate)) / sampling_rate
    wave = (amplitude * numpy.sin(2 * numpy.pi * freq_hz * t)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(wave, (channels, 1)), sampling_rate)


TONE_BASE_HZ = 110.0
"""The frequency of the first tone of a `tone_set`, in the speech band."""
TONE_STEP_HZ = 7.0
"""The frequency step between consecutive tones of a `tone_set`."""


def tone_set(count: int, durations_s: Sequence[float], *, amplitude: float) -> list[Audio]:
    """Return `count` mono tones, the i-th at `TONE_BASE_HZ + i * TONE_STEP_HZ` for `durations_s[i % len]` seconds."""
    return [
        tone(TONE_BASE_HZ + i * TONE_STEP_HZ, duration_s=durations_s[i % len(durations_s)], amplitude=amplitude)
        for i in range(count)
    ]


def noise(*, duration_s: float, sampling_rate: int = 16_000, seed: int = 0) -> Audio:
    """Return mono Gaussian noise of standard deviation 0.1, clipped to `[-1, 1]`; deterministic in `seed`."""
    rng = numpy.random.default_rng(seed)
    wave = numpy.clip(rng.standard_normal(_frames(duration_s, sampling_rate)) * 0.1, -1.0, 1.0)
    return Audio.from_array(wave.astype(numpy.float32).reshape(1, -1), sampling_rate)


def chirp(f0_hz: float, f1_hz: float, *, duration_s: float, sampling_rate: int = 16_000) -> Audio:
    """Return a mono linear chirp sweeping from `f0_hz` to `f1_hz` at amplitude 0.5, float32."""
    t = numpy.arange(_frames(duration_s, sampling_rate)) / sampling_rate
    phase = 2 * numpy.pi * (f0_hz * t + (f1_hz - f0_hz) / (2 * duration_s) * t**2)
    wave = 0.5 * numpy.sin(phase)
    return Audio.from_array(wave.astype(numpy.float32).reshape(1, -1), sampling_rate)


def write_wav(audio: Audio, path: Path) -> Path:
    """Write `audio` to `path` as 16-bit PCM WAV and return `path`."""
    group = audio.groups[AUDIO_GROUP]
    if not isinstance(group, RegularGroup):
        raise TypeError(f"audio group must be a RegularGroup, got {type(group).__name__}")
    soundfile.write(path, group.read(reader=READER).T, int(group.sampling_rate), subtype="PCM_16", format="WAV")
    return path


ACCEL_AXES = ("x", "y", "z")
"""The axes of synthetic accelerometry; gravity lies on the last."""
ACCEL_NOISE_G = 0.01
"""The standard deviation, in g, of the Gaussian noise on each synthetic axis."""
ACCEL_TONE_G = 0.1
"""The amplitude, in g, of the optional tone on the first synthetic axis."""


def accelerometry(  # noqa: PLR0913 - one argument per property of the synthetic recording
    seconds: float,
    rate: float,
    seed: int = 0,
    tone_hz: float | None = None,
    noise_g: float = ACCEL_NOISE_G,
    step_g: float | None = None,
) -> Accelerometry:
    """Return `seconds` of three-axis accelerometry in g at `rate` Hz: 1 g on z, seeded noise, an optional tone on x.

    With `step_g` every sample is rounded to a multiple of it, as a converter of that resolution reports it.
    """
    rng = numpy.random.default_rng(seed)
    t = numpy.arange(round(seconds * rate)) / rate
    data = rng.standard_normal((len(ACCEL_AXES), t.size)) * noise_g
    data[-1] += 1.0
    if tone_hz is not None:
        data[0] += ACCEL_TONE_G * numpy.sin(2 * numpy.pi * tone_hz * t)
    if step_g is not None:
        data = numpy.round(data / step_g) * step_g
    channels = tuple(ChannelInfo(name=a, type=ACCEL_TYPE, units="g") for a in ACCEL_AXES)
    return Accelerometry.from_group(
        RegularGroup(channels=channels, sampling_rate=rate, data=data.astype(numpy.float32))
    )
