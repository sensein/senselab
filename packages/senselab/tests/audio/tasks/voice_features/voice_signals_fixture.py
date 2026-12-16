"""The synthetic voices the 1.x goldens of the voice features were taken on; numpy only."""

from collections.abc import Callable, Sequence

import numpy

RATE = 16_000
SECONDS = 2.0
F0_START_HZ = 120.0
F0_END_HZ = 140.0
FORMANTS_HZ = (500.0, 1500.0, 2500.0)
PAUSE_S = (0.8, 1.1)
SEED = 7
NOISE = 0.01
PEAK = 0.5


def voiced(seconds: float = SECONDS) -> numpy.ndarray:
    """Return harmonics of a gliding f0 shaped by three formants, a pause in the middle, plus a little noise."""
    n = round(seconds * RATE)
    t = numpy.arange(n) / RATE
    f0 = F0_START_HZ + (F0_END_HZ - F0_START_HZ) * t / seconds
    phase = 2.0 * numpy.pi * numpy.cumsum(f0) / RATE
    x: numpy.ndarray = numpy.zeros(n)
    for k in range(1, int(RATE / 2 / F0_END_HZ)):
        gain = sum(numpy.exp(-0.5 * ((k * f0 - f) / 200.0) ** 2) for f in FORMANTS_HZ) / k
        x += gain * numpy.sin(k * phase)
    x[(t >= PAUSE_S[0]) & (t < PAUSE_S[1])] = 0.0
    x = PEAK * x / numpy.abs(x).max()
    x += NOISE * numpy.random.default_rng(SEED).standard_normal(n)
    return numpy.asarray(x, dtype=numpy.float32)


EXCURSION_SECONDS = 3.0
EXCURSION_LENGTH_S = 0.12
EXCURSION_RESONANCES_HZ = ((700.0, 80.0), (1200.0, 100.0), (2500.0, 150.0))
"""The centre and bandwidth of each formant resonator of the pulse-train voice."""
JITTER = 0.01
GLOTTAL_TILT = 0.97
SNR_DB = 35.0
PULSE_PEAK = 0.5
EXCURSIONS = {
    "120 to 330": (120.0, 330.0, 1.4),
    "120 to 62": (120.0, 62.0, 2.86),
    "220 to 100": (220.0, 100.0, 1.4),
}
"""Each excursion: the f0 of the voice, the f0 of the brief excursion and when it starts, in seconds."""


def iir(b: Sequence[float], a: Sequence[float], x: numpy.ndarray) -> numpy.ndarray:
    """Return `x` through the filter `b / a`, `a[0]` being 1, as `scipy.signal.lfilter` (direct form II transposed)."""
    order = max(len(a), len(b)) - 1
    num = [*b, *[0.0] * (order + 1 - len(b))]
    den = [*a, *[0.0] * (order + 1 - len(a))]
    state = [0.0] * (order + 1)
    out = numpy.empty(len(x), dtype=numpy.float64)
    for i, value in enumerate(x.tolist()):
        y = num[0] * value + state[0]
        for k in range(order):
            state[k] = state[k + 1] + num[k + 1] * value - den[k + 1] * y
        out[i] = y
    return out


def resonator(centre: float, bandwidth: float) -> tuple[list[float], list[float]]:
    """Return the numerator and denominator of the two-pole resonator at `centre` Hz of `bandwidth` Hz."""
    r = numpy.exp(-numpy.pi * bandwidth / RATE)
    theta = 2.0 * numpy.pi * centre / RATE
    return [float(1 - 2 * r * numpy.cos(theta) + r * r)], [1.0, float(-2.0 * r * numpy.cos(theta)), float(r * r)]


def pulse_voice(
    period_at: Callable[[float], float], seed: int = 0, seconds: float = EXCURSION_SECONDS
) -> numpy.ndarray:
    """Return an impulse train with 1% period jitter through three formant resonators, a glottal tilt and noise.

    `period_at(t)` is the glottal period in seconds at time `t`; pulses sit at fractional sample positions.
    """
    rng = numpy.random.default_rng(seed)
    n = round(seconds * RATE)
    source = numpy.zeros(n + 4)
    t = 0.0
    while t < seconds - 0.01:
        position = t * RATE
        i, fraction = int(position), position - int(position)
        source[i] += 1 - fraction
        source[i + 1] += fraction
        t += period_at(t) * (1 + JITTER * rng.standard_normal())
    x = iir([1.0], [1.0, -GLOTTAL_TILT], source[:n])
    for centre, bandwidth in EXCURSION_RESONANCES_HZ:
        x = iir(*resonator(centre, bandwidth), x)
    x = PULSE_PEAK * x / numpy.abs(x).max()
    x = x + rng.standard_normal(n) * numpy.std(x) * 10.0 ** (-SNR_DB / 20.0)
    return numpy.asarray(x, dtype=numpy.float32)


def excursion(name: str, seed: int = 0) -> numpy.ndarray:
    """Return the voice of `EXCURSIONS[name]`: steady at its f0 with a brief excursion of 0.12 s."""
    base, brief, start = EXCURSIONS[name]
    return pulse_voice(lambda t: 1.0 / (brief if start <= t < start + EXCURSION_LENGTH_S else base), seed)
