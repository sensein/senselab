"""The synthetic voiced signal the 1.x goldens of the voice features were taken on; numpy only."""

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
