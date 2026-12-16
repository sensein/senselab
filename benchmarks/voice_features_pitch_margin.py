"""Measure the margin `m` by which the f0 range is widened past the voiced frames of the wide pitch pass.

Usage::

    python benchmarks/voice_features_pitch_margin.py

Run it in an environment with numpy, scipy and praat-parselmouth. For each synthetic voice and each candidate `m` it
derives the narrowed range of the wide pass (the 1.x rule), widens it to `min_voiced / m` and `max_voiced * m` inside
the search range, runs pitch pass 2 over it, and counts the frames the wide pass found voiced that pass 2 lost or put
more than `FACTOR` from the wide value. Frames within `EDGE` seconds of a jump of the true f0 are not compared: the
analysis window there holds two f0. The smallest `m` of `MARGINS` with no lost and no displaced frame, for pass 2 by
autocorrelation (the summary) and by cross-correlation (the tracks), is the default `pitch_range_margin`.
"""

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path

import numpy
import parselmouth

SIGNALS = Path(__file__).resolve().parent.parent / "packages/senselab/tests/audio/tasks/voice_features"
SEARCH = (50.0, 600.0)
STEP_S = 0.005
FACTOR = 1.8
MARGINS = (1.0, 1.05, 1.1, 1.2)
SEEDS = range(8)
EDGE_S = 0.015
PERCENTILES = (5.0, 75.0, 95.0)
FLOOR_DIVISOR, CEILING_MULTIPLIERS, PINNED_RATIO = 1.5, (2.5, 1.5), 2.0


def _fixture() -> object:
    spec = importlib.util.spec_from_file_location("voice_signals_fixture", SIGNALS / "voice_signals_fixture.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["voice_signals_fixture"] = module
    spec.loader.exec_module(module)
    return module


def narrowed(voiced: numpy.ndarray) -> tuple[float, float]:
    """Return 1.x's narrowed range of the voiced frames of the wide pass."""
    low, upper_quartile, high = numpy.percentile(voiced, PERCENTILES)
    if high < PINNED_RATIO * SEARCH[0]:
        return SEARCH
    return (
        max(SEARCH[0], low / FLOOR_DIVISOR),
        min(SEARCH[1], max(upper_quartile * CEILING_MULTIPLIERS[0], high * CEILING_MULTIPLIERS[1])),
    )


def _steady(f0: float) -> Callable[[float], float]:
    return lambda t: 1.0 / f0


def _glide(start: float, end: float, seconds: float) -> Callable[[float], float]:
    return lambda t: 1.0 / (start * (end / start) ** (t / seconds))


def _intonation(f0: float, seconds: float) -> Callable[[float], float]:
    return lambda t: 1.0 / (f0 * (1 + 0.3 * numpy.sin(2 * numpy.pi * t * 2 / seconds)))


def signals(fixture: object, seed: int) -> dict[str, tuple[numpy.ndarray, tuple[float, float] | None]]:
    """Return each voice, drawn with `seed`, with the times its true f0 jumps, if it does."""
    base: Callable[..., numpy.ndarray] = fixture.pulse_voice  # type: ignore[attr-defined]

    def voice(period_at: Callable[[float], float]) -> numpy.ndarray:
        return base(period_at, seed)

    seconds = fixture.EXCURSION_SECONDS  # type: ignore[attr-defined]
    length = fixture.EXCURSION_LENGTH_S  # type: ignore[attr-defined]
    out: dict[str, tuple[numpy.ndarray, tuple[float, float] | None]] = {}
    for name, (_, _, start) in fixture.EXCURSIONS.items():  # type: ignore[attr-defined]
        out[f"excursion {name}"] = (fixture.excursion(name, seed), (start, start + length))
    for f0 in (80.0, 100.0, 120.0, 220.0, 300.0, 400.0):
        out[f"steady {f0:g}"] = (voice(_steady(f0)), None)
    for a, b in ((110.0, 220.0), (200.0, 400.0)):
        out[f"glide {a:g}-{b:g}"] = (voice(_glide(a, b, seconds)), None)
    for f0 in (120.0, 220.0):
        out[f"intonation {f0:g}"] = (voice(_intonation(f0, seconds)), None)
    state = {"i": 0}

    def creaky(_: float) -> float:
        state["i"] += 1
        return (1 / 50.0 if state["i"] % 2 else 1 / 70.0) * (
            1 + 0.05 * numpy.random.default_rng(state["i"]).standard_normal()
        )

    out["creaky 50/70"] = (voice(creaky), None)
    return out


def main() -> None:
    """Print one row per voice, pass-2 method and margin, then the failing signals per margin."""
    fixture = _fixture()
    rate = int(fixture.RATE)  # type: ignore[attr-defined]
    rows = []
    for seed, (name, (x, edges)) in ((s, item) for s in SEEDS for item in signals(fixture, s).items()):
        snd = parselmouth.Sound(x.astype(numpy.float64), rate)
        for method in ("ac", "cc"):
            make = getattr(snd, f"to_pitch_{method}")
            wide = make(time_step=STEP_S, pitch_floor=SEARCH[0], pitch_ceiling=SEARCH[1])
            times, frames = numpy.asarray(wide.xs()), wide.selected_array["frequency"]
            voiced = frames[frames > 0]
            if not voiced.size:
                continue
            floor0, ceiling0 = narrowed(voiced)
            keep = frames > 0
            if edges:
                keep &= ~((numpy.abs(times - edges[0]) <= EDGE_S) | (numpy.abs(times - edges[1]) <= EDGE_S))
            for m in MARGINS:
                floor = max(SEARCH[0], min(floor0, voiced.min() / m))
                ceiling = min(SEARCH[1], max(ceiling0, voiced.max() * m))
                second = make(time_step=STEP_S, pitch_floor=floor, pitch_ceiling=ceiling)
                t2, f2 = numpy.asarray(second.xs()), second.selected_array["frequency"]
                k = numpy.clip(numpy.searchsorted(t2, times), 1, t2.size - 1)
                k = numpy.where(numpy.abs(t2[k - 1] - times) <= numpy.abs(t2[k] - times), k - 1, k)
                chosen = keep & (numpy.abs(t2[k] - times) <= STEP_S)
                got, want = f2[k][chosen], frames[chosen]
                ratio = got[got > 0] / want[got > 0]
                rows.append(
                    (
                        f"{name} seed {seed}",
                        method,
                        m,
                        int(chosen.sum()),
                        int((got == 0).sum()),
                        int(((ratio > FACTOR) | (ratio < 1 / FACTOR)).sum()),
                        floor,
                        ceiling,
                    )
                )
    print("signal | pass 2 | m | compared | lost | displaced | floor | ceiling (rows with a lost or displaced frame)")
    for r in rows:
        if r[4] or r[5]:
            print(" | ".join(f"{c:g}" if isinstance(c, float) else str(c) for c in r))
    for method in ("ac", "cc"):
        print(
            method,
            f"voices failing per m, of {len(rows) // (2 * len(MARGINS))}:",
            {m: sum(1 for r in rows if r[1] == method and r[2] == m and (r[4] or r[5])) for m in MARGINS},
        )


if __name__ == "__main__":
    main()
