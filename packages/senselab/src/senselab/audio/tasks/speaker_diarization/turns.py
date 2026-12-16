"""The speaker-turn wire form the diarization workers share: `intervals@3.0` of turns on a model's frame grid.

Imports are stdlib, numpy and `senselab_worker`, so an isolated worker can place it.
"""

from fractions import Fraction
from typing import Any

import numpy
from senselab_worker.units import NS_PER_S

Turns = list[tuple[str, float, float]]
"""Speaker turns as `(label, start_s, end_s)`."""


def frame_step_ns(step_samples: int, rate: int) -> int:
    """Return a frame step of `step_samples` at `rate` Hz in ns, to the nearest ns."""
    return round(Fraction(step_samples * NS_PER_S, rate))


def intervals(turns: Turns, clock_id: str, duration_ns: int, step_ns: int) -> dict[str, Any]:
    """Return the `intervals@3.0` wire form of `turns` on a `step_ns` grid, by start, times clamped to `duration_ns`."""
    ordered = sorted(turns, key=lambda turn: (turn[1], turn[2], turn[0]))
    start = [min(duration_ns, max(0, round(s * NS_PER_S))) for _, s, _ in ordered]
    end = [min(duration_ns, max(b, round(e * NS_PER_S))) for b, (_, _, e) in zip(start, ordered)]
    return {
        "format": "intervals@3.0",
        "start_ns": numpy.array(start, dtype=numpy.int64),
        "end_ns": numpy.array(end, dtype=numpy.int64),
        "label": numpy.array([label for label, _, _ in ordered], dtype=str),
        "clock_id": clock_id,
        "time_step_ns": step_ns,
    }
