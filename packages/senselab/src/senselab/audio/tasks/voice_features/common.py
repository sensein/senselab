"""What the voice-feature workers share: feature choice, the loaded state and the wire forms of their outputs.

Imports are stdlib, numpy and `senselab_worker`, so a backend's isolated env needs nothing else.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy
from senselab_worker.faults import UnsupportedInput
from senselab_worker.units import NS_PER_S

INIT_KEYS = frozenset({"stub", "device", "array_dir", "model"})
NOT_MEASURED: dict[str, Any] = {
    "format": "absent@1.0",
    "cause_class": "content",
    "cause": "not-measured",
    "source": None,
}
"""The wire form of an output the call did not ask for: the other of `summary` and `track`."""
PITCH_PERIODS = 3
SEARCH_FLOOR_HZ = 50.0
MIN_INPUT_NS = round(PITCH_PERIODS * NS_PER_S / SEARCH_FLOOR_HZ)
"""The shortest audio either backend takes: Praat's pitch window, three periods of the lowest f0 searched."""
TRACK_CHANNEL_TYPE = "voice"
WHOLE = "recording"
"""The label of the one interval a summary holds."""


@dataclass(frozen=True)
class State:
    """A loaded backend: its engine, a stub or the library's."""

    engine: Any  # noqa: ANN401 - a stub engine or a library engine


def check_init(init: Mapping[str, Any], who: str) -> bool:
    """Return whether `init` asks for the stub engine.

    Raises:
        ValueError: on a key `INIT_KEYS` lacks, or a `model` (these backends load none).
    """
    unknown = sorted(init.keys() - INIT_KEYS)
    if unknown:
        raise ValueError(f"{who} init takes only {sorted(INIT_KEYS)}, got {unknown}")
    if init.get("model") is not None:
        raise ValueError(f"{who} loads no model, got {init['model']!r}")
    return bool(init.get("stub"))


def chosen(features: Sequence[str] | None, offered: Sequence[str], who: str) -> tuple[str, ...]:
    """Return the requested features in the order asked, or all `offered` when None.

    Raises:
        UnsupportedInput: if a feature is not among those `who` offers.
    """
    if features is None:
        return tuple(offered)
    unknown = [f for f in features if f not in offered]
    if unknown:
        raise UnsupportedInput(f"{who} does not offer {unknown}; it offers {list(offered)}")
    return tuple(features)


def duration_ns(frames: int, rate: float) -> int:
    """Return the duration of `frames` samples at `rate` Hz in whole ns, rounded down."""
    return math.floor(Fraction(frames) * NS_PER_S / Fraction(rate))


def intervals_wire(  # noqa: PLR0913 - the columns, their values, and where the one interval sits
    names: Sequence[str], units: Sequence[str], values: Sequence[float], clock_id: str, length_ns: int, step_ns: int
) -> dict[str, Any]:
    """Return the `intervals@3.0` wire form of one interval `[0, length_ns)` holding `values` in columns `names`."""
    return {
        "format": "intervals@3.0",
        "start_ns": numpy.array([0], dtype=numpy.int64),
        "end_ns": numpy.array([length_ns], dtype=numpy.int64),
        "label": numpy.array([WHOLE], dtype=str),
        "clock_id": clock_id,
        "time_step_ns": step_ns,
        "value_names": list(names),
        "value_units": list(units),
        "values": numpy.asarray(values, dtype=numpy.float64).reshape(1, -1),
    }


def track_wire(name: str, unit: str, samples: numpy.ndarray, rate: float) -> dict[str, Any]:
    """Return the `regular-group@3.0` wire form of the one-channel track `samples` at `rate` Hz."""
    return {
        "format": "regular-group@3.0",
        "channels": [{"name": name, "type": TRACK_CHANNEL_TYPE, "units": unit, "placement": None, "reference": None}],
        "sampling_rate": float(rate),
        "data": numpy.asarray(samples, dtype=numpy.float32).reshape(1, -1),
        "source": None,
        "source_stamp": None,
        "decoded": None,
    }


def grid_length(frames: int, rate: float, hop_s: float) -> int:
    """Return how many instants `k * hop_s`, `k >= 0`, lie inside `frames` samples at `rate` Hz (at least one)."""
    return max(1, math.ceil(Fraction(frames) / Fraction(rate) / Fraction(hop_s)))


def on_grid(times: numpy.ndarray, values: numpy.ndarray, hop_s: float, count: int) -> numpy.ndarray:
    """Return `values` of frames at `times` as `count` samples at `k * hop_s`: each is its nearest frame's, 0 outside.

    A frame covers half a frame step either side of its time.
    """
    if times.size == 0:
        return numpy.zeros(count)
    step = float(times[1] - times[0]) if times.size > 1 else hop_s
    at = numpy.arange(count) * hop_s
    nearest = numpy.clip(numpy.rint((at - times[0]) / step).astype(numpy.int64), 0, times.size - 1)
    inside = numpy.abs(at - times[nearest]) <= step / 2.0
    return numpy.where(inside, values[nearest], 0.0)
