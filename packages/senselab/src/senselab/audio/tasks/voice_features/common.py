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

INIT_KEYS = frozenset({"stub", "device", "array_dir", "model", "companions"})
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
        ValueError: on a key `INIT_KEYS` lacks, or a `model` (a call of these backends names none).
    """
    unknown = sorted(init.keys() - INIT_KEYS)
    if unknown:
        raise ValueError(f"{who} init takes only {sorted(INIT_KEYS)}, got {unknown}")
    if init.get("model") is not None:
        raise ValueError(f"{who} takes no model, got {init['model']!r}")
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


def events_wire(
    times_s: Sequence[float], values: Sequence[float] | None, clock_id: str, step_ns: int
) -> dict[str, Any]:
    """Return the `events@2.0` wire form of instants at `times_s`, in seconds, with one `value` per instant.

    Labels are the instants' row numbers; `values` is None for instants with no value.
    """
    return {
        "format": "events@2.0",
        "time_ns": numpy.array([ns_of(t) for t in times_s], dtype=numpy.int64),
        "label": numpy.arange(len(times_s), dtype=numpy.int64),
        "value": None if values is None else numpy.asarray(values, dtype=numpy.float64),
        "clock_id": clock_id,
        "time_step_ns": step_ns,
    }


def ns_of(seconds: float) -> int:
    """Return `seconds` in whole ns, to the nearest ns."""
    return round(seconds * NS_PER_S)


def recording_wire(
    groups: Mapping[str, tuple[numpy.ndarray, Mapping[str, numpy.ndarray]]],
    units: Mapping[str, str],
    anchor: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the `recording@3.0` wire form of irregular `groups` on `anchor`'s clock.

    Each group is `(frame times in seconds, {channel: values})`; a channel's unit is `units[channel]`, its values NaN
    where the frame has none, and the times are held in whole ns.
    """
    return {
        "format": "recording@3.0",
        "groups": {
            name: {
                "channels": [
                    {"name": c, "type": TRACK_CHANNEL_TYPE, "units": units[c], "placement": None, "reference": None}
                    for c in channels
                ],
                "timestamps_ns": numpy.array([ns_of(t) for t in times], dtype=numpy.int64),
                "data": numpy.vstack([numpy.asarray(v, dtype=numpy.float64) for v in channels.values()]),
            }
            for name, (times, channels) in groups.items()
        },
        "anchor": dict(anchor),
    }
