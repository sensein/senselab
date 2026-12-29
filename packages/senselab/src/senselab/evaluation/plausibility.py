"""Hints that an output cannot be right, read from what its type declares and never from which tool gave it."""

import functools
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy
import soundfile
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Dataset, FileInput, Record, StoredInput
from senselab_core.kernel.results import Intervals, Metric
from senselab_core.kernel.signals import Recording, RegularGroup

from senselab.evaluation.conditions import SETTINGS
from senselab.evaluation.outputs import ABOUT_INPUT, Apart, Column, columns, difference, is_empty, times
from senselab.evaluation.scoring import guarded, kernel_value

NS = 1_000_000_000
"""Nanoseconds in a second."""
COUNT = "count"
"""The unit of a number of things."""

FlagKind = Literal[
    "time_outside_recording",
    "value_outside_range",
    "no_value",
    "never_measured",
    "same_answer",
    "no_reason",
    "unchecked",
]
"""What a flag points at. `unchecked`: the output could not be read for the others."""

Ranges = Mapping[str, tuple[float | None, float | None]]
"""The lowest and highest value allowed, by the name of a column or by its unit; None for no bound."""


@dataclass(frozen=True)
class FlagRow:
    """A hint to look at an output of `tool`, for one `recording` or, with None, over all of them."""

    tool: str
    recording: str | None
    kind: FlagKind
    message: str


def listed(names: Iterable[str]) -> str:
    """Return the first `max_names` of `names`, and how many more there are."""
    held = list(dict.fromkeys(names))
    shown, more = held[: SETTINGS["max_names"]], len(held) - SETTINGS["max_names"]
    return ", ".join(shown) + (f" and {more} more" if more > 0 else "")


def duration_s(record: Record, dataset: Dataset) -> float | None:
    """Return the length of the longest sound `record` holds, else its sidecar's `duration_s`, else None.

    A stored output is not opened for it.
    """
    found = [
        length
        for ref in record.inputs.values()
        if not isinstance(ref, StoredInput)
        and (length := _file_s(dataset.locate(ref.path)) if isinstance(ref, FileInput) else _value_s(ref.value))
    ]
    given = record.sidecar.get("duration_s")
    return max(found, default=float(given) if isinstance(given, int | float) else None)


def _file_s(path: str) -> float | None:
    try:
        header = soundfile.info(path)
    except (soundfile.LibsndfileError, OSError):
        return None
    return float(header.frames / header.samplerate)


def _value_s(value: object) -> float | None:
    held = kernel_value(value)
    groups = held.groups.values() if isinstance(held, Recording) else [held]
    return max((g.frames / g.sampling_rate for g in groups if isinstance(g, RegularGroup)), default=None)


def implausible(value: object, length_s: float | None, ranges: Ranges, slack_steps: float) -> dict[FlagKind, str]:
    """Return what is implausible about one output, by kind, each with a message.

    Args:
        value: The output.
        length_s: The recording's length; None when it is not known, and times are then not checked.
        ranges: The values allowed by name or unit.
        slack_steps: How many of its own time steps a time may lie outside the recording.
    """
    try:
        held = list(columns(value))
        found: dict[FlagKind, str | None] = {
            "time_outside_recording": None if length_s is None else _outside_recording(value, length_s, slack_steps),
            "value_outside_range": _outside_range(held, ranges),
            "no_value": _without_value(held),
        }
    except Exception as error:  # noqa: BLE001 - an output of any type, whose check stops no other
        return {"unchecked": f"its values could not be read: {type(error).__name__}"}
    return {kind: message for kind, message in found.items() if message}


def _outside_recording(value: object, length_s: float, slack_steps: float) -> str | None:
    end, worst = math.ceil(length_s * NS), 0.0
    for held in times(value):
        slack = slack_steps * held.step_ns
        worst = max(worst, held.end_ns - end - slack, -held.start_ns - slack)
    if not worst:
        return None
    first, last = min(t.start_ns for t in times(value)), max(t.end_ns for t in times(value))
    return f"times from {first / NS:.4g} to {last / NS:.4g} s, in a recording of {length_s:.4g} s"


def _outside_range(held: Sequence[Column], ranges: Ranges) -> str | None:
    said = []
    for column in held:
        low, high = ranges.get(column.name) or ranges.get(column.unit or "") or (None, None)
        finite = column.values[numpy.isfinite(column.values)]
        outside = finite[
            ((finite < low) if low is not None else False) | ((finite > high) if high is not None else False)
        ]
        if outside.size:
            bounds = f"{'-inf' if low is None else f'{low:g}'} to {'inf' if high is None else f'{high:g}'}"
            said.append(
                f"{column.name} has {outside.size} of {finite.size} values outside {bounds}"
                f"{f' {column.unit}' if column.unit else ''}, as far as {outside[numpy.abs(outside).argmax()]:.4g}"
            )
    return "; ".join(said[: SETTINGS["max_names"]]) or None


def _without_value(held: Sequence[Column]) -> str | None:
    """Return which columns hold NaN or an infinity though their type does not give NaN the sense missing."""
    broken = [c.name for c in held if not c.may_miss and not numpy.isfinite(c.values).all()]
    return f"NaN or an infinity in {listed(broken)}, with no reason given" if broken else None


def _missing(column: Column) -> bool:
    return column.may_miss and bool(column.values.size) and bool(numpy.isnan(column.values).all())


def _counts_none(column: Column) -> bool:
    return column.unit == COUNT and bool(column.values.size) and not numpy.nan_to_num(column.values).any()


def unmeasured(value: object) -> tuple[str, ...]:
    """Return the columns of `value` whose every value is given as missing.

    It is no flag: a recording may not allow a measure, such as one of a kind of row it has none of.
    """
    return tuple(dict.fromkeys(c.name for c in columns(value) if _missing(c)))


def never_measured(values: Sequence[object], fewest: int) -> bool:
    """Whether at least `fewest` of `values` have numbers, and every one is missing in all of those.

    A count of 0 beside a missing column says the same and is no measurement.
    """
    held = [found for value in values if (found := [c for c in columns(value) if c.values.size])]
    return len(held) >= fewest and all(
        any(map(_missing, found)) and all(_missing(c) or _counts_none(c) for c in found) for found in held
    )


def same_answer(values: Sequence[object], fewest: int) -> bool:
    """Whether at least `fewest` outputs are all the same, but for what they say of their recording.

    An answer that can well be right for a whole set is none: nothing found, a count of 0, or one label, as of a
    language.
    """
    if len(values) < fewest or _may_hold_for_all(values[0]):
        return False
    return all(guarded(functools.partial(difference, values[0], other, ABOUT_INPUT)) == Apart() for other in values[1:])


def _may_hold_for_all(value: object) -> bool:
    """Whether `value` is nothing, a count of 0, a yes or no, or a label, alone or as each part of a mapping or list."""
    if isinstance(value, Mapping | list | tuple):
        held = value.values() if isinstance(value, Mapping) else value
        return all(_may_hold_for_all(part) for part in held)
    if isinstance(value, Metric):
        return value.unit == COUNT and value.value == 0
    if isinstance(value, str):
        return len(value.split()) <= 1
    if isinstance(value, Intervals) and value.values is not None and value.values.size:
        return all(_missing(c) or _counts_none(c) for c in columns(value))
    counted = isinstance(value, int | numpy.integer) and value == 0
    return counted or isinstance(value, bool | numpy.bool_ | Absent) or is_empty(value)
