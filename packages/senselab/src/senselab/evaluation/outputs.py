"""What any output holds, whatever tool gave it: its numbers, its times, and how far it is from another output."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

import numpy
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.results import Events, Intervals, Metric, Transcript
from senselab_core.kernel.signals import BlobStamp, IrregularGroup, RegularGroup
from senselab_core.runtime.audio_io import READER

from senselab.evaluation.scoring import kernel_value

DERIVED = frozenset({"anchor", "blob", "clock_id", "identity", "source"})
"""The fields of a kernel value that name its file, its clock or its content, which is compared itself."""

ABOUT_INPUT = frozenset({"extent", "length", "text", "time_step_ns"})
"""The other fields of a kernel value that say which recording it is of, not what the tool answered."""


class NotComparable(TypeError):
    """An output is of a type whose values cannot be told apart."""


@dataclass(frozen=True)
class Column:
    """Numbers of an output under one name, with their unit; `may_miss` when their type gives NaN the sense missing."""

    name: str
    unit: str | None
    values: numpy.ndarray
    may_miss: bool = False


@dataclass(frozen=True)
class Times:
    """The first start and the last end of a value's times, and the step they are given at, in ns."""

    start_ns: int
    end_ns: int
    step_ns: int


def kernel_values(value: object) -> object:
    """Return `value` with each wire form in its mappings and lists as the kernel value it stands for."""
    found = kernel_value(value)
    if isinstance(found, Mapping):
        return {k: kernel_values(v) for k, v in found.items()}
    return [kernel_values(v) for v in found] if isinstance(found, list | tuple) else found


def _parts(value: object) -> Mapping[str, object] | None:
    """Return the named parts of a kernel value, dataclass, mapping or sequence, None for any other value."""
    if isinstance(value, Frozen):
        return {name: getattr(value, name) for name in type(value).model_fields}
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): v for k, v in value.items()}
    return {str(i): v for i, v in enumerate(value)} if isinstance(value, list | tuple) else None


def _numbers(value: object) -> numpy.ndarray | None:
    """Return a number, an array of them or a flat list of them as an array, None for anything else."""
    if not isinstance(value, int | float | list | tuple) and not hasattr(value, "__array__"):
        return None
    if isinstance(value, list | tuple) and not all(isinstance(v, int | float) for v in value):
        return None
    found = numpy.asarray(value)
    return found if found.dtype.kind in "iuf" and found.size else None


def _samples(group: RegularGroup | IrregularGroup) -> numpy.ndarray:
    return group.read(reader=READER) if isinstance(group, RegularGroup) else group.data


def columns(value: object, name: str = "output") -> Iterator[Column]:
    """Yield the numbers `value` holds, by column with its declared unit where its type has one."""
    if isinstance(value, Intervals):
        if value.values is not None:
            named = zip(value.value_names, value.value_units, value.values.T, strict=True)
            yield from (Column(n, unit, held, may_miss=True) for n, unit, held in named)
    elif isinstance(value, Events):
        if value.value is not None:
            yield Column(name, None, value.value, may_miss=True)
    elif isinstance(value, RegularGroup | IrregularGroup):
        yield from (
            Column(c.name, c.units, x, may_miss=True) for c, x in zip(value.channels, _samples(value), strict=True)
        )
    elif isinstance(value, Metric):
        yield Column(value.name, value.unit, numpy.asarray([value.value]))
    elif (numbers := _numbers(value)) is not None:
        yield Column(name, None, numbers.reshape(-1))
    else:
        for part, held_part in (_parts(value) or {}).items():
            yield from columns(held_part, name if isinstance(value, list | tuple) else part)


def times(value: object, step_ns: int = 0) -> Iterator[Times]:
    """Yield the times `value` holds on a clock: of every kernel value that declares its clock fields."""
    parts = _parts(value) or {}
    if isinstance(value, Frozen):
        step_ns = getattr(value, "time_step_ns", None) or step_ns
    if isinstance(value, Frozen) and (names := getattr(value, "clock_fields", ())):
        held = [numpy.atleast_1d(parts[n]) for n in names]
        if held[0].size:
            yield Times(int(min(h.min() for h in held)), int(max(h.max() for h in held)), step_ns)
        return
    for part in parts.values():
        yield from times(part, step_ns)


def difference(first: object, second: object, skip: frozenset[str] = frozenset()) -> float | None:
    """Return the largest difference between the numbers of two outputs, 0 when they are the same.

    None when anything but a number differs, such as a text, a label, a count of rows or which values are missing. Of a
    file, only the content is compared, not the path. The kernel fields named in `skip` are not compared, and with
    `skip` two transcripts are compared by their text alone.

    Raises:
        NotComparable: the outputs hold a value of a type that defines no equality.
    """
    if type(first) is not type(second):
        return None
    one, other = _told(first, skip), _told(second, skip)
    parts, others = _parts(one), _parts(other)
    if (numbers := _numbers(one)) is not None:
        return _apart(numbers, _numbers(other))
    if parts is None or others is None:
        return 0.0 if _equal(one, other) else None
    if parts.keys() != others.keys():
        return None
    unread = skip | DERIVED if isinstance(one, Frozen) else frozenset()
    found = [difference(part, others[name], skip) for name, part in parts.items() if name not in unread]
    known = [f for f in found if f is not None]
    return max(known, default=0.0) if len(known) == len(found) else None


def _told(value: object, skip: frozenset[str]) -> object:
    """Return what of a value is compared: of a file its content, of samples those decoded, with `skip` only a text."""
    if isinstance(value, BlobStamp):
        return value.content
    if isinstance(value, RegularGroup):
        return {"channels": value.channels, "sampling_rate": value.sampling_rate, "samples": _samples(value)}
    return value.content if skip and isinstance(value, Transcript) else value


def _equal(first: Any, second: Any) -> bool:  # noqa: ANN401 - whatever a tool gave
    if isinstance(first, numpy.ndarray):
        return numpy.array_equal(first, second)
    if vars(object)["__eq__"] is type(first).__eq__ and first is not second:
        raise NotComparable(f"two values of type {type(first).__name__} cannot be compared")
    return bool(first == second)


def _apart(first: numpy.ndarray, second: numpy.ndarray | None) -> float | None:
    """Return the largest difference of two arrays, None when their shapes or the places of their NaN differ."""
    if second is None or first.shape != second.shape:
        return None
    one, other = first.astype(float), second.astype(float)
    differ = (first != second) & ~(numpy.isnan(one) & numpy.isnan(other))
    if not differ.any():
        return 0.0
    apart = float(numpy.abs(one[differ] - other[differ]).max())
    return None if numpy.isnan(apart) else apart
