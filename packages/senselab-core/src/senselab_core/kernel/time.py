"""Integer-nanosecond time on named clocks."""

from collections.abc import Iterable, Mapping
from fractions import Fraction
from typing import Annotated, ClassVar, TypeVar, cast

import numpy
from pydantic import Field, model_validator
from senselab_worker.faults import ContentFault

from senselab_core.kernel._base import (
    INT64_MAX,
    INT64_MIN,
    FiniteFloat,
    Frozen,
    FrozenMapping,
    Nanoseconds,
    NonEmptyStr,
    NonNegativeNs,
    require_ns,
)
from senselab_core.kernel.formats import FormatTag, Formatted

TimeStep = Annotated[Nanoseconds, Field(gt=0)]
"""The resolution, in ns, of a value's times: its model's frame step. A time need not be a multiple of it; it is the
unit of a `frames` tolerance."""


class TimeAnchor(Frozen):
    """Ties `clock_id` to absolute time: its zero is `absolute_start_ns` since the Unix epoch, if known."""

    clock_fields: ClassVar[tuple[str, ...]] = ()

    clock_id: NonEmptyStr
    absolute_start_ns: Nanoseconds | None


class TimeMap(Formatted):
    """Maps a time on clock `source` to clock `target`: `t + offset_ns + t * drift_ppm / 1e6`.

    `drift_ppm` lies in `(-1e6, 1e6)`, so the map never reverses time. `uncertainty_ns` bounds the
    error of a mapped time.
    """

    format: FormatTag = "timemap@1.0"

    source: NonEmptyStr
    target: NonEmptyStr
    offset_ns: Nanoseconds
    drift_ppm: Annotated[FiniteFloat, Field(gt=-1e6, lt=1e6)] = 0.0
    uncertainty_ns: NonNegativeNs = 0

    def map(self, t_ns: int) -> int:
        """Return `t_ns` on the target clock, with the drift term computed exactly and rounded half to even.

        Raises:
            TypeError: if `t_ns` is not an integer.
            OverflowError: if `t_ns` or the mapped time is outside the int64 nanosecond range.
        """
        t_ns = require_ns(t_ns, "t_ns")
        mapped = t_ns + self.offset_ns + round(Fraction(self.drift_ppm) * t_ns / 1_000_000)
        for name, value in (("t_ns", t_ns), ("the mapped time", mapped)):
            if not INT64_MIN <= value <= INT64_MAX:
                raise OverflowError(f"{name} {value} is outside the int64 nanosecond range")
        return mapped


class Span(Frozen):
    """The half-open interval `[start_ns, end_ns)` on `clock_id`; `end_ns >= start_ns`."""

    clock_fields: ClassVar[tuple[str, ...]] = ("start_ns", "end_ns")

    start_ns: Nanoseconds
    end_ns: Nanoseconds
    clock_id: NonEmptyStr

    @model_validator(mode="after")
    def _non_negative_duration(self) -> "Span":
        if self.end_ns < self.start_ns:
            raise ValueError(f"span ends before it starts: {self.start_ns} > {self.end_ns}")
        return self


T = TypeVar("T")


class AmbiguousClock(ContentFault, ValueError):
    """One clock of a job is bound to two live anchors: a value on it has no one clock to be served on."""


class ClockFrame(Frozen):
    """A job's clocks in one run: each canonical clock id, as stored values name it, with its live anchor.

    Every pair is zero-offset (both name one content's start), so a frame moves names and anchors, never a time.
    Build with `ClockFrame.of`.
    """

    pairs: tuple[tuple[NonEmptyStr, TimeAnchor], ...] = ()

    @model_validator(mode="after")
    def _one_anchor_per_clock(self) -> "ClockFrame":
        clocks = [c for c, _ in self.pairs]
        if clocks != sorted(set(clocks)):
            raise ValueError("a frame names each clock once, in sorted order")
        return self

    @classmethod
    def of(cls, anchors: Mapping[str, TimeAnchor]) -> "ClockFrame":
        """Return the frame binding each clock of `anchors` to its anchor."""
        return cls(pairs=tuple(sorted(anchors.items())))

    @property
    def anchors(self) -> dict[str, TimeAnchor]:
        """Each canonical clock's live anchor."""
        return dict(self.pairs)

    def live_clock(self, clock: str) -> str:
        """Return the live clock `clock` is served on: its anchor's, or itself when the frame does not bind it."""
        found = self.anchors.get(clock)
        return clock if found is None else found.clock_id

    def to_live(self, value: T) -> T:
        """Return `value` with each clock the frame binds renamed to its live clock and each anchor on it replaced."""
        return cast(T, _moved(value, self.anchors, {})) if self.pairs else value

    def restricted(self, clocks: Iterable[str]) -> "ClockFrame":
        """Return the pairs of the clocks among `clocks`."""
        kept = set(clocks)
        return ClockFrame(pairs=tuple(p for p in self.pairs if p[0] in kept))

    def joined(self, other: "ClockFrame") -> "ClockFrame":
        """Return the pairs of both frames.

        Raises:
            AmbiguousClock: the frames bind one clock to two anchors.
        """
        found = self.anchors
        for clock, anchor in other.pairs:
            if found.setdefault(clock, anchor) != anchor:
                raise AmbiguousClock(f"clock {clock} is bound to two anchors in one job; pass one anchor")
        return ClockFrame.of(found)

    @staticmethod
    def merged(frames: Iterable["ClockFrame"]) -> tuple["ClockFrame", frozenset[str]]:
        """Return the pairs every frame binding a clock agrees on, and the clocks two frames bind differently."""
        found: dict[str, TimeAnchor] = {}
        dropped: set[str] = set()
        for frame in frames:
            for clock, anchor in frame.pairs:
                if found.setdefault(clock, anchor) != anchor:
                    dropped.add(clock)
        return ClockFrame.of({c: a for c, a in found.items() if c not in dropped}), frozenset(dropped)


def relabelled(value: T, names: Mapping[str, str]) -> T:
    """Return `value` with each clock `names` maps renamed to its target; no time moves."""
    anchors = {c: TimeAnchor(clock_id=t, absolute_start_ns=None) for c, t in names.items() if c != t}
    return cast(T, _moved(value, anchors, {})) if anchors else value


def clocks_in(value: object) -> frozenset[str]:
    """Return every clock id `value` carries: of each `clock_id` field and each `TimeAnchor`, in any container."""
    if isinstance(value, TimeAnchor):
        return frozenset({value.clock_id})
    if isinstance(value, Frozen):
        own = getattr(value, "clock_id", None) if "clock_id" in type(value).model_fields else None
        found = frozenset({own}) if isinstance(own, str) else frozenset()
        return found.union(*(clocks_in(getattr(value, n)) for n in type(value).model_fields))
    if isinstance(value, Mapping):
        return frozenset().union(*(clocks_in(v) for v in value.values()))
    if isinstance(value, tuple | list):
        return frozenset().union(*(clocks_in(v) for v in value))
    return frozenset()


def rebind(output: T, stored_anchor: TimeAnchor, reader_anchor: TimeAnchor, timemap: TimeMap) -> T:
    """Return `output` with every clock-relative field on the stored anchor's clock moved to the reader's.

    Walking kernel values, tuples, lists and mappings, a value whose `clock_id` is `stored_anchor.clock_id` gets the
    reader's `clock_id` and each of its `clock_fields` (integers or integer arrays) mapped by `timemap`; a
    `TimeAnchor` naming the stored clock becomes `reader_anchor`. Anything else is returned as it is.

    Raises:
        ValueError: if `timemap` does not map the stored clock to the reader's, or a `TimeAnchor` is to be
            re-bound through a map that moves time.
    """
    source, target = stored_anchor.clock_id, reader_anchor.clock_id
    if (timemap.source, timemap.target) != (source, target):
        raise ValueError(f"timemap maps {timemap.source!r} to {timemap.target!r}, not {source!r} to {target!r}")
    if source == target and not _moves_time(timemap):
        return output
    return cast(T, _moved(output, {source: reader_anchor}, {source: timemap}))


def _moves_time(timemap: TimeMap | None) -> bool:
    return timemap is not None and (timemap.offset_ns != 0 or timemap.drift_ppm != 0)


def _moved(value: object, anchors: Mapping[str, TimeAnchor], maps: Mapping[str, TimeMap]) -> object:
    """Return `value` with each clock of `anchors` moved to its anchor's, times through its map in `maps` if any.

    Each value is looked up by the clock it holds, so it moves once whatever the pairs chain to.
    """
    if isinstance(value, TimeAnchor):
        if value.clock_id in anchors and _moves_time(maps.get(value.clock_id)):
            raise ValueError("a recording's anchor re-binds only through a map that keeps time")
        return anchors.get(value.clock_id, value)
    if isinstance(value, Frozen):
        return _moved_fields(value, anchors, maps)
    if isinstance(value, tuple | list | Mapping):
        items = dict(value.items() if isinstance(value, Mapping) else enumerate(value))
        moved = {k: _moved(v, anchors, maps) for k, v in items.items()}
        if all(moved[k] is items[k] for k in items):
            return value
        if isinstance(value, Mapping):
            return FrozenMapping(moved)
        return list(moved.values()) if isinstance(value, list) else tuple(moved.values())
    return value


def _moved_fields(value: Frozen, anchors: Mapping[str, TimeAnchor], maps: Mapping[str, TimeMap]) -> Frozen:
    """Return the kernel value `value` with its fields moved (`_moved`), itself when none moves."""
    fields = {name: getattr(value, name) for name in type(value).model_fields}
    moved = {name: _moved(v, anchors, maps) for name, v in fields.items()}
    clock = fields.get("clock_id")
    if isinstance(clock, str) and clock in anchors:
        timemap = maps.get(clock)
        if timemap is not None and _moves_time(timemap):
            shifted = type(value).clock_fields or ()
            moved = {name: _mapped(v, timemap) if name in shifted else v for name, v in moved.items()}
        if anchors[clock].clock_id != clock:
            moved["clock_id"] = anchors[clock].clock_id
    return value if all(moved[n] is fields[n] for n in fields) else type(value).model_validate(moved)


def _mapped(times: object, timemap: TimeMap) -> object:
    if isinstance(times, numpy.ndarray):
        return numpy.array([timemap.map(int(t)) for t in times], dtype=numpy.int64)
    if isinstance(times, int):
        return timemap.map(times)
    return times
