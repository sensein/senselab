"""What the `signal.*` workers share: reading a regular series, writing a result in its class, running items.

A worker module defines `load` (`check_init`) and `handle` (`run_items`) over its own `work` function, which maps one
item's inputs and the validated params to its output values.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import Any

import numpy
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.declare import Env, TaskParams, backend
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio, ChannelInfo, Recording, RegularGroup, RegularRecording, SourceReader
from senselab_core.kernel.time import TimeAnchor
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_worker.fake import injected, without_fault
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks.windowing import seconds_ns

__all__ = [
    "READER",
    "SLICES",
    "check_init",
    "clock_of",
    "declared_slice",
    "host_backend",
    "intervals_of",
    "like_series",
    "recording_of",
    "regular_of",
    "merge_runs",
    "ns_at",
    "run_items",
    "samples_in",
    "samples_of",
    "seconds_ns",
    "series_of",
    "step_ns",
    "track_of",
    "true_runs",
]
SLICES = "slices"
"""The request param, and the key of a work function's `inputs`, that holds the values of a task's profile slices."""
_INIT_KEYS = frozenset({"array_dir", "device", "model"})
Work = Callable[[Mapping[str, Any], Any], Mapping[str, Any]]
"""One item's input values by port and the validated params, to its output values by port."""


Notes = Callable[[Mapping[str, Any], Any], list[dict[str, Any]]]
"""One item's input values by port and the validated params, to the notes that stand beside its outputs."""


def host_backend(  # noqa: PLR0913 - keyword-only, one argument per declared field
    task: str,
    worker: str,
    *,
    requirements: tuple[str, ...],
    name: str = "numpy",
    version: str = "1",
    data_sources: tuple[str, ...] = (),
    supports: Mapping[str, tuple[Any, ...]] | None = None,
) -> Callable[[type], type]:
    """Return the decorator that declares a DSP backend of `task` on the host, its worker the module `worker`."""
    return backend(
        task=task,
        name=name,
        version=version,
        stack="dsp",
        worker=worker,
        load_stub={},
        batch_invariant=True,
        devices=("cpu",),
        env=Env.host(),
        requirements=requirements,
        data_sources=data_sources,
        supports=supports or {},
    )


def series_of(value: object) -> Any:  # noqa: ANN401 - a `RegularSeries`: a group or a regular recording
    """Return the series `value` is: a kernel value, or the one its wire form holds."""
    return from_wire_form(value) if isinstance(value, Mapping) else value


def regular_of(value: object) -> Any:  # noqa: ANN401 - a `RegularSeries`
    """Return the regular series `value` is, as `series_of`.

    Raises:
        UnsupportedInput: if it is a video, which the `pyav` backend of the task cuts.
    """
    found = series_of(value)
    if isinstance(found, Video):
        raise UnsupportedInput(
            "a video is cut by the `pyav` backend: list the stack `pyav` for this task in `stack_preferences`"
        )
    return found


def track_of(value: object, or_else: str = "") -> Any:  # noqa: ANN401 - a group or a recording
    """Return the measured track `value` is, as `series_of`; `or_else` names what else its task takes.

    Raises:
        UnsupportedInput: if it is an `Audio`, whose samples are no measurement.
    """
    found = series_of(value)
    if isinstance(found, Audio):
        raise UnsupportedInput(
            "this task reads a measured track, not the sound itself: give the level of the sound, from "
            f"signal.envelope with units='dbfs'{or_else}"
        )
    return found


def samples_of(
    series: Any,  # noqa: ANN401
    start_ns: int | None = None,
    end_ns: int | None = None,
    reader: SourceReader = READER,
) -> numpy.ndarray:
    """Return `series`' samples in `[start_ns, end_ns)` as `(channels, samples)`, decoded by `reader`."""
    return numpy.asarray(series.read(start_ns, end_ns, reader=reader))


def like_series(
    source: Any,  # noqa: ANN401 - the series the result is like
    channels: tuple[ChannelInfo, ...],
    rate: float,
    samples: numpy.ndarray,
    *,
    start_ns: int | None = None,
) -> Any:  # noqa: ANN401
    """Return `samples` as a series of `source`'s class.

    A recording's result keeps `source`'s anchor, so its times stay on `source`'s clock. With `start_ns` the result
    is an excerpt: on a clock of its own, its identity, whose zero is `start_ns` after `source`'s.

    Raises:
        ContentFault: if the result is not a series of `source`'s class.
    """
    try:
        group = RegularGroup(channels=channels, sampling_rate=rate, data=numpy.asarray(samples, dtype=numpy.float32))
        if not isinstance(source, RegularRecording):
            return group
        return recording_of(type(source), group, source.anchor, start_ns)
    except ValueError as exc:
        raise ContentFault(f"the result is not {type(source).__name__.lower()}: {exc}") from exc


def recording_of(
    kind: type[RegularRecording], group: RegularGroup, anchor: TimeAnchor, start_ns: int | None = None
) -> Any:  # noqa: ANN401 - a `RegularRecording` of `kind`
    """Return `group` as a `kind` on `anchor`'s clock, or with `start_ns` on a clock of its own, the group's identity.

    That clock's zero is `start_ns` after `anchor`'s, and its absolute start is `anchor`'s plus `start_ns`.

    Raises:
        ValueError: `group` is not one `kind` holds.
    """
    identity = kind.identity_of({kind.GROUP: group})
    if start_ns is not None:
        start = anchor.absolute_start_ns
        anchor = TimeAnchor(clock_id=identity, absolute_start_ns=None if start is None else start + start_ns)
    return kind(groups={kind.GROUP: group}, anchor=anchor, identity=identity)


def step_ns(rate: float) -> int:
    """Return the sample step at `rate` Hz in integer ns, at least 1."""
    return max(1, round(Fraction(NS_PER_S) / Fraction(rate)))


def ns_at(frame: int, rate: float) -> int:
    """Return the time of sample `frame` at `rate` Hz in integer ns, floored; `signal.crop` reads it back as `frame`."""
    return math.floor(Fraction(frame) * NS_PER_S / Fraction(rate))


def samples_in(seconds: float, rate: float) -> Fraction:
    """Return how many samples at `rate` Hz last `seconds`, the duration taken to the nearest ns."""
    return Fraction(seconds_ns(seconds)) * Fraction(rate) / NS_PER_S


def merge_runs(
    starts: numpy.ndarray, ends: numpy.ndarray, gap: int
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return the runs `[starts[i], ends[i])` joined where the next starts at most `gap` after the reach so far.

    The result is the start and end of each joined run and the index in the input of its first member, in start order.
    `gap` is in the unit of the starts and ends; 0 joins runs that touch or overlap.
    """
    order = numpy.argsort(starts, kind="stable")
    s, e = starts[order], ends[order]
    if not s.size:
        return s, e, order
    reach = numpy.maximum.accumulate(e)
    heads = numpy.flatnonzero(numpy.concatenate(([True], s[1:] > reach[:-1] + gap)))
    return s[heads], numpy.maximum.reduceat(e, heads), order[heads]


def clock_of(source: Any) -> str:  # noqa: ANN401 - a `RegularSeries`
    """Return the clock a series' times are on: a recording's anchor, a bare group's content identity."""
    if isinstance(source, Recording):
        return source.anchor.clock_id
    return RegularRecording.identity_of({RegularRecording.GROUP: source})


def true_runs(mask: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the first index and the index after the last of each maximal run of True in `mask`, as int64."""
    edges = numpy.flatnonzero(numpy.diff(numpy.concatenate(([False], mask, [False])).astype(numpy.int8)))
    return edges[::2].astype(numpy.int64), edges[1::2].astype(numpy.int64)


def intervals_of(  # noqa: PLR0913 - one argument per column of the result
    source: Any,  # noqa: ANN401 - a `RegularSeries`
    firsts: Sequence[int],
    stops: Sequence[int],
    labels: Sequence[int] | None = None,
    *,
    columns: Sequence[tuple[str, str]] = (),
    values: numpy.ndarray | None = None,
) -> Intervals:
    """Return the sample ranges `[firsts[i], stops[i])` of `source` as intervals on its clock, at its sample step.

    `columns` are the name and unit of each column of `values`, one row per range.
    """
    return Intervals(
        start_ns=numpy.array([ns_at(int(f), source.sampling_rate) for f in firsts], dtype=numpy.int64),
        end_ns=numpy.array([ns_at(int(s), source.sampling_rate) for s in stops], dtype=numpy.int64),
        label=numpy.arange(len(firsts), dtype=numpy.int64) if labels is None else numpy.asarray(labels, numpy.int64),
        clock_id=clock_of(source),
        time_step_ns=step_ns(source.sampling_rate),
        value_names=tuple(n for n, _ in columns),
        value_units=tuple(u for _, u in columns),
        values=values,
    )


def check_init(backend: str, init: Mapping[str, Any]) -> None:
    """Check a worker's `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    unknown = sorted(init.keys() - _INIT_KEYS)
    if unknown:
        raise ValueError(f"{backend} init takes only {sorted(_INIT_KEYS)}, got {unknown}")


def declared_slice(inputs: Mapping[str, Any], name: str) -> Any:  # noqa: ANN401 - a slice's JSON value
    """Return the value of profile slice `name` that the request sent, a task's `inputs` as `run_items` gives them.

    Raises:
        LookupError: the request carries no such slice: the task does not declare it, or nothing delivered it.
    """
    sent = inputs[SLICES]
    if name not in sent:
        raise LookupError(f"the request carries no profile slice {name!r}; the task declares it in profile_slices")
    return sent[name]


def _wired(value: object) -> object:
    if isinstance(value, list):
        return [_wired(v) for v in value]
    return wire_form(value, READER) if isinstance(value, Frozen) else value


def run_items(
    items: list[dict[str, Any]],
    params: dict[str, Any],
    model: type[TaskParams],
    work: Work,
    notes: Notes = lambda _inputs, _params: [],
) -> list[dict[str, Any]]:
    """Return one `{"outputs": {port: wire form}}` per item, or `{"error": exc}`, running `work` on each in turn.

    `work` finds the request's profile slice values, by resolved name, under `inputs[SLICES]` (`declared_slice`).
    `notes` gives an item's notes, which stand beside its outputs, or raises before its work.
    """
    reserved = ("backend_params", SLICES)
    parsed = model.model_validate({k: v for k, v in without_fault(params).items() if k not in reserved})
    slices = dict(params.get(SLICES, {}))
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            if item["id"] in faults.fail_items:
                raise ContentFault(f"injected failure for item {item['id']}")
            given = {**item["inputs"], SLICES: slices}
            said = notes(given, parsed)
            outputs = {port: _wired(v) for port, v in work(given, parsed).items()}
            results.append({"outputs": outputs, **({"notes": said} if said else {})})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's error
            results.append({"error": exc})
    return results
