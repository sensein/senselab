"""What the `signal.*` workers share: reading a regular series, writing a result in its class, running items.

A worker module defines `load` (`check_init`) and `handle` (`run_items`) over its own `work` function, which maps one
item's inputs and the validated params to its output values.
"""

from collections.abc import Callable, Mapping
from fractions import Fraction
from typing import Any

import numpy
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.declare import Env, TaskParams, backend
from senselab_core.kernel.signals import ChannelInfo, Recording, RegularGroup, RegularRecording, SourceReader
from senselab_core.kernel.time import TimeAnchor
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_worker.fake import injected, without_fault
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

__all__ = [
    "READER",
    "check_init",
    "clocks_of",
    "host_backend",
    "like_series",
    "step_ns",
    "run_items",
    "samples_of",
    "series_of",
]
_INIT_KEYS = frozenset({"array_dir", "device", "model"})
Work = Callable[[Mapping[str, Any], Any], Mapping[str, Any]]
"""One item's input values by port and the validated params, to its output values by port."""


def host_backend(  # noqa: PLR0913 - keyword-only, one argument per declared field
    task: str,
    worker: str,
    *,
    requirements: tuple[str, ...],
    name: str = "numpy",
    version: str = "1",
    data_sources: tuple[str, ...] = (),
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
    )


def series_of(value: object) -> Any:  # noqa: ANN401 - a `RegularSeries`: a group or a regular recording
    """Return the series `value` is: a kernel value, or the one its wire form holds."""
    return from_wire_form(value) if isinstance(value, Mapping) else value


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
        kind = type(source)
        identity = kind.identity_of({kind.GROUP: group})
        anchor = source.anchor
        if start_ns is not None:
            start = anchor.absolute_start_ns
            anchor = TimeAnchor(clock_id=identity, absolute_start_ns=None if start is None else start + start_ns)
        return kind(groups={kind.GROUP: group}, anchor=anchor, identity=identity)
    except ValueError as exc:
        raise ContentFault(f"the result is not {type(source).__name__.lower()}: {exc}") from exc


def step_ns(rate: float) -> int:
    """Return the sample step at `rate` Hz in integer ns, at least 1."""
    return max(1, round(Fraction(NS_PER_S) / Fraction(rate)))


def clocks_of(series: Any) -> frozenset[str]:  # noqa: ANN401
    """Return the clocks `series`' times may name: its anchor's, and its identity's (what a stored result is on)."""
    return frozenset({series.anchor.clock_id, series.identity}) if isinstance(series, Recording) else frozenset()


def check_init(backend: str, init: Mapping[str, Any]) -> None:
    """Check a worker's `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    unknown = sorted(init.keys() - _INIT_KEYS)
    if unknown:
        raise ValueError(f"{backend} init takes only {sorted(_INIT_KEYS)}, got {unknown}")


def _wired(value: object) -> object:
    if isinstance(value, list):
        return [_wired(v) for v in value]
    return wire_form(value, READER) if isinstance(value, Frozen) else value


def run_items(
    items: list[dict[str, Any]], params: dict[str, Any], model: type[TaskParams], work: Work
) -> list[dict[str, Any]]:
    """Return one `{"outputs": {port: wire form}}` per item, or `{"error": exc}`, running `work` on each in turn."""
    parsed = model.model_validate({k: v for k, v in without_fault(params).items() if k != "backend_params"})
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            if item["id"] in faults.fail_items:
                raise ContentFault(f"injected failure for item {item['id']}")
            results.append({"outputs": {port: _wired(v) for port, v in work(item["inputs"], parsed).items()}})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's error
            results.append({"error": exc})
    return results
