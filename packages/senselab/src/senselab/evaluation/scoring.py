"""One interface over a metric task and a metric function: the metric of many pairs of values, in one run."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TypeVar, cast

import numpy
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.declare import InconsistentInputs, kernel_types
from senselab_core.kernel.results import Metric, Transcript, TranscriptNode
from senselab_core.kernel.time import clocks_in, relabelled
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.datasets import from_mapping
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.results import NotRun, Output

from senselab._api.call import ConfiguredTask, reraise
from senselab._api.facade import plan_map, results_on, session

K = TypeVar("K")

AnyMetric = ConfiguredTask | Callable[..., Metric | float]
"""What a comparison takes as a metric."""

REFERENCE, OUTPUT = "reference", "hypothesis"
"""The input ports of a metric task a comparison can use."""


@dataclass(frozen=True)
class Scorer:
    """A metric of one item's reference and output: a configured `metrics.*` task, or a function of the two."""

    metric: AnyMetric

    def __post_init__(self) -> None:
        """Refuse a task that does not score one item's output against its reference.

        Raises:
            ValueError: the task is no such metric; the message names what to use instead.
        """
        if not isinstance(self.metric, ConfiguredTask):
            return
        spec = self.metric.spec
        if set(spec.inputs) != {REFERENCE, OUTPUT} or list(spec.outputs.values()) != ["Metric"]:
            use = (
                f"call sl.{spec.name} yourself on all recordings together"
                if "Metric" in spec.outputs.values()
                else "give a task of sl.metrics with these inputs, or a function (reference, output)"
            )
            raise ValueError(f"{spec.name} does not score one recording's output against its reference; {use}")
        if self.kind is not None and not issubclass(self.kind, Frozen):
            raise ValueError(f"{spec.name} compares signals, which are not passed by value; give a function as metric")

    @property
    def name(self) -> str:
        """The metric task and version, or the function's name."""
        if isinstance(self.metric, ConfiguredTask):
            return f"{self.metric.spec.name}@{self.metric.spec.version}"
        return getattr(self.metric, "__qualname__", type(self.metric).__qualname__)

    @property
    def params(self) -> dict[str, object]:
        """The metric task's params."""
        return self.metric.params.model_dump(mode="json") if isinstance(self.metric, ConfiguredTask) else {}

    @property
    def kind(self) -> type | None:
        """The type of both values, None when the metric is a function."""
        return kernel_types()[self.metric.spec.inputs[OUTPUT]] if isinstance(self.metric, ConfiguredTask) else None

    def accepts(self, kind: str) -> bool:
        """Whether the metric takes a value of the kernel type named `kind`."""
        given = kernel_types().get(kind)
        return self.kind is None or (given is not None and issubclass(given, self.kind))

    def read(self, value: object) -> object:
        """Return `value` as the metric takes it: text is a transcript without times where one is needed.

        Raises:
            TypeError: `value` is of another type.
        """
        if self.kind is Transcript and isinstance(value, str):
            return Transcript(segments=(TranscriptNode(text=value),))
        if self.kind is not None and not isinstance(value, self.kind):
            raise TypeError(f"{self.name} takes a {self.kind.__name__}, got a {type(value).__name__}")
        return value

    def score(self, pairs: Mapping[K, tuple[object, object]]) -> dict[K, Metric | FaultRecord]:
        """Return, by key, the metric of each pair of a reference and an output, or why it has none.

        A task scores every pair in one run; a function is called in this process.
        """
        if not isinstance(self.metric, ConfiguredTask):
            return {key: _called(self.metric, *pair) for key, pair in pairs.items()}
        spec = self.metric.spec
        found: dict[K, Metric | FaultRecord] = {}
        for key, (reference, output) in pairs.items():
            try:
                spec.check_inputs({REFERENCE: reference, OUTPUT: output})
            except InconsistentInputs as error:
                found[key] = FaultRecord.from_exception(error)
        left = [key for key in pairs if key not in found]
        return {**found, **(_run(self.metric, {key: pairs[key] for key in left}) if left else {})}


def on_clock(value: object, clock: str) -> object:
    """Return `value` with its one clock named `clock`; a value on several clocks, or on none, is returned as it is."""
    found = clocks_in(value)
    return relabelled(value, {next(iter(found)): clock}) if len(found) == 1 else value


def _called(function: Callable[..., Metric | float], reference: object, output: object) -> Metric | FaultRecord:
    try:
        given = function(reference, output)
        if isinstance(given, Metric):
            return given
        return Metric(name=getattr(function, "__name__", "metric"), value=float(given), unit="1", items=1)
    except Exception as error:  # noqa: BLE001 - whatever a user's metric raises is this item's fault
        return FaultRecord.from_exception(error)


def _run(metric: ConfiguredTask, pairs: Mapping[K, tuple[object, object]]) -> dict[K, Metric | FaultRecord]:
    keys = {f"{index:09d}": key for index, key in enumerate(pairs)}
    rows = {row: dict(zip((REFERENCE, OUTPUT), map(_json_form, pairs[key]), strict=True)) for row, key in keys.items()}
    current = session()
    try:
        results = results_on(current, plan_map(current, metric, from_mapping(rows), None))
    except Exception as error:
        reraise(error)
    [port] = metric.spec.outputs
    return {keys[record.id]: _metric(given, port) for record, given in results}


def _metric(given: Output | FaultRecord | NotRun, port: str) -> Metric | FaultRecord:
    if isinstance(given, NotRun):
        return given.because or FaultRecord.gap_of("NotRun", f"the metric's job is {given.kind}")
    if isinstance(given, FaultRecord):
        return given
    value = given.outputs[port]
    value = from_wire_form(value) if isinstance(value, Mapping) else value
    if isinstance(value, Metric):
        return value
    return FaultRecord.gap_of("NoMetric", f"the metric gave a {type(value).__name__}")


def _json_form(value: object) -> object:
    return _json(wire_form(cast(Frozen, value)))


def _json(value: object) -> object:
    """Return a wire form with each array as nested lists."""
    if isinstance(value, numpy.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {key: _json(held) for key, held in value.items()}
    return [_json(held) for held in value] if isinstance(value, list | tuple) else value
