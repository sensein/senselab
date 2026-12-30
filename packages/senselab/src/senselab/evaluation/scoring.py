"""One interface over a metric task and a metric function: the metric of many pairs of values, in one run."""

import copy
import functools
import inspect
import pkgutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeVar, cast

from senselab_core.kernel._base import Frozen
from senselab_core.kernel.declare import kernel_types
from senselab_core.kernel.results import Metric, Transcript, TranscriptNode
from senselab_core.kernel.time import clocks_in, relabelled
from senselab_core.kernel.wire import from_wire_form, json_form
from senselab_core.runtime.datasets import from_mapping
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.results import NotRun, Output

from senselab._api.call import ConfiguredTask, reraise
from senselab._api.facade import plan_map, results_on, session
from senselab.evaluation.resampling import DEFAULTS

T = TypeVar("T")
K = TypeVar("K")

Better = Literal["lower", "higher"]
"""Which way a metric is better."""

AnyMetric = ConfiguredTask | Callable[..., Metric | float]
"""What a comparison takes as a metric."""

REFERENCE, OUTPUT = "reference", "hypothesis"
"""The input ports of a metric task a comparison can use."""


def better(metric: AnyMetric) -> Better | None:
    """Return whether `metric` is better lower or higher, None when it is not said, as for a function."""
    if not isinstance(metric, ConfiguredTask):
        return None
    way: Better | Mapping[str, Better] | None = DEFAULTS["better"].get(metric.spec.name)
    return way[metric.params.model_dump()["measure"]] if isinstance(way, Mapping) else way


def covers(metric: AnyMetric) -> tuple[ConfiguredTask, str] | None:
    """Return the metric that says how much of the labels a score of `metric` is over, and what it counts, if any."""
    said = DEFAULTS["covers"].get(metric.spec.name) if isinstance(metric, ConfiguredTask) else None
    if said is None or not isinstance(metric, ConfiguredTask):
        return None
    if metric.params.model_dump()["measure"] == said["measure"]:
        return None
    return cast(Any, metric).with_params(measure=said["measure"]), said["counts"]


def of_frames(metric: AnyMetric) -> bool:
    """Whether `metric` compares labeled frames: an output with no row then says that no frame was looked at."""
    return isinstance(metric, ConfiguredTask) and metric.spec.name in DEFAULTS["covers"]


def points_given(metric: AnyMetric) -> Callable[[object, object], dict[str, bool]] | None:
    """Return the function of a reference and an output that says which labeled points the output has, if any."""
    if not isinstance(metric, ConfiguredTask) or "points" not in (said := DEFAULTS["covers"].get(metric.spec.name, {})):
        return None
    return functools.partial(pkgutil.resolve_name(said["points"]), params=metric.params)


def refuse_class(given: object) -> None:
    """Refuse a task's class given instead of the task.

    Raises:
        TypeError: `given` is one.
    """
    if isinstance(given, type) and issubclass(given, ConfiguredTask):
        raise TypeError(f"{given.__name__} is a class; add `()` to give the task: `{given.__name__}()`")


def guarded(call: Callable[[], T]) -> T | FaultRecord:
    """Return what `call` returns, or whatever it raises as a fault, `SystemExit` too. Ctrl-C is raised."""
    try:
        return call()
    except KeyboardInterrupt:
        raise
    except BaseException as error:  # noqa: BLE001 - one recording's error stops no other recording and no other tool
        return FaultRecord.from_exception(error)


@dataclass(frozen=True)
class Scorer:
    """A metric of one item's reference and output: a configured `metrics.*` task, or a function of the two."""

    metric: AnyMetric

    def __post_init__(self) -> None:
        """Refuse what cannot score one item's output against its reference.

        Raises:
            ValueError: the task is no such metric; the message names what to use instead.
            TypeError: the function does not take two arguments, or the metric is a task's class.
        """
        refuse_class(self.metric)
        if not isinstance(self.metric, ConfiguredTask):
            _check_signature(self.metric)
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
            RecursionError: `value` holds itself.
        """
        value = kernel_value(value)
        clocks_in(value)
        if self.kind is Transcript and isinstance(value, str):
            return Transcript(segments=(TranscriptNode(text=value),))
        if self.kind is not None and not isinstance(value, self.kind):
            raise TypeError(f"{self.name} takes a {self.kind.__name__}, got a {type(value).__name__}")
        return value

    def check(self, reference: object) -> None:
        """Score `reference` against itself, so that a metric task that cannot run here is refused now.

        Raises:
            ApiError: the metric's run is refused.
        """
        if isinstance(self.metric, ConfiguredTask):
            try:
                _run(self.metric, {0: self._row(reference, reference)})
            except Exception as error:
                reraise(error)

    def score(self, pairs: Mapping[K, tuple[object, object]]) -> dict[K, Metric | FaultRecord]:
        """Return, by key, the metric of each pair of a reference and an output, or why it has none.

        A task scores every pair in one run; a function is called in this process, with copies.
        """
        if not isinstance(self.metric, ConfiguredTask):
            return {key: guarded(functools.partial(_called, self.metric, *pair)) for key, pair in pairs.items()}
        found = {key: guarded(functools.partial(self._row, *pair)) for key, pair in pairs.items()}
        ready = {key: row for key, row in found.items() if not isinstance(row, FaultRecord)}
        scored = guarded(functools.partial(_run, self.metric, ready)) if ready else {}
        if isinstance(scored, FaultRecord):
            scored = dict.fromkeys(ready, scored)
        return {key: row if isinstance(row, FaultRecord) else scored[key] for key, row in found.items()}

    def _row(self, reference: object, output: object) -> dict[str, object]:
        """Return the inputs of the metric task for one pair, as JSON values.

        Raises:
            InconsistentInputs: the pair is none the task takes.
        """
        assert isinstance(self.metric, ConfiguredTask)
        given = {REFERENCE: reference, OUTPUT: output}
        self.metric.spec.check_inputs(given)
        return {port: json_form(value) for port, value in given.items()}


def kernel_value(value: object) -> object:
    """Return the kernel value a mapping with a wire format holds, else `value`."""
    named = value.get("format") if isinstance(value, Mapping) else None
    return from_wire_form(cast(Mapping[str, object], value)) if isinstance(named, str) and "@" in named else value


def on_clock(value: object, clock: str) -> object:
    """Return `value` with its one clock named `clock`; a value on several clocks, or on none, is returned as it is."""
    found = clocks_in(value)
    return relabelled(value, {next(iter(found)): clock}) if len(found) == 1 else value


def _check_signature(function: Callable[..., object]) -> None:
    try:
        signature = inspect.signature(function)
    except ValueError:  # a builtin without one
        return
    try:
        signature.bind(None, None)
    except TypeError as error:
        raise TypeError(f"a metric function is called with (reference, output): {error}") from None


def _called(function: Callable[..., Metric | float], reference: object, output: object) -> Metric:
    given = function(copy.deepcopy(reference), copy.deepcopy(output))
    if isinstance(given, Metric):
        return given
    return Metric(name=getattr(function, "__name__", "metric"), value=float(given), unit="1", items=1)


def _run(metric: ConfiguredTask, rows: Mapping[K, Mapping[str, object]]) -> dict[K, Metric | FaultRecord]:
    keys = {f"{index:09d}": key for index, key in enumerate(rows)}
    current, dataset = session(), from_mapping({row: rows[key] for row, key in keys.items()})
    [port] = metric.spec.outputs
    results = results_on(current, plan_map(current, metric, dataset, None))
    return {keys[record.id]: _metric(given, port) for record, given in results}


def _metric(given: Output | FaultRecord | NotRun, port: str) -> Metric | FaultRecord:
    if isinstance(given, NotRun):
        return given.because or FaultRecord.gap_of("NotRun", f"the metric's job is {given.kind}")
    if isinstance(given, FaultRecord):
        return given
    value = given.outputs[port]
    if isinstance(value, Metric):
        return value
    return FaultRecord.gap_of("NoMetric", f"the metric gave a {type(value).__name__}")
