"""The three kinds of tool a comparison takes, each run over a dataset to one `Answer` per record."""

import functools
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Dataset, FileInput, Record
from senselab_core.kernel.license import LicenseConflict
from senselab_core.kernel.refused import Refused
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.execution.events import Event, terminal_events
from senselab_core.runtime.execution.executor import EntryAddress, FaultRecord
from senselab_core.runtime.execution.results import NotRun, Output, ResultSet
from senselab_core.runtime.execution.run import Run
from senselab_core.runtime.licenses import LicenseRefused
from senselab_core.runtime.models import ModelResolutionError
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.profiles import ExecutionProfile, NoBackend, NoDevice, UnlistedSource

from senselab._api.call import ConfiguredTask, reraise
from senselab._api.facade import Session, plan_map, results_on, session

NoValue = Literal["failed", "refused", "absent", "not_run", "missing"]
"""Why a tool gave no value for a record."""

REFUSALS = (LicenseRefused, LicenseConflict, NoBackend, NoDevice, UnlistedSource, ModelResolutionError)
"""The errors that say this host, profile or license policy cannot run a tool that is itself rightly given."""


@dataclass(frozen=True)
class Tool:
    """A configured task run on `stack`, one of its backends' software stacks, instead of the profile's choice."""

    task: ConfiguredTask
    stack: str | None = None

    def __post_init__(self) -> None:
        """Refuse a stack no backend of the task has."""
        stacks = sorted({b.stack for b in self.task.registry.backends(self.task.name)})
        if self.stack is not None and self.stack not in stacks:
            raise ValueError(f"{self.task.name} has no stack {self.stack!r}; it has {stacks}")


AnyTool = ConfiguredTask | Tool | Callable[..., object] | Mapping[str, object]
"""What a comparison takes as a tool."""


@dataclass(frozen=True)
class Answer:
    """What a tool gave for one record: its `value`, or `none`, why there is none, with the fault or reason."""

    value: object = None
    none: NoValue | None = None
    fault: FaultRecord | None = None
    reason: str = ""
    seconds: float | None = None
    reused: bool = False


@dataclass(frozen=True)
class ToolRow:
    """How one tool was run.

    Attributes:
        tool: The name it was given.
        kind: `task`, `function` or `outputs`.
        what: The task and version, or the function's name.
        model: The model that ran, the task's default when none was given.
        weights: What identifies the weights that ran: the commit of a hub model, else their digest.
        params: The task's params, as given or by default.
        backend: The backend and version that ran it.
        run: The run's id, the name of its directory.
        refusal: Why the whole tool could not run here.
        reused: How many recordings were read from the result store, not computed again.
        wall_s: Seconds from the first job sent to the last one back, model loading included; None when all was reused.
        gpu_hours: GPU hours, None where the run did not record them.
        device_peak_bytes: Peak device memory, None where the run did not record it.
        unused: How many given outputs are of no record.
    """

    tool: str
    kind: Literal["task", "function", "outputs"]
    what: str = ""
    model: str | None = None
    weights: str | None = None
    params: Mapping[str, object] = field(default_factory=dict)
    backend: str | None = None
    run: str | None = None
    refusal: str | None = None
    reused: int = 0
    wall_s: float | None = None
    gpu_hours: float | None = None
    device_peak_bytes: int | None = None
    unused: int = 0


Ran = tuple[ToolRow, dict[str, Answer]]
"""How a tool ran, and its answer for each record by id."""


@dataclass(frozen=True)
class Reading:
    """What of a record a tool reads, and which output of a task is judged.

    `bind` maps a task's port, or a function's argument, to the record input it reads. `port` names the output; with
    none it is the task's one output of a type `accepts` takes.
    """

    records: tuple[Record, ...]
    dataset: Dataset
    bind: Mapping[str, str]
    port: str | None
    accepts: Callable[[str], bool]


def prepare(name: str, tool: AnyTool, reading: Reading) -> Callable[[], Ran]:
    """Return a function that runs `tool`. A task is planned now, so a call that is wrong is refused before any runs.

    Raises:
        TypeError: `tool` is none of the three kinds.
        ValueError: a mapping holds outputs of no record; the output to judge is ambiguous.
        ApiError: the task cannot be bound to the records.
    """
    if isinstance(tool, ConfiguredTask):
        return prepare(name, Tool(tool), reading)
    if isinstance(tool, Tool):
        return _prepare_task(name, tool, reading)
    if isinstance(tool, Mapping):
        return _prepare_outputs(name, tool, reading)
    if callable(tool):
        return functools.partial(_run_function, name, tool, reading)
    raise TypeError(f"tool {name!r} is a {type(tool).__name__}; give a configured task, a function or a mapping")


def answer(value: object, seconds: float | None = None) -> Answer:
    """Return the `Answer` of an output as a run's results or a caller give it."""
    if value is None:
        return Answer(none="missing", seconds=seconds)
    if isinstance(value, FaultRecord):
        return Answer(none="failed", fault=value, seconds=seconds)
    if isinstance(value, NotRun):
        return Answer(none="not_run", fault=value.because, reason=value.kind)
    if isinstance(value, Absent):
        return Answer(none="absent", reason=value.cause, seconds=seconds)
    return Answer(value=_kernel(value), seconds=seconds)


def _kernel(value: object) -> object:
    return from_wire_form(value) if isinstance(value, Mapping) and "format" in value else value


def _prepare_outputs(name: str, given: Mapping[str, object], reading: Reading) -> Callable[[], Ran]:
    ids = {r.id for r in reading.records}
    unused = len(given.keys() - ids)
    if given and unused == len(given):
        raise ValueError(f"none of the outputs of {name!r} is of a record; they are given by record id")
    return lambda: (ToolRow(name, "outputs", unused=unused), {r.id: answer(given.get(r.id)) for r in reading.records})


def _arguments(record: Record, reading: Reading) -> dict[str, object]:
    names = reading.bind or {name: name for name in record.inputs}
    held = {argument: record.inputs[name] for argument, name in names.items()}
    return {
        argument: Path(reading.dataset.locate(ref.path)) if isinstance(ref, FileInput) else _kernel(ref.value)
        for argument, ref in held.items()
    }


def _run_function(name: str, function: Callable[..., object], reading: Reading) -> Ran:
    answers = {}
    started = time.perf_counter()
    for record in reading.records:
        arguments = _arguments(record, reading)
        began = time.perf_counter()
        try:
            given = function(*arguments.values()) if len(arguments) == 1 else function(**arguments)
        except Exception as error:  # noqa: BLE001 - whatever a user's function raises is this record's fault
            given = FaultRecord.from_exception(error)
        answers[record.id] = answer(given, time.perf_counter() - began)
    row = ToolRow(
        name,
        "function",
        what=getattr(function, "__qualname__", type(function).__qualname__),
        wall_s=time.perf_counter() - started,
    )
    return row, answers


def _output_port(tool: Tool, reading: Reading) -> str:
    outputs = tool.task.spec.outputs
    fitting = [port for port, kind in outputs.items() if reading.accepts(kind)]
    if reading.port is not None and reading.port in outputs:
        fitting = [port for port in fitting if port == reading.port]
    if len(fitting) != 1:
        raise ValueError(
            f"{tool.task.name} gives {dict(outputs)}, of which the metric can take {fitting or 'none'}; "
            "name one with `port`, or give another metric"
        )
    return fitting[0]


def _session_of(tool: Tool) -> Session:
    """Return the session `tool` runs on: with a stack, one of its own, on a profile that prefers that stack."""
    current = session()
    if tool.stack is None:
        return current
    profile = current.execution if current.execution is not None else ExecutionProfile.load()
    preferences = {**profile.stack_preferences, tool.task.name: (tool.stack,)}
    store = current.store if current.pool is None else Path(current.pool.store.path)
    return replace(
        current, execution=profile.model_copy(update={"stack_preferences": preferences}), pool=None, store=store
    )


def _prepare_task(name: str, tool: Tool, reading: Reading) -> Callable[[], Ran]:
    spec, port, current = tool.task.spec, _output_port(tool, reading), _session_of(tool)
    row = ToolRow(
        name,
        "task",
        what=f"{spec.name}@{spec.version}",
        model=None if tool.task.model is None else str(tool.task.model),
        params=tool.task.params.model_dump(mode="json"),
    )
    bind = {p: source for p, source in reading.bind.items() if p in spec.inputs}
    try:
        planned = plan_map(current, tool.task, reading.dataset, bind)
    except REFUSALS as error:
        refusal = _message(error)
        return lambda: _refused(row, refusal, reading)
    except Exception as error:
        reraise(error)
    return functools.partial(_run_task, _planned(row, planned), planned, current, port, reading)


def _planned(row: ToolRow, planned: Plan) -> ToolRow:
    [node] = planned.placement.nodes.values()
    [model] = planned.logical.models.values()
    return replace(
        row,
        backend=f"{node.backend}@{node.backend_version}",
        model=None if model is None else str(model.ref),
        weights=None if model is None else model.identity,
        run=planned.hash,
    )


def _message(error: Exception) -> str:
    return " ".join(str(error).split()) or type(error).__name__


def _refused(row: ToolRow, refusal: str, reading: Reading) -> Ran:
    return replace(row, refusal=refusal), {r.id: Answer(none="refused", reason=refusal) for r in reading.records}


def _run_task(row: ToolRow, planned: Plan, current: Session, port: str, reading: Reading) -> Ran:
    try:
        results = results_on(current, planned)
    except (*REFUSALS, Refused) as error:
        return _refused(row, _message(error), reading)
    except Exception as error:  # noqa: BLE001 - the run stopped: every record failed, and the other tools go on
        stopped = FaultRecord.from_exception(error)
        return row, {r.id: Answer(none="failed", fault=stopped) for r in reading.records}
    assert results.run is not None
    events = results.run.events()
    answers = _task_answers(results, results.run, events, port)
    row = replace(row, reused=sum(a.reused for a in answers.values()))
    return row if row.reused == len(answers) else _with_cost(row, events), answers


def _task_answers(results: ResultSet, run: Run, events: list[Event], port: str) -> dict[str, Answer]:
    ended = {element: event for (_, element), event in terminal_events(events).items()}
    answers = {}
    for index, (record, given) in enumerate(results):
        if not isinstance(given, Output):
            answers[record.id] = answer(given)
            continue
        reused = ended[(index,)].kind == "cache_hit"
        entry = given.entries.get(port)
        seconds = None if reused or entry is None else _seconds(run, entry)
        answers[record.id] = replace(answer(given.outputs[port], seconds), reused=reused)
    return answers


def _seconds(run: Run, entry: EntryAddress) -> float:
    """Return how long the job that wrote `entry` worked, as the entry records it; jobs of one batch share a time."""
    from senselab_core.runtime.execution.portable import JOB, read_context  # noqa: PLC0415 - needs pydra

    job: Mapping[str, Any] = read_context(run.store(), entry)[JOB]
    return (datetime.fromisoformat(job["ended"]) - datetime.fromisoformat(job["started"])).total_seconds()


def _with_cost(row: ToolRow, events: list[Event]) -> ToolRow:
    """Return `row` with what the run's latest attempt recorded as it closed."""
    latest = max(e.ordinal for e in events)
    closings = [e.placement.closing for e in events if e.placement is not None and e.ordinal == latest]
    closed = [c for c in closings if c is not None]
    return replace(
        row,
        wall_s=_total([c.wall_s for c in closed]),
        gpu_hours=_total([c.gpu_hours for c in closed]),
        device_peak_bytes=max((c.device_peak_bytes for c in closed if c.device_peak_bytes is not None), default=None),
    )


def _total(figures: list[float | None]) -> float | None:
    known = [f for f in figures if f is not None]
    return sum(known) if known else None
