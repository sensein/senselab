"""The three kinds of tool a comparison takes, each run over a dataset to one `Answer` per record."""

import copy
import functools
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Dataset, FileInput, Record
from senselab_core.kernel.license import LicenseConflict
from senselab_core.kernel.refused import Refused
from senselab_core.runtime.call import InputUnreadable
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.events import terminal_events
from senselab_core.runtime.execution.executor import EntryAddress, FaultRecord
from senselab_core.runtime.execution.results import NotRun, Output, ResultSet
from senselab_core.runtime.execution.run import Run
from senselab_core.runtime.licenses import LicenseRefused
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.profiles import ExecutionProfile, NoBackend, NoDevice, UnlistedSource

from senselab._api.call import ConfiguredTask, reraise
from senselab._api.facade import Session, plan_map, results_on, session
from senselab.evaluation.scoring import guarded, kernel_value

NoValue = Literal["failed", "refused", "absent", "not_run", "missing"]
"""Why a tool gave no value for a record."""

REFUSALS = (LicenseRefused, LicenseConflict, NoBackend, NoDevice, UnlistedSource)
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


@dataclass(frozen=True)
class ToolRow:
    """How one tool was run.

    Attributes:
        tool: The name it was given.
        kind: `task`, `function` or `outputs`.
        what: The task and version, or the function's name. Two versions of a function look the same here.
        model: The model that ran, the task's default when none was given.
        weights: What identifies the weights that ran: the commit of a hub model, else their digest.
        params: The task's params, as given or by default.
        backend: The backend and version that ran it.
        run: The run's id, the name of its directory.
        refusal: Why the whole tool could not run here.
        reused: How many recordings were read from the result store, not computed again.
        computed: How many recordings `compute_s` is over.
        compute_s: Seconds of computing, those of a batch counted once. Loading a task's model is not included; a
            function's time includes whatever it loads.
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
    computed: int = 0
    compute_s: float | None = None
    unused: int = 0


Ran = tuple[ToolRow, dict[str, Answer]]
"""How a tool ran, and its answer for each record by id."""


@dataclass(frozen=True)
class Reading:
    """What of a record a tool reads, and which output of a task is judged.

    `bind` maps a task's port, or a function's argument, to the record input it reads. `port` names the output; with
    none it is the task's one output of a type `accepts` takes. `read` returns an output as the metric takes it.
    """

    records: tuple[Record, ...]
    dataset: Dataset
    bind: Mapping[str, str]
    port: str | None
    accepts: Callable[[str], bool]
    read: Callable[[object], object]


def prepare(name: str, tool: AnyTool, reading: Reading) -> Callable[[], Ran]:
    """Return a function that runs `tool`. A task is planned now, so a call that is wrong is refused before any runs.

    Raises:
        TypeError: `tool` is none of the three kinds.
        ValueError: a mapping holds outputs of no record; the output to judge is ambiguous.
        ApiError: the task cannot be bound to the records, or its model is not found.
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


def _answer(give: Callable[[], object], reading: Reading) -> Answer:
    """Return the `Answer` of what `give` returns, as a run's results, a function or a caller give it.

    This is the one place an output is obtained and read: whatever is raised is a failure of this record alone.
    """

    def given() -> object:
        value = give()
        return value if value is None or isinstance(value, FaultRecord | NotRun | Absent) else reading.read(value)

    value = guarded(given)
    if value is None:
        return Answer(none="missing")
    if isinstance(value, FaultRecord):
        return Answer(none="failed", fault=value)
    if isinstance(value, NotRun):
        return Answer(none="not_run", fault=value.because, reason=value.kind)
    if isinstance(value, Absent):
        return Answer(none="absent", reason=value.cause)
    return Answer(value=value)


def _prepare_outputs(name: str, given: Mapping[str, object], reading: Reading) -> Callable[[], Ran]:
    ids = {r.id for r in reading.records}
    unused = len(given.keys() - ids)
    if given and unused == len(given):
        raise ValueError(f"none of the outputs of {name!r} is of a record; they are given by record id")

    def run() -> Ran:
        answers = {r.id: _answer(functools.partial(given.get, r.id), reading) for r in reading.records}
        return ToolRow(name, "outputs", unused=unused), answers

    return run


def _arguments(record: Record, reading: Reading) -> dict[str, object]:
    """Return copies of what a function reads of `record`, so that it cannot change what the next tool is given."""
    names = reading.bind or {name: name for name in record.inputs}
    held = {argument: record.inputs[name] for argument, name in names.items()}
    return {
        argument: Path(reading.dataset.locate(ref.path))
        if isinstance(ref, FileInput)
        else kernel_value(copy.deepcopy(ref.value))
        for argument, ref in held.items()
    }


def _run_function(name: str, function: Callable[..., object], reading: Reading) -> Ran:
    spent = 0.0

    def call(record: Record) -> object:
        nonlocal spent
        arguments = _arguments(record, reading)
        began = time.perf_counter()
        try:
            given = function(*arguments.values()) if len(arguments) == 1 else function(**arguments)
        finally:
            spent += time.perf_counter() - began
        return copy.deepcopy(given)

    answers = {r.id: _answer(functools.partial(call, r), reading) for r in reading.records}
    what = getattr(function, "__qualname__", type(function).__qualname__)
    return ToolRow(name, "function", what=what, computed=len(answers), compute_s=spent), answers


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
        planned, unread = _plan_readable(functools.partial(plan_map, current, tool.task, bind=bind), reading)
    except REFUSALS as error:
        refusal = _message(error)
        return lambda: _refused(row, refusal, reading)
    except Exception as error:
        reraise(error)
    if planned is None:
        return lambda: (row, unread)
    run = functools.partial(_run_task, _planned(row, planned), planned, current, port, reading)

    def run_all() -> Ran:
        ran, answers = run()
        return ran, {r.id: unread.get(r.id) or answers[r.id] for r in reading.records}

    return run_all


def _plan_readable(plan: Callable[[Dataset], Plan], reading: Reading) -> tuple[Plan | None, dict[str, Answer]]:
    """Return the plan over the records whose files can be read, None for none, and the failure of each other one.

    Records are planned one by one only when the plan over all of them finds a file it cannot read.
    """
    try:
        return plan(reading.dataset), {}
    except InputUnreadable:
        pass
    kept: list[Record] = []
    unread: dict[str, Answer] = {}
    for record in reading.records:
        inputs = {
            name: FileInput(path=reading.dataset.locate(ref.path)) if isinstance(ref, FileInput) else ref
            for name, ref in record.inputs.items()
        }
        located = Record(id=record.id, entities=record.entities, inputs=inputs, sidecar=record.sidecar)
        try:
            plan(RecordSet([located]))
            kept.append(located)
        except InputUnreadable as error:
            unread[record.id] = Answer(none="failed", fault=FaultRecord.from_exception(error))
    return plan(RecordSet(kept)) if kept else None, unread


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
    except KeyboardInterrupt:
        raise
    except (*REFUSALS, Refused) as error:
        return _refused(row, _message(error), reading)
    except BaseException as error:  # noqa: BLE001 - this tool's run stops no other tool
        fault = FaultRecord.from_exception(error)
        return row, {r.id: Answer(none="failed", fault=fault) for r in reading.records}
    assert results.run is not None
    answers = {record.id: _answer(functools.partial(_output, given, port), reading) for record, given in results}
    return _with_time(row, results, results.run, port), answers


def _output(given: Output | FaultRecord | NotRun, port: str) -> object:
    return given.outputs[port] if isinstance(given, Output) else given


def _with_time(row: ToolRow, results: ResultSet, run: Run, port: str) -> ToolRow:
    """Return `row` with how many outputs were computed or reused, and the time that took."""
    ended = {element: event.kind for (_, element), event in terminal_events(run.events()).items()}
    requests = []
    reused = 0
    for index, (_, given) in enumerate(results):
        if not isinstance(given, Output) or port not in given.entries:
            continue
        if ended[(index,)] == "cache_hit":
            reused += 1
        else:
            requests.append(_worked(run, given.entries[port]))
    return replace(row, reused=reused, computed=len(requests), compute_s=request_time(requests) if requests else None)


def request_time(outputs: Iterable[tuple[datetime, datetime]]) -> float:
    """Return the seconds of the requests that gave `outputs`, each with the start and end of its own.

    The outputs of one batch share the start of their request, which lasts to the last of their ends.
    """
    requests: dict[datetime, datetime] = {}
    for start, end in outputs:
        requests[start] = max(end, requests.get(start, end))
    return sum((end - start).total_seconds() for start, end in requests.items())


def _worked(run: Run, entry: EntryAddress) -> tuple[datetime, datetime]:
    """Return when the request that wrote `entry` started and ended."""
    from senselab_core.runtime.execution.portable import JOB, read_context  # noqa: PLC0415 - needs pydra

    job: Mapping[str, Any] = read_context(run.store(), entry)[JOB]
    return datetime.fromisoformat(job["started"]), datetime.fromisoformat(job["ended"])
