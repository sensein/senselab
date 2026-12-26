"""The three kinds of tool a comparison takes, each run over a dataset to one `Answer` per record."""

import copy
import functools
import inspect
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Dataset, FileInput, Record
from senselab_core.kernel.license import LicenseConflict
from senselab_core.kernel.refused import Refused
from senselab_core.runtime.call import InputUnreadable
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.events import Event, terminal_events
from senselab_core.runtime.execution.executor import EntryAddress, FaultRecord
from senselab_core.runtime.execution.results import NotRun, Output, ResultSet
from senselab_core.runtime.execution.run import Run
from senselab_core.runtime.licenses import LicenseRefused
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.profiles import ExecutionProfile, NoBackend, NoDevice, UnlistedSource

from senselab._api.call import ConfiguredTask, reraise
from senselab._api.facade import Session, plan_map, results_on, session
from senselab.evaluation.scoring import guarded, kernel_value, refuse_class
from senselab.evaluation.time_limit import time_limit

P = TypeVar("P")

NoValue = Literal["failed", "refused", "absent", "not_run", "missing"]
"""Why a tool gave no value for a record."""

REFUSALS = (LicenseRefused, LicenseConflict, NoBackend, NoDevice, UnlistedSource)
"""The errors that say this host, profile or license policy cannot run a tool that is itself rightly given."""


@dataclass(frozen=True)
class Tool:
    """A configured task or a function, with how to run it.

    Attributes:
        task: The configured task, or the function.
        stack: One of the software stacks of a task's backends, to run on instead of the profile's choice.
        bind: The record input each port of the task, or argument of the function, reads. With it, the comparison's
            shared `bind` is not used for this tool.
    """

    task: ConfiguredTask | Callable[..., object]
    stack: str | None = None
    bind: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Refuse what cannot be run as asked.

        Raises:
            TypeError: `task` is a class instead of a configured task, or no function.
            ValueError: no backend of the task has `stack`, the task has no port that `bind` names, or a function is
                given a stack.
        """
        refuse_class(self.task)
        if not isinstance(self.task, ConfiguredTask):
            if not callable(self.task):
                raise TypeError(f"a Tool is a configured task or a function, not a {type(self.task).__name__}")
            if self.stack is not None:
                raise ValueError("a function has no stack; `stack` is for a configured task")
            return
        stacks = sorted({b.stack for b in self.task.registry.backends(self.task.name)})
        if self.stack is not None and self.stack not in stacks:
            raise ValueError(f"{self.task.name} has no stack {self.stack!r}; it has {stacks}")
        ports = self.task.spec.inputs
        if unknown := sorted(self.bind.keys() - ports.keys()):
            raise ValueError(f"{self.task.name} has no input {unknown[0]!r} to bind; it has {list(ports)}")


AnyTool = ConfiguredTask | Tool | Callable[..., object] | Mapping[str, object]
"""What a comparison takes as a tool."""


@dataclass(frozen=True)
class Answer:
    """What a tool gave for one record: its `value`, or `none`, why there is none, with the fault or reason.

    `seconds` is the time of the call that gave it, shared by the `batch` recordings of that call. It is None where
    nothing was computed, or the run keeps no time, as for a task that failed.
    """

    value: object = None
    none: NoValue | None = None
    fault: FaultRecord | None = None
    reason: str = ""
    seconds: float | None = None
    batch: int | None = None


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
        device_peak_bytes: The largest GPU memory the run's records hold; None for a tool that used none.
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
    device_peak_bytes: int | None = None


Ran = tuple[ToolRow, dict[str, Answer]]
"""How a tool ran, and its answer for each record by id."""


@dataclass(frozen=True)
class Reading:
    """What of a record a tool reads, and which output of a task is judged.

    `bind` maps a task's port, or a function's argument, to the record input it reads. `port` names the output; with
    none it is the task's one output of a type `accepts` takes, or with `every_port` all of them, as a mapping. `read`
    returns an output as the caller takes it. A call of a function is ended after `time_limit_s` seconds; a task is
    bounded by its profile. Tasks run on `session`, or on the one in force with none.
    """

    records: tuple[Record, ...]
    dataset: Dataset
    bind: Mapping[str, str]
    port: str | None
    accepts: Callable[[str], bool]
    read: Callable[[object], object]
    every_port: bool = False
    time_limit_s: float | None = None
    session: Session | None = None


def refuse_unbound(tools: Mapping[str, AnyTool], shared: Mapping[str, str], records: Sequence[Record]) -> None:
    """Refuse a `bind`, `shared` or of one of `tools`, that names an input a record does not have.

    Raises:
        ValueError: one does; the message has the input and how many records lack it.
    """
    bound = [shared, *(t.bind for t in tools.values() if isinstance(t, Tool))]
    for wanted in dict.fromkeys(source for bind in bound for source in bind.values()):
        if lacking := sum(wanted not in r.inputs for r in records):
            raise ValueError(f"{lacking} of {len(records)} recordings have no input {wanted!r}, which `bind` names")


def prepare(name: str, tool: AnyTool, reading: Reading) -> Callable[[], Ran]:
    """Return a function that runs `tool`. A task is planned now, so a call that is wrong is refused before any runs.

    Raises:
        TypeError: `tool` is none of the three kinds, or a function that does not take the inputs it would be given.
        ValueError: a mapping holds outputs of no record; the output to judge is ambiguous.
        ApiError: the task cannot be bound to the records, or its model is not found.
    """
    if isinstance(tool, Mapping):
        return _prepare_outputs(name, tool, reading)
    if isinstance(tool, ConfiguredTask) or (callable(tool) and not isinstance(tool, Tool)):
        tool = Tool(tool)
    if isinstance(tool, Tool):
        reading = replace(reading, bind=tool.bind) if tool.bind else reading
        if isinstance(tool.task, ConfiguredTask):
            return _prepare_task(name, tool, tool.task, reading)
        _check_arguments(name, tool.task, reading)
        return functools.partial(_run_function, name, tool.task, reading)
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


def _check_arguments(name: str, function: Callable[..., object], reading: Reading) -> None:
    """Refuse a function that cannot be called with the inputs of the records.

    Raises:
        TypeError: it does not take them; the message has the call and how to bind.
    """
    try:
        signature = inspect.signature(function)
    except ValueError:  # a builtin without one
        return
    for given in {tuple(reading.bind or record.inputs) for record in reading.records}:
        try:
            signature.bind(None) if len(given) == 1 else signature.bind(**dict.fromkeys(given))
        except TypeError as error:
            first = next(iter(signature.parameters), "argument")
            source = next(iter(reading.records[0].inputs), "input")
            raise TypeError(
                f"{name!r} takes {signature} and would be called with ({', '.join(f'{g}=' for g in given)}): {error}. "
                f"Say which record input each argument reads, as in Tool(function, bind={{{first!r}: {source!r}}}); "
                f"the records have {sorted({i for r in reading.records for i in r.inputs})}"
            ) from None


def _run_function(name: str, function: Callable[..., object], reading: Reading) -> Ran:
    spent: dict[str, float] = {}

    def call(record: Record) -> object:
        arguments = _arguments(record, reading)
        began = time.perf_counter()
        try:
            with time_limit(reading.time_limit_s):
                given = function(*arguments.values()) if len(arguments) == 1 else function(**arguments)
        finally:
            spent[record.id] = time.perf_counter() - began
        return copy.deepcopy(given)

    answered = {r.id: _answer(functools.partial(call, r), reading) for r in reading.records}
    answers = {i: replace(a, seconds=spent.get(i), batch=1) for i, a in answered.items()}
    what = getattr(function, "__qualname__", type(function).__qualname__)
    return ToolRow(name, "function", what=what, computed=len(answers), compute_s=sum(spent.values())), answers


def _output_port(task: ConfiguredTask, reading: Reading) -> str | None:
    """Return the output to judge, None for all of them."""
    if reading.every_port:
        return None
    outputs = task.spec.outputs
    fitting = [port for port, kind in outputs.items() if reading.accepts(kind)]
    if reading.port is not None and reading.port in outputs:
        fitting = [port for port in fitting if port == reading.port]
    if len(fitting) != 1:
        raise ValueError(
            f"{task.name} gives {dict(outputs)}, of which the metric can take {fitting or 'none'}; "
            "name one with CompareSettings(port=...), or give another metric"
        )
    return fitting[0]


def _session_of(task: ConfiguredTask, stack: str | None, current: Session) -> Session:
    """Return the session `task` runs on: with a stack, one of its own, on a profile that prefers that stack."""
    if stack is None:
        return current
    profile = current.execution if current.execution is not None else ExecutionProfile.load()
    preferences = {**profile.stack_preferences, task.name: (stack,)}
    store = current.store if current.pool is None else Path(current.pool.store.path)
    return replace(
        current, execution=profile.model_copy(update={"stack_preferences": preferences}), pool=None, store=store
    )


def _prepare_task(name: str, tool: Tool, task: ConfiguredTask, reading: Reading) -> Callable[[], Ran]:
    spec, port = task.spec, _output_port(task, reading)
    current = _session_of(task, tool.stack, reading.session or session())
    row = ToolRow(
        name,
        "task",
        what=f"{spec.name}@{spec.version}",
        model=None if task.model is None else str(task.model),
        params=task.params.model_dump(mode="json"),
    )
    bind = {p: source for p, source in reading.bind.items() if p in spec.inputs}
    try:
        planned, unread = plan_readable(
            functools.partial(plan_map, current, task, bind=bind), reading.dataset, reading.records
        )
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


def plan_readable(
    plan: Callable[[Dataset], P], dataset: Dataset, records: Sequence[Record]
) -> tuple[P | None, dict[str, Answer]]:
    """Return the plan over the records whose files can be read, None for none, and the failure of each other one.

    The unreadable ones are found by planning halves of `records`, only when the plan over all of them finds one.
    """
    try:
        return plan(dataset), {}
    except InputUnreadable:
        pass
    located = [_located(record, dataset) for record in records]
    unread = _unreadable(plan, located[: len(located) // 2]) | _unreadable(plan, located[len(located) // 2 :])
    kept = [record for record in located if record.id not in unread]
    return plan(RecordSet(kept)) if kept else None, unread


def _located(record: Record, dataset: Dataset) -> Record:
    """Return `record` with the paths of its files as they are, not under the dataset's root."""
    inputs = {
        name: FileInput(path=dataset.locate(ref.path)) if isinstance(ref, FileInput) else ref
        for name, ref in record.inputs.items()
    }
    return Record(id=record.id, entities=record.entities, inputs=inputs, sidecar=record.sidecar)


def _unreadable(plan: Callable[[Dataset], object], records: Sequence[Record]) -> dict[str, Answer]:
    """Return the failure of each of `records` whose file cannot be read."""
    if not records:
        return {}
    try:
        plan(RecordSet(records))
    except InputUnreadable as error:
        if len(records) == 1:
            return {records[0].id: Answer(none="failed", fault=FaultRecord.from_exception(error))}
        half = len(records) // 2
        return _unreadable(plan, records[:half]) | _unreadable(plan, records[half:])
    return {}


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


def _run_task(row: ToolRow, planned: Plan, current: Session, port: str | None, reading: Reading) -> Ran:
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
    return _with_time(row, results, results.run, answers)


def _output(given: Output | FaultRecord | NotRun, port: str | None) -> object:
    if not isinstance(given, Output):
        return given
    return given.outputs if port is None else given.outputs[port]


def _with_time(row: ToolRow, results: ResultSet, run: Run, answers: Mapping[str, Answer]) -> Ran:
    """Return `row` with how many outputs were computed or reused and what that took, and each answer with its time."""
    events = run.events()
    ended = {element: event.kind for (_, element), event in terminal_events(events).items()}
    worked: dict[str, tuple[datetime, datetime]] = {}
    reused = 0
    for index, (record, given) in enumerate(results):
        if not isinstance(given, Output) or not given.entries:
            continue
        if ended[(index,)] == "cache_hit":
            reused += 1
        else:
            worked[record.id] = _worked(run, next(iter(given.entries.values())))
    batches = Counter(start for start, _ in worked.values())
    timed = {
        i: replace(a, seconds=(worked[i][1] - worked[i][0]).total_seconds(), batch=batches[worked[i][0]])
        if i in worked
        else a
        for i, a in answers.items()
    }
    spent = request_time(worked.values()) if worked else None
    peak = _device_peak(events)
    return replace(row, reused=reused, computed=len(worked), compute_s=spent, device_peak_bytes=peak), timed


def _device_peak(events: Sequence[Event]) -> int | None:
    """Return the largest device peak the classes of the run's latest attempt closed with, None when none has one."""
    latest = max((e.ordinal for e in events), default=0)
    closed = [e.placement.closing for e in events if e.ordinal == latest and e.placement and e.placement.closing]
    return max((c.device_peak_bytes for c in closed if c.device_peak_bytes is not None), default=None)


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
