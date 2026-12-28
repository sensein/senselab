"""The three kinds of tool a comparison takes, each run over a dataset to one `Answer` per record."""

import contextlib
import copy
import errno
import functools
import inspect
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Dataset, FileInput, Record, StoredInput
from senselab_core.kernel.graph import split
from senselab_core.kernel.license import LicenseConflict
from senselab_core.kernel.refused import Refused
from senselab_core.runtime.audio_form import OtherForm
from senselab_core.runtime.call import InputMismatch, InputUnreadable
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.calls import CallFailed
from senselab_core.runtime.execution.events import Event, terminal_events
from senselab_core.runtime.execution.executor import (
    TIMED_OUT,
    AllocationTooShort,
    EntryAddress,
    FaultRecord,
    QueueHeld,
    RunCancelled,
)
from senselab_core.runtime.execution.results import NotRun, Output, ResultSet
from senselab_core.runtime.execution.run import Run
from senselab_core.runtime.execution.run import start as start_run
from senselab_core.runtime.licenses import LicenseRefused
from senselab_core.runtime.network import Offline
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.profiles import ExecutionProfile, NoBackend, NoDevice, UnlistedSource
from senselab_core.runtime.vllm_server import ServerFailed, ServiceUnavailable
from senselab_core.runtime.worker_client import WorkerOOMKilled, WorkerTimeout

from senselab._api.call import ConfiguredTask, reraise
from senselab._api.convert import CannotConvert
from senselab._api.facade import Session, plan_map, session
from senselab.evaluation.scoring import guarded, kernel_value, refuse_class
from senselab.evaluation.time_limit import TimeLimitReached, time_limit

P = TypeVar("P")

STOPPED_TYPES = frozenset({TIMED_OUT, WorkerTimeout.__name__, TimeLimitReached.__name__})
"""The types of the faults a time limit leaves: of a call on the pool, of a worker, of a function in this process."""
CRASHED = "JobCrashedWorker"
"""The type of the pool's fault of a job whose worker process died."""

CONVERTS = "compare(..., convert=True) averages the channels and resamples to the rate each tool takes"
"""What is added to the failure of a recording in a form a tool does not take."""

NoValue = Literal["failed", "refused", "absent", "not_run", "missing"]
"""Why a tool gave no value for a record."""

REFUSALS = (LicenseRefused, LicenseConflict, NoBackend, NoDevice, Offline, UnlistedSource)
"""The errors that say this host, profile or license policy cannot run a tool that is itself rightly given."""
MACHINE_TYPES = frozenset({"MemoryError", "StoreUnavailable", "EventWriteFailed", "Unplaceable"}) | {
    c.__name__ for c in (WorkerOOMKilled, ServiceUnavailable, ServerFailed, *REFUSALS)
}
"""The types of faults of the machine a tool runs on: its memory, its disk, a server or a license the tool needs."""
MACHINE_ERRORS = frozenset(
    {errno.ENOSPC, errno.EDQUOT, errno.ENOMEM, errno.EMFILE, errno.ENFILE, errno.EIO, errno.ESTALE}
)
"""The numbers of system errors that say the same."""
_ERRNO = re.compile(r"\[Errno (\d+)\]")
_HOST_MEMORY = re.compile(
    r"^(?!.*CUDA).*(killed for memory|MemoryError|unable to allocate|cannot allocate memory|bad_alloc|CPUAllocator)",
    re.IGNORECASE | re.DOTALL,
)
"""What a message says when the host's memory is used up, and not a GPU's."""


def of_machine(fault: FaultRecord) -> bool:
    """Whether `fault` is of the machine or of the tool's start, and says nothing of the tool on a recording."""
    said = _ERRNO.search(fault.message)
    memory = fault.type == "ResourceExhausted" and _HOST_MEMORY.search(fault.message) is not None
    return fault.load or memory or fault.type in MACHINE_TYPES or bool(said and int(said[1]) in MACHINE_ERRORS)


@dataclass(frozen=True)
class Tool:
    """A configured task or a function, with how to run it.

    Attributes:
        task: The configured task, or the function.
        stack: One of the software stacks of a task's backends, or the name of a backend, to run on instead of the
            profile's choice.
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
            ValueError: `stack` is none of the task's, the task has no port that `bind` names, or a function is
                given a stack.
        """
        refuse_class(self.task)
        if not isinstance(self.task, ConfiguredTask):
            if not callable(self.task):
                raise TypeError(f"a Tool is a configured task or a function, not a {type(self.task).__name__}")
            if self.stack is not None:
                raise ValueError("a function has no stack; `stack` is for a configured task")
            return
        stacks = sorted({n for b in self.task.registry.backends(self.task.name) for n in (b.stack, b.name)})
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
    nothing was computed, or the run keeps no time, as for a task that failed. `note` says what is particular about an
    output there is; one that could not be copied is `unread`, and its `value` None. `stopped` marks a call the time
    limit ended, `held` an error of a call that ended the pool's work for the tool, and `unasked` an error, or
    a job too short, that kept the tool from being given the record.
    """

    value: object = None
    none: NoValue | None = None
    fault: FaultRecord | None = None
    reason: str = ""
    seconds: float | None = None
    batch: int | None = None
    note: str = ""
    unread: bool = False
    stopped: bool = False
    held: bool = False
    unasked: bool = False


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
        device: The kind of device it was placed on, such as `cpu` or `cuda`.
        run: The run's id, the name of its directory.
        refusal: Why the whole tool could not run here.
        reused: How many recordings were read from the result store, not computed again.
        computed: How many recordings `compute_s` is over.
        compute_s: Seconds of computing, those of a batch counted once. Loading a task's model is not included; a
            function's time includes whatever it loads.
        unused: How many given outputs are of no record.
        device_peak_bytes: The largest GPU memory the run's records hold; None where they hold none.
    """

    tool: str
    kind: Literal["task", "function", "outputs"]
    what: str = ""
    model: str | None = None
    weights: str | None = None
    params: Mapping[str, object] = field(default_factory=dict)
    backend: str | None = None
    device: str | None = None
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
    bounded by its profile. Tasks run on `session`, or on the one in force with none, and their runs are kept under
    `run_root`. A tool is given up once the time limit or the death of its worker ended `end_after` of its calls,
    never with None. With `unread_ran`, a function whose output cannot be copied has run, else it failed. With `convert`
    each task is planned as `.map(convert=True)` plans it; None is for a caller that has no such choice.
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
    run_root: Path | None = None
    end_after: int | None = None
    unread_ran: bool = False
    convert: bool | None = None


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
    """Return copies of what a function reads of `record`, so that it cannot change what the next tool is given.

    Raises:
        TypeError: an input names a stored output, which only a task reads.
    """
    names = reading.bind or {name: name for name in record.inputs}
    found: dict[str, object] = {}
    for argument, name in names.items():
        ref = record.inputs[name]
        if isinstance(ref, StoredInput):
            raise TypeError(
                f"input {name!r} of record {record.id!r} names a stored output, which a function cannot read"
            )
        if isinstance(ref, FileInput):
            found[argument] = Path(reading.dataset.locate(ref.path))
        else:
            found[argument] = kernel_value(copy.deepcopy(ref.value))
    return found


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


def _called(function: Callable[..., object], record: Record, reading: Reading) -> Answer:
    """Return what `function` gave for `record`, a copy where it can be copied, with the time it took."""
    began = time.perf_counter()
    try:
        arguments = _arguments(record, reading)
        began = time.perf_counter()
        with time_limit(reading.time_limit_s):
            given = function(*arguments.values()) if len(arguments) == 1 else function(**arguments)
    except KeyboardInterrupt:
        raise
    except BaseException as error:  # noqa: BLE001 - one recording's error stops no other recording and no other tool
        spent, stopped = time.perf_counter() - began, isinstance(error, TimeLimitReached)
        return Answer(none="failed", fault=_raised(error), seconds=spent, batch=1, stopped=stopped)
    spent = time.perf_counter() - began
    notes = []
    if reading.time_limit_s is not None and spent > reading.time_limit_s:
        notes.append(f"it took longer than the time limit of {reading.time_limit_s:g} s, which could not end it")
    held = guarded(lambda: copy.deepcopy(given))
    if isinstance(held, FaultRecord) and reading.unread_ran:
        answer = Answer(unread=True)
        notes.append(f"its output was not checked: a {type(given).__name__} cannot be copied")
    else:
        answer = _answer(lambda: held, reading)
    return replace(answer, seconds=spent, batch=1, note="; ".join(notes))


def _raised(error: BaseException) -> FaultRecord:
    """Return the fault of what a function raised; that of a task it called is the task's own."""
    for link in (error, error.__cause__):
        if isinstance(link, CallFailed):
            return link.failure
    return FaultRecord.from_exception(error, item=True)


def _given_up(faults: Iterable[FaultRecord | None], reading: Reading) -> str:
    """Return why a tool whose calls ended in `faults` is not tried any more, empty while it is.

    Only a call past its time limit and a worker that died count: another error says nothing of the next recording.
    """
    kinds = [f.type for f in faults if f is not None]
    stops, deaths = sum(k in STOPPED_TYPES for k in kinds), kinds.count(CRASHED)
    if reading.end_after is None or stops + deaths < reading.end_after:
        return ""
    why = ["the time limit stopped it"] * bool(stops) + ["its worker died"] * bool(deaths)
    return f"given up, as {' or '.join(why)} {stops + deaths} time{'s' * (stops + deaths > 1)}"


def _run_function(name: str, function: Callable[..., object], reading: Reading) -> Ran:
    answers: dict[str, Answer] = {}
    for record in reading.records:
        why = _given_up((a.fault for a in answers.values() if a.stopped), reading)
        answers[record.id] = Answer(none="not_run", reason=why) if why else _called(function, record, reading)
    spent = [a.seconds for a in answers.values() if a.seconds is not None]
    what = getattr(function, "__qualname__", type(function).__qualname__)
    return ToolRow(name, "function", what=what, computed=len(spent), compute_s=sum(spent)), answers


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
            functools.partial(plan_map, current, task, bind=bind, convert=bool(reading.convert)),
            reading.dataset,
            reading.records,
            "" if reading.convert is not False else CONVERTS,
        )
        if planned is not None:
            planned.refuse_unlicensed()
    except (*REFUSALS, CannotConvert) as error:
        refusal = _message(error)
        return lambda: _refused(row, refusal, reading)
    except Exception as error:
        reraise(error)
    if planned is None:
        return lambda: (row, unread)

    def of(records: Sequence[Record]) -> Plan:
        given = RecordSet([located(r, reading.dataset) for r in records])
        return plan_map(current, task, given, bind, convert=bool(reading.convert))

    def run_all() -> Ran:
        reads = replace(reading, records=tuple(r for r in reading.records if r.id not in unread))
        ran, answers = _run_task(_Attempts(_planned(row, planned), current, port, reads, of), planned)
        return ran, {r.id: unread.get(r.id) or answers[r.id] for r in reading.records}

    return run_all


def plan_readable(
    plan: Callable[[Dataset], P], dataset: Dataset, records: Sequence[Record], way: str = ""
) -> tuple[P | None, dict[str, Answer]]:
    """Return the plan over the records the task can be given, None for none, and the failure of each other one.

    A record fails when a file of it cannot be read, when it holds sound in a form the task does not take, or when one
    run cannot keep it apart from a record before it (`refuse_two_clocks`); `way` is added to what is said of the
    second. They are found by planning halves of `records`, only when the plan over all finds one.

    Raises:
        InputMismatch: a record alone does not fit the task.
    """
    try:
        return plan(dataset), {}
    except (InputMismatch, InputUnreadable, OtherForm):
        pass
    here = [located(record, dataset) for record in records]
    unread = _unreadable(plan, here[: len(here) // 2], way) | _unreadable(plan, here[len(here) // 2 :], way)
    kept = [record for record in here if record.id not in unread]
    try:
        return plan(RecordSet(kept)) if kept else None, unread
    except InputMismatch:
        unread |= _clashing(plan, [], kept)
    return plan(RecordSet([record for record in kept if record.id not in unread])), unread


def _clashing(
    plan: Callable[[Dataset], object], before: Sequence[Record], records: Sequence[Record]
) -> dict[str, Answer]:
    """Return the failure of each of `records` that does not fit in one plan with `before` and those kept before it.

    They are found by planning halves of `records`.
    """
    try:
        plan(RecordSet([*before, *records]))
    except InputMismatch as error:
        if len(records) == 1:
            plan(RecordSet(records))
            return {records[0].id: _failed(error)}
    else:
        return {}
    first, second = records[: len(records) // 2], records[len(records) // 2 :]
    clashing = _clashing(plan, before, first)
    return clashing | _clashing(plan, [*before, *(r for r in first if r.id not in clashing)], second)


def located(record: Record, dataset: Dataset) -> Record:
    """Return `record` with the paths of its files as they are, not under the dataset's root."""
    inputs = {
        name: FileInput(path=dataset.locate(ref.path)) if isinstance(ref, FileInput) else ref
        for name, ref in record.inputs.items()
    }
    return Record(id=record.id, entities=record.entities, inputs=inputs, sidecar=record.sidecar)


def _failed(error: Exception, note: str = "") -> Answer:
    if note:
        error.add_note(note)
    return Answer(none="failed", fault=FaultRecord.from_exception(error, item=True))


def _unreadable(plan: Callable[[Dataset], object], records: Sequence[Record], way: str) -> dict[str, Answer]:
    """Return the failure of each of `records` that `plan_readable` leaves out."""
    if not records:
        return {}
    try:
        plan(RecordSet(records))
    except (InputMismatch, InputUnreadable) as error:
        if len(records) == 1:
            if isinstance(error, InputMismatch):
                raise
            return {records[0].id: _failed(error)}
        half = len(records) // 2
        return _unreadable(plan, records[:half], way) | _unreadable(plan, records[half:], way)
    except OtherForm as error:
        answers = {form: _failed(error.of_one(form), way) for form in error.forms}
        others = {i: answers[form] for form, ids in error.forms.items() for i in ids}
        return others | _unreadable(plan, [r for r in records if r.id not in others], way)
    return {}


def _node(planned: Plan) -> str:
    """Return the node of the task in its plan, where the steps of `convert` may be before it."""
    return split(next(iter(planned.logical.graph.outputs.values())))[0]


def _planned(row: ToolRow, planned: Plan) -> ToolRow:
    name = _node(planned)
    node, model = planned.placement.nodes[name], planned.logical.models[name]
    return replace(
        row,
        backend=f"{node.backend}@{node.backend_version}",
        device=node.device,
        model=None if model is None else str(model.ref),
        weights=None if model is None else model.identity,
        run=planned.hash,
    )


def _message(error: Exception) -> str:
    return " ".join(str(error).split()) or type(error).__name__


def _refused(row: ToolRow, refusal: str, reading: Reading) -> Ran:
    return replace(row, refusal=refusal), {r.id: Answer(none="refused", reason=refusal) for r in reading.records}


@dataclass(frozen=True)
class _Tried:
    """A run that ended: its results, the error that ended it, and why its tool was given up."""

    results: ResultSet
    error: BaseException | None = None
    ended: str = ""


def _wait(run: Run, planned: Plan, reading: Reading) -> str:
    """Wait for `run`, cancelling it once its tool is given up (`_given_up`), and return why, empty when it was not."""
    profile = None if reading.end_after is None else planned.execution
    while profile is not None and not run.wait(profile.pool.event_poll_s).done:
        if why := _given_up((e.failure for e in terminal_events(run.events(own=True)).values()), reading):
            run.cancel()
            with contextlib.suppress(RunCancelled):
                run.wait()
            return why
    run.wait()  # its events can say it is done before it has ended
    return ""


def _tried(planned: Plan, current: Session, reading: Reading) -> _Tried:
    """Run `planned` to its end, however it ends.

    Raises:
        Refused: the run was refused as a whole, before a recording was tried.
    """
    run = start_run(planned, current.pool, store=current.store, run_root=reading.run_root)
    try:
        ended = _wait(run, planned, reading)
    except KeyboardInterrupt:
        raise
    except BaseException as error:  # noqa: BLE001 - what the run finished is kept
        if isinstance(error, (*REFUSALS, Refused)) and not isinstance(error, (QueueHeld, AllocationTooShort)):
            raise
        return _Tried(run.results(own=True), error)
    return _Tried(run.results(own=True), ended=ended)


@dataclass
class _Attempts:
    """The runs of one task: how it was run so far, its answers, and whether the pool is `renewed` for the next run."""

    row: ToolRow
    current: Session
    port: str | None
    reading: Reading
    plan: Callable[[Sequence[Record]], Plan]
    answers: dict[str, Answer] = field(default_factory=dict)
    renewed: bool = False

    def run(self, records: Sequence[Record], planned: Plan) -> None:
        """Run `planned`, the task on `records`, and again by halves those that an error kept from an end.

        One recording can break the task for the others, so an error is a recording's only when it was run by itself, on
        a new pool.
        """
        tried = _tried(planned, self.current, self.reading)
        row, given = _read(self.row, tried, self.port, self.reading)
        self.row = _together(self.row, row)
        self.answers |= given
        held = [r for r in records if given[r.id].held]
        alone, self.renewed = self.renewed and len(records) == 1, bool(held)
        if held and not alone:
            half = (len(held) + 1) // 2
            self.again(held[:half])
            self.again(held[half:])

    def again(self, records: Sequence[Record]) -> None:
        """Run the task on `records` on a new pool, unless it was given up; one that was given is not replaced."""
        if not records:
            return
        why = _given_up((a.fault for a in self.answers.values()), self.reading)
        if not why and self.current.pool is not None:
            why = "a recording ended the tool's worker, and the pool that was given holds the tool since"
        if why:
            self.answers |= {r.id: replace(self.answers[r.id], none="not_run", reason=why) for r in records}
            return
        try:
            self.run(records, self.plan(records))
        except KeyboardInterrupt:
            raise
        except BaseException as error:  # noqa: BLE001 - these recordings' error stops no others
            fault = FaultRecord.from_exception(error)
            self.answers |= {r.id: Answer(none="failed", fault=fault, unasked=True) for r in records}


def _run_task(attempts: _Attempts, planned: Plan) -> Ran:
    """Run a task on every recording, and again on those an error of another recording kept from an end."""
    records = attempts.reading.records
    try:
        attempts.run(records, planned)
    except KeyboardInterrupt:
        raise
    except (*REFUSALS, Refused) as error:
        return _refused(attempts.row, _message(error), attempts.reading)
    except BaseException as error:  # noqa: BLE001 - this tool's run stops no other tool
        fault = FaultRecord.from_exception(error)
        return attempts.row, {r.id: Answer(none="failed", fault=fault, unasked=True) for r in records}
    return attempts.row, attempts.answers


def _read(row: ToolRow, tried: _Tried, port: str | None, reading: Reading) -> Ran:
    """Return `row` with what a run took, and its answers; a recording with no end has the error that ended the run."""
    results, error = tried.results, tried.error
    assert results.run is not None
    answers = {record.id: _answer(functools.partial(_output, given, port), reading) for record, given in results}
    for name, answer in answers.items():
        if answer.none == "not_run" and tried.ended:
            answers[name] = Answer(none="not_run", reason=tried.ended)
        elif answer.none == "not_run" and isinstance(error, QueueHeld):
            answers[name] = Answer(none="failed", fault=error.cause, held=error.of_call, unasked=not error.of_call)
        elif answer.none == "not_run" and isinstance(error, AllocationTooShort):
            asks = error.setting
            if asks == "timeouts.request_s" and reading.time_limit_s is not None:
                asks = "time_limit_s"
            answers[name] = Answer(
                none="not_run", reason=f"{error.why}: use a longer job, or lower {asks}", unasked=True
            )
        elif answer.none == "not_run" and error is not None:
            answers[name] = Answer(none="failed", fault=FaultRecord.from_exception(error), unasked=True)
        elif answer.fault is not None and answer.fault.type in STOPPED_TYPES:
            answers[name] = replace(answer, stopped=True)
    return _with_time(
        replace(row, reused=0, computed=0, compute_s=None, device_peak_bytes=None), results, results.run, answers
    )


def _together(first: ToolRow, second: ToolRow) -> ToolRow:
    """Return `first` with what the run of `second` took added."""
    spent = [s for s in (first.compute_s, second.compute_s) if s is not None]
    peaks = [p for p in (first.device_peak_bytes, second.device_peak_bytes) if p is not None]
    return replace(
        first,
        reused=first.reused + second.reused,
        computed=first.computed + second.computed,
        compute_s=sum(spent) if spent else None,
        device_peak_bytes=max(peaks, default=None),
    )


def _output(given: Output | FaultRecord | NotRun, port: str | None) -> object:
    if not isinstance(given, Output):
        return given
    return given.outputs if port is None else given.outputs[port]


def _with_time(row: ToolRow, results: ResultSet, run: Run, answers: Mapping[str, Answer]) -> Ran:
    """Return `row` with how many outputs were computed or reused and what that took, and each answer with its time."""
    events = run.events(own=True)
    task = _node(run.plan)
    ended = {element: event.kind for (node, element), event in terminal_events(events).items() if node == task}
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
