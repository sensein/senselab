"""What failed in a run or a call, in words that hold nothing of the data: `safe_summary`.

A summary is built from counts, numbers, and the names of what is shipped: the tasks of senselab, and the code of
senselab, of the packages its locks name and of the standard library (`shipped`). No message, path, record id or value
is in it.
"""

import functools
import json
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from importlib import metadata, resources
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, StringConstraints
from senselab_core.kernel._base import Frozen
from senselab_core.kernel.graph import INPUT, node_splits
from senselab_core.kernel.rounds import round_of
from senselab_core.runtime.execution.events import Event, JobState, chosen_roots, run_dir_of, terminal_events
from senselab_core.runtime.execution.executor import FaultName, FaultRecord, QueueHeld, Raised
from senselab_core.runtime.execution.results import ResultSet
from senselab_core.runtime.execution.run import Run, latest_attempt
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.storage import PRIVATE_DIR, publish

from senselab._api.facade import session
from senselab._api.shipped_code import shipped

OWN_CODE = "own code"
"""Stands for code and classes that neither senselab, its locked packages nor the standard library ships."""
NOT_STATED = "not stated"
"""Stands for the class of a fault whose record does not state it."""
NUMBERS = f"{PRIVATE_DIR}/record_numbers.json"
"""The file in a run's folder with the record each number of its summary stands for."""
_LISTED_RECORDS = 20
_DATA = resources.files("senselab").joinpath("data")


@functools.cache
def _shipped_tasks() -> frozenset[str]:
    """Return the names of the tasks senselab ships."""
    declared = json.loads(_DATA.joinpath("code_versions.json").read_text("utf-8"))["declarations"]
    return frozenset(name for name in declared if "/" not in name)


def _code(name: str) -> str:
    """Return `name` when senselab, its packages or Python ship it (`shipped`), else `OWN_CODE`."""
    return name if name == NOT_STATED else shipped(name) or OWN_CODE


def _task(name: str) -> str:
    """Return `name`, the name of a shipped task or `own tool <n>`.

    Raises:
        ValueError: it is neither.
    """
    if name not in _shipped_tasks() and re.fullmatch(r"own tool [0-9]+", name) is None:
        raise ValueError("a summary names only the tasks senselab ships")
    return name


Code = Annotated[str, AfterValidator(_code)]
"""A class or a place in code, `OWN_CODE` for one that is not shipped."""
Task = Annotated[str, AfterValidator(_task)]
"""A shipped task, or `own tool <n>`."""
Number = Annotated[int, Field(ge=0)]


class SafeFault(Frozen):
    """One fault: the step and the record it was of, by number, its class, where it was raised, and its attempt.

    `step` is None for a fault of no step and `record` for one of no single record. `kind` is the class of the exception
    and `at` the code that raised it, innermost first. `job_id` is the Slurm job the attempt was started in.
    """

    step: Number | None = None
    task: Task | None = None
    record: Number | None = None
    fault: FaultName
    kind: Code
    at: tuple[Code, ...] = ()
    attempt: Number | None = None
    job_id: Annotated[str, StringConstraints(pattern=r"^[0-9]+$")] | None = None


class SafeStep(Frozen):
    """One step of a run: its number, its task and its jobs by state."""

    step: Number
    task: Task
    jobs: Mapping[JobState, Number]


class SafeSummary(Frozen):
    """What a run or a call did, with nothing of its data (`safe_summary`); `str` gives it as text."""

    senselab: Annotated[str, StringConstraints(pattern=r"^[0-9]+(\.[0-9a-z]+)*(\+[0-9a-z.]+)?$")]
    state: Literal["done", "not done", "cancelled", "held", "refused"]
    records: Number | None = None
    attempts: Number | None = None
    steps: tuple[SafeStep, ...] = ()
    faults: tuple[SafeFault, ...] = ()

    def __str__(self) -> str:
        """Return the summary as text: a line for each step, and one for all faults that differ in the record alone."""
        lines = [f"senselab {self.senselab}: {self.state}"]
        if self.records is not None:
            lines[0] += f"; records: {self.records}; attempts: {self.attempts}"
        for step in self.steps:
            jobs = ", ".join(f"{n} {state}" for state, n in step.jobs.items() if n)
            lines.append(f"step {step.step}, {step.task}: {jobs or 'no jobs'}")
        alike: dict[SafeFault, list[int]] = {}
        for fault in self.faults:
            alike.setdefault(fault.model_copy(update={"record": None}), []).extend(
                [] if fault.record is None else [fault.record]
            )
        for fault, records in alike.items():
            lines.append(_fault_line(fault, sorted(set(records))))
        if any(alike.values()):
            lines.append(
                f"The numbers of the records were drawn at random. Which record each is stands in `{NUMBERS}` in the "
                "run's folder, for whoever has the data."
            )
        return "\n".join(lines)


def _fault_line(fault: SafeFault, records: list[int]) -> str:
    where = "" if fault.step is None else f" in step {fault.step}, {fault.task}"
    line = f"{fault.fault} fault{where}: {fault.kind} at {' < '.join(fault.at) or NOT_STATED}"
    if fault.attempt is not None:
        line += f"; attempt {fault.attempt}"
    if fault.job_id is not None:
        line += f", Slurm job {fault.job_id}"
    if records:
        more = len(records) - _LISTED_RECORDS
        line += f"; records {', '.join(map(str, records[:_LISTED_RECORDS]))}" + (
            f" and {more} more" if more > 0 else ""
        )
    return line


def safe_summary(of: ResultSet | Run | Plan | str | BaseException) -> SafeSummary:
    """Return what failed in a run, or in the call or plan that raised an exception, safe to send to someone else.

    `of` is the results of a run, the run, its plan or plan hash (looked up as `resume` does), or an exception. The
    summary has the version of senselab, the number of records and attempts, each step's jobs by state, and for each
    fault its step, its record by a number drawn at random for the run (`NUMBERS`), its fault class, the class of the
    exception, the code that raised it and the Slurm job. Your own tools read `own tool 1`, and your own code `own
    code`. It holds no message, name, path, text or hash; the messages, the logs, `status()` and the folder of a run do.

    Raises:
        FileNotFoundError: there is no such run.
        ValueError: `of` are results that are of no run.
    """
    if isinstance(of, BaseException):
        fault = _raised_fault(of)
        return SafeSummary(senselab=metadata.version("senselab"), state="refused", faults=(fault,))
    return _of_run(_run_of(of))


def _run_of(of: ResultSet | Run | Plan | str) -> Run:
    if isinstance(of, Run):
        return of
    if isinstance(of, ResultSet):
        if of.run is None:
            raise ValueError("these results are of no run")
        return of.run
    current = session()
    _, root = chosen_roots(current.store, None, current.pool)
    return Run(run_dir_of(of if isinstance(of, str) else of.hash, root))


def _raised_fault(error: BaseException) -> SafeFault:
    """Return the fault `error` states, or what it was raised from, else the one it is."""
    link: BaseException | None = error
    while link is not None:
        record = link.cause if isinstance(link, QueueHeld) else getattr(link, "failure", None)
        if isinstance(record, FaultRecord):
            return SafeFault(fault=record.fault, **_named(record.raised))
        link = link.__cause__
    record = FaultRecord.from_exception(error)
    return SafeFault(fault=record.fault, **_named(record.raised))


def _named(raised: Raised | None) -> dict[str, object]:
    return {"kind": NOT_STATED} if raised is None else {"kind": raised.error, "at": raised.at}


def _of_run(run: Run) -> SafeSummary:
    plan, status, events = run.plan, run.status(), run.events()
    graph = plan.graph
    tasks = _task_names(leaf.node.task for leaf in graph.nodes)
    numbers = {leaf.id: n for n, leaf in enumerate(graph.nodes, 1)}
    jobs: dict[int, Counter[JobState]] = {n: Counter() for n in numbers.values()}
    for node, counts in status.nodes.items():
        jobs[numbers[round_of(graph, node)[0]]].update(counts)
    per_record = {numbers[path] for path, splits in node_splits(plan.graph).items() if splits[:1] == (INPUT,)}

    drawn = _drawn(run)
    ends = [e for e in terminal_events(events).values() if e.failure is not None]
    slurm = {attempt: run.job_id(attempt) for attempt in {e.attempt for e in ends}}

    def fault(event: Event, record: FaultRecord) -> SafeFault:
        step = numbers[round_of(graph, str(event.node))[0]]
        element = event.job.element if event.job is not None and step in per_record else ()
        return SafeFault(
            step=step,
            task=tasks[step - 1],
            record=drawn[plan.manifest.rows[element[0]].id] if element else None,
            fault=record.fault,
            **_named(record.raised),
            attempt=event.ordinal,
            job_id=slurm[event.attempt],
        )

    faults = [fault(e, e.failure) for e in ends if e.failure is not None]
    if status.held:
        held = run.job_id(latest_attempt(run.run_dir))
        faults.append(SafeFault(fault="infrastructure", **_named(run.held_by()), job_id=held))
    ended = "cancelled" if status.cancelled else "done" if status.done else "not done"
    return SafeSummary(
        senselab=metadata.version("senselab"),
        state="held" if status.held else ended,
        records=len(plan.manifest.rows),
        attempts=max((e.ordinal for e in events), default=0),
        steps=tuple(SafeStep(step=n, task=tasks[n - 1], jobs=dict(jobs[n])) for n in numbers.values()),
        faults=tuple(sorted(faults, key=lambda f: (f.step or 0, f.record or 0))),
    )


def _drawn(run: Run) -> dict[str, int]:
    """Return the number of each record of `run`: drawn at random when first asked for, and kept in its `NUMBERS`."""
    path = run.run_dir / NUMBERS
    if not path.is_file():
        ids = [row.id for row in run.plan.manifest.rows]
        random.SystemRandom().shuffle(ids)
        publish(path, json.dumps(dict(enumerate(ids, 1)), indent=1).encode())
    return {record: int(n) for n, record in json.loads(path.read_text("utf-8")).items()}


def _task_names(tasks: Iterable[str]) -> list[str]:
    """Return each of `tasks` by its name when senselab ships it, else as `own tool <n>`, one number for each."""
    given, own = list(tasks), dict[str, str]()
    for task in given:
        if task not in _shipped_tasks():
            own.setdefault(task, f"own tool {len(own) + 1}")
    return [own.get(task, task) for task in given]
