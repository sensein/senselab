"""The windows of a run for which an answer of the model could not be read."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from senselab_core.kernel.graph import LeafGraph, split
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.execution.events import Event
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.results import JobReader, ResultSet
from senselab_core.runtime.execution.run import Run

__all__ = ["UnreadWindow", "unread_windows"]


@dataclass(frozen=True)
class UnreadWindow:
    """A window with an answer of the model that could not be read: its record and its times on the video's clock.

    `step` is the id of the plan's node that asked about it: a run may have several over the same windows.
    `answers` is how many of its answers could not be read: a window too long for one answer is asked in parts.
    `record` is None for a task that ran once for the run; the times are None for one that was given no windows.
    """

    step: str
    record: str | None
    start_ns: int | None
    end_ns: int | None
    answers: int


def unread_windows(results: ResultSet) -> list[UnreadWindow]:
    """Return the windows of each `video.localize_events` step of a run with an answer that could not be read.

    With the default model such a window counts as one without events, so its events are missing from `segments` and
    `points`; with Muse Glimmer it is also in `failed`. The answers were counted when they were made, and the stored
    results keep the counts: an earlier run is read by `senselab.resume`, which asks the model nothing again. Only the
    number is kept, not the text of an answer. A window with some items that were dropped from an answer that could be
    read is not listed.

    Raises:
        ValueError: `results` is not a run's.
        FileNotFoundError: a result of the step is no longer in the run's store.
        OSError, ValueError, LookupError: a stored result cannot be read.
    """
    if results.run is None:
        raise ValueError("these results are not of a run: give what senselab.run or senselab.resume returned")
    found = []
    for step, element, answers in noted(results.run, "video.localize_events", "unparsed"):
        start_ns, end_ns = _times(results.run.plan.graph, results.run.jobs(), step, element)
        found.append(UnreadWindow(step, record_of(results.run, step, element), start_ns, end_ns, answers))
    return found


def record_of(run: Run, step: str, element: tuple[int, ...]) -> str | None:
    """Return the id of the record that job `element` of `step` is about, None for a job of several."""
    of = run.jobs().records(step, element)
    return run.plan.manifest.rows[of[0]].id if of is not None and len(of) == 1 else None


def noted(run: Run, task: str, count: str) -> Iterator[tuple[str, tuple[int, ...], int]]:
    """Yield the step, the element, and the `count` its worker noted, of each job of `task` with any."""
    for step, element, event in _ended(run, task):
        if number := sum(note.counts.get(count, 0) for note in event.validation):
            yield step, element, number


def contexts(run: Run, task: str) -> Iterator[tuple[str, tuple[int, ...], Mapping[str, Any]]]:
    """Yield the step, the element, and the recorded context of each job of `task` that has a result.

    Raises:
        FileNotFoundError, OSError, ValueError, LookupError: a stored result is gone or cannot be read.
    """
    for step, element, event in _ended(run, task):
        if event.entry is not None:
            from senselab_core.runtime.execution.portable import read_context  # noqa: PLC0415 - needs pydra

            yield step, element, read_context(run.store(), event.entry)


def _ended(run: Run, task: str) -> Iterator[tuple[str, tuple[int, ...], Event]]:
    """Yield the step, the element, and the last event of each job of `task`."""
    jobs = run.jobs()
    for step in [n.id for n in run.plan.graph.nodes if n.task == task]:
        for element, event in jobs.by_node.get(step, {}).items():
            yield step, element, event


def count_in(context: Mapping[str, Any], count: str) -> int:
    """Return the sum of the `count` in the notes of an entry's recorded `context`."""
    from senselab_core.runtime.execution.portable import recorded_validations  # noqa: PLC0415 - needs pydra

    return sum(note["counts"].get(count, 0) for note in recorded_validations(context))


def _times(graph: LeafGraph, jobs: JobReader, step: str, element: tuple[int, ...]) -> tuple[int | None, int | None]:
    """Return the start and end of the window that job `element` of `step` was asked about, None for no windows."""
    clips = next((split(e.source)[0] for e in graph.edges if e.target == f"{step}.video" and e.kind == "map"), None)
    if clips is None or not any(n.id == clips and n.task == "signal.crop" for n in graph.nodes):
        return None, None
    [[cut]] = [jobs.matching(node, at) for node, at in jobs.reads(step, element) if node == clips]
    found = jobs.value("extents", cut)
    if isinstance(found, FaultRecord):
        return None, None
    extents = from_wire_form(found[2]) if isinstance(found[2], Mapping) else found[2]
    assert isinstance(extents, Intervals)
    return int(extents.start_ns[element[-1]]), int(extents.end_ns[element[-1]])
