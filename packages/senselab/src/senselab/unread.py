"""The windows of a run for which an answer of the model could not be read."""

from collections.abc import Mapping
from dataclasses import dataclass

from senselab_core.kernel.graph import LeafGraph, split
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.results import JobReader, ResultSet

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
    plan = results.run.plan
    graph = plan.graph
    steps = [n.id for n in graph.nodes if n.task == "video.localize_events"]
    if not steps:
        return []
    from senselab_core.runtime.execution.portable import read_context, recorded_validations  # noqa: PLC0415 - pydra

    jobs, rows, found = results.run.jobs(), plan.manifest.rows, []
    for step in steps:
        for element, event in jobs.by_node.get(step, {}).items():
            if event.entry is None:
                continue
            notes = recorded_validations(read_context(results.run.store(), event.entry))
            if answers := sum(note["counts"].get("unparsed", 0) for note in notes):
                of = jobs.records(step, element)
                record = rows[of[0]].id if of is not None and len(of) == 1 else None
                start_ns, end_ns = _times(graph, jobs, step, element)
                found.append(UnreadWindow(step, record, start_ns, end_ns, answers))
    return found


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
