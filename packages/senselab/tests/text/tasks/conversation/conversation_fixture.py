"""Scripted conversations and the conversation tasks run on them."""

from collections.abc import Mapping, Sequence
from types import ModuleType
from typing import Any

import numpy
from senselab.text.tasks.conversation import turns
from senselab_core.kernel.results import Intervals, Transcript, TranscriptNode
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_worker.units import NS_PER_S

CLOCK = "clock:a"
MS = 1_000_000
Line = tuple[str, float, float, str]
"""A speaker, a start and an end in seconds, and words said evenly between them."""


def words(*lines: Line) -> tuple[Transcript, Intervals]:
    """Return the transcript of `lines`, one segment each, and the speaker of each of its words."""
    segments, starts, ends, speakers = [], [], [], []
    for speaker, start, end, text in lines:
        said = text.split()
        edges = numpy.linspace(start * NS_PER_S, end * NS_PER_S, len(said) + 1).round().astype(int).tolist()
        spans = [Span(start_ns=a, end_ns=b, clock_id=CLOCK) for a, b in zip(edges, edges[1:], strict=False)]
        nodes = tuple(TranscriptNode(text=w, span=s) for w, s in zip(said, spans, strict=True))
        segments.append(TranscriptNode(text=text, children=nodes))
        starts += edges[:-1]
        ends += edges[1:]
        speakers += [speaker] * len(said)
    extent = Span(start_ns=0, end_ns=max(ends, default=0), clock_id=CLOCK)
    transcript = Transcript(segments=tuple(segments), extent=extent, time_step_ns=MS)
    return transcript, rows(starts, ends, speakers)


def rows(starts: Sequence[int], ends: Sequence[int], labels: Sequence[str], **columns: Sequence[float]) -> Intervals:
    """Return labelled rows, times in ns, with `columns` of values in unit `1`."""
    return Intervals(
        start_ns=numpy.array(starts, dtype=numpy.int64),
        end_ns=numpy.array(ends, dtype=numpy.int64),
        label=numpy.array(labels, dtype=str),
        clock_id=CLOCK,
        time_step_ns=MS,
        value_names=tuple(columns),
        value_units=("1",) * len(columns),
        values=numpy.array(list(columns.values()), dtype=float).T if columns else None,
    )


def seconds(spans: Sequence[tuple[float, float]]) -> tuple[list[int], list[int]]:
    """Return the starts and ends of `spans` in ns."""
    return [round(a * NS_PER_S) for a, _ in spans], [round(b * NS_PER_S) for _, b in spans]


def run(worker: ModuleType, inputs: Mapping[str, Any], state: Any = None, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return the outputs of `worker` for one item, or raise its fault."""
    item = {"id": "a", "inputs": {port: wire_form(value, READER) for port, value in inputs.items()}}
    [result] = worker.handle(state, [item], {"backend_params": {}, **params})
    if "error" in result:
        raise result["error"]
    return {port: from_wire_form(value) for port, value in result["outputs"].items()}


def turned(*lines: Line, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return the outputs of `text.turns` on `lines`."""
    transcript, speakers = words(*lines)
    return run(turns, {"transcript": transcript, "speakers": speakers}, **params)


def said(*lines: Line) -> dict[str, Any]:
    """Return the `transcript` and `speakers` the other conversation tasks take, for `lines`."""
    found = turned(*lines)
    return {"transcript": found["transcript"], "speakers": found["turns"]}


def column(table: Intervals, name: str) -> list[float]:
    """Return the values of column `name`."""
    assert table.values is not None
    values: list[float] = table.values[:, table.value_names.index(name)].tolist()
    return values


def of(table: Intervals, speaker: str) -> dict[str, float]:
    """Return the columns of the row labelled `speaker`, by name."""
    assert table.values is not None
    [row] = numpy.flatnonzero(table.label == speaker)
    return dict(zip(table.value_names, table.values[row].tolist(), strict=True))
