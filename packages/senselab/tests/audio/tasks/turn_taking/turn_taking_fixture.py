"""Inputs of the turn-taking tasks for their tests: rows of labelled intervals in seconds, and one-item runs."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form

S = 1_000_000_000
"""Nanoseconds in a second: the unit the tests write times in."""
CLOCK = "clock"
STEP_NS = 1_000_000
Row = tuple[Any, float, float]


def intervals(*rows: Row, clock: str = CLOCK) -> Intervals:
    """Return intervals from rows `(label, start_s, end_s)`."""
    return Intervals(
        start_ns=numpy.array([round(r[1] * S) for r in rows], dtype=numpy.int64),
        end_ns=numpy.array([round(r[2] * S) for r in rows], dtype=numpy.int64),
        label=numpy.array([r[0] for r in rows], dtype=None if rows else str),
        clock_id=clock,
        time_step_ns=STEP_NS,
    )


def rows(found: Intervals) -> list[Row]:
    """Return `found` as rows `(label, start_s, end_s)`."""
    return [
        (label, start / S, end / S)
        for label, start, end in zip(found.label.tolist(), found.start_ns.tolist(), found.end_ns.tolist(), strict=True)
    ]


def column(found: Intervals, name: str) -> list[float]:
    """Return the value column `name` of `found`."""
    assert found.values is not None
    values: list[float] = found.values[:, found.value_names.index(name)].tolist()
    return values


def run(module: Any, inputs: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:  # noqa: ANN401
    """Return the outputs of one item of the task module `module`, as kernel values; raise its error."""
    [result] = module.handle(module.load({}), [{"id": "a", "inputs": dict(inputs)}], dict(params))
    if "error" in result:
        raise result["error"]
    return {port: from_wire_form(value) for port, value in result["outputs"].items()}


def names(cases: Sequence[tuple[str, Any]], *prefixes: str) -> list[tuple[str, Any]]:
    """Return the contract `cases` whose id starts with one of `prefixes`."""
    return [(name, case) for name, case in cases if name.startswith(prefixes)]
