"""The `intervals@3.0` wire form of measured rows, built by a worker; imports numpy and the interval wire form."""

from collections.abc import Sequence
from typing import Any

import numpy

from senselab.signal.tasks.windowing import intervals_wire


def rows_wire(  # noqa: PLR0913 - the intervals' fields, then the columns and their values
    starts_ns: Sequence[int],
    ends_ns: Sequence[int],
    labels: Sequence[Any] | numpy.ndarray,
    clock_id: str,
    step_ns: int,
    columns: Sequence[tuple[str, str]],
    rows: Sequence[Sequence[float]] | numpy.ndarray,
) -> dict[str, Any]:
    """Return the wire form of `intervals_wire` with value `columns`, each a name and a unit, and one row a span."""
    return intervals_wire(starts_ns, ends_ns, labels, clock_id, step_ns) | {
        "value_names": [name for name, _ in columns],
        "value_units": [unit for _, unit in columns],
        "values": numpy.asarray(rows, dtype=numpy.float64).reshape(len(starts_ns), len(columns)),
    }
