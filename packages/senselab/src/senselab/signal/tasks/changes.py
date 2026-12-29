"""`signal.changes`: where a value column of intervals differs from the row before.

The backend `numpy` and its worker (`load`, `handle`) are this module; `changes` is the operation.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from pydantic import Field, field_validator
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.changes"


class ChangesParams(TaskParams):
    """Params of `signal.changes`: the `columns` compared."""

    columns: tuple[str, ...] | None = Field(
        default=None,
        min_length=1,
        description="The value columns compared, each once; None: every column.",
        examples=[["state"]],
    )

    @field_validator("columns")
    @classmethod
    def _each_once(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError(f"columns are named once each: {list(value)}")
        return value


@task(name="signal.changes", version="2", kind="transform")
class Changes:
    """Find where a value column of intervals changes from one row to the next.

    `changes` has a row per change, from the start of the last row with the old value to the start of the first with
    the new one, labeled by the column, with the values `before` and `after`; rows are in time order, then in the
    order of the columns. Values are compared with exact `!=`, so any difference, floating-point jitter included, is a
    change. A missing reading (NaN) is no value: the reading before it is compared with the one after.
    The rows of `measures` must be in order of their starts. Rows that start together and have different values, such as
    those of several faces, or of the tiles of a video call, are refused: `signal.select_rows` keeps those of one.
    """

    inputs = {"measures": Intervals}
    outputs = {"changes": Intervals}
    Params = ChangesParams


@series.host_backend("signal.changes", WORKER_MODULE, version="2", requirements=("numpy",))
class Numpy:
    """The comparison in numpy."""


def changes(measures: Intervals, columns: Sequence[str] | None = None) -> Intervals:
    """Return the changes of `columns` of `measures`, every column when None.

    Raises:
        ContentFault: if the intervals have no value columns, lack one of `columns`, are not in order, start together
            with different values, or the columns are in different units.
    """
    if measures.values is None:
        raise ContentFault("the intervals have no value columns to compare")
    names = list(measures.value_names)
    wanted = names if columns is None else list(columns)
    unknown = sorted(set(wanted) - set(names))
    if unknown:
        raise ContentFault(f"the intervals have no columns {unknown}; theirs are {names}")
    if (numpy.diff(measures.start_ns) < 0).any():
        raise ContentFault("the intervals are not in order of their starts")
    units = sorted({measures.value_units[names.index(name)] for name in wanted})
    if len(units) != 1:
        raise ContentFault(f"the columns are in the units {units}; compare columns of one unit")
    found: list[tuple[int, int, int, float, float]] = []
    for order, name in enumerate(wanted):
        values = measures.values[:, names.index(name)]
        [at] = numpy.nonzero(~numpy.isnan(values))
        kept, starts = values[at], measures.start_ns[at]
        if ((numpy.diff(starts) == 0) & (numpy.diff(kept) != 0)).any():
            raise ContentFault(
                f"rows that start together have different values of {name!r}, so none is before the other: keep the "
                "rows of one tile, face, or speaker with signal.select_rows"
            )
        for i in (numpy.flatnonzero(kept[1:] != kept[:-1]) + 1).tolist():
            found.append((int(starts[i]), order, int(starts[i - 1]), float(kept[i - 1]), float(kept[i])))
    found.sort()
    return Intervals(
        start_ns=numpy.array([row[2] for row in found], dtype=numpy.int64),
        end_ns=numpy.array([row[0] for row in found], dtype=numpy.int64),
        label=numpy.array([wanted[row[1]] for row in found], dtype=str),
        clock_id=measures.clock_id,
        time_step_ns=measures.time_step_ns,
        value_names=("before", "after"),
        value_units=(units[0], units[0]),
        values=numpy.array([row[3:] for row in found], dtype=numpy.float64).reshape(len(found), 2),
    )


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: ChangesParams) -> dict[str, Any]:
    return {"changes": changes(series.series_of(inputs["measures"]), params.columns)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"changes": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, ChangesParams, _work)
