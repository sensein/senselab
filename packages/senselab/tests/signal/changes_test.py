"""`signal.changes`: rows where a value column of intervals differs from the row before."""

from typing import Any

import numpy
import pytest
from senselab.signal.tasks import changes as ch
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
NAN = float("nan")


def _measures(
    rows: list[list[float]] | None, names: tuple[str, ...] = ("a", "b"), units: tuple[str, ...] = ("1", "1")
) -> Intervals:  # noqa: ANN401
    count = 3 if rows is None else len(rows)
    start = numpy.arange(count, dtype=numpy.int64) * 10
    values = {} if rows is None else {"values": numpy.array(rows), "value_names": names, "value_units": units}
    return Intervals(
        start_ns=start,
        end_ns=start + 1,
        label=numpy.zeros(count, dtype=numpy.int64),
        clock_id="c",
        time_step_ns=1,
        **values,
    )


def _rows(found: Intervals) -> list[tuple[str, int, int, float, float]]:
    assert found.values is not None and found.value_names == ("before", "after")
    return [
        (label, s, e, *v)
        for label, s, e, v in zip(
            found.label.tolist(), found.start_ns.tolist(), found.end_ns.tolist(), found.values.tolist(), strict=True
        )
    ]


@pytest.mark.logic
def test_changes_are_in_time_then_column_order(run: Run) -> None:
    """A change runs from the last row with the old value to the first with the new one."""
    measures = _measures([[1, 0], [1, 0], [2, 1], [2, 0]])
    assert _rows(run(ch, {}, measures=measures)["changes"]) == [
        ("a", 10, 20, 1.0, 2.0),
        ("b", 10, 20, 0.0, 1.0),
        ("b", 20, 30, 1.0, 0.0),
    ]
    assert _rows(run(ch, {"columns": ["b", "a"]}, measures=measures)["changes"])[0][0] == "b"


@pytest.mark.logic
def test_a_missing_reading_is_no_value(run: Run) -> None:
    """The readings on either side of a missing one are compared; none is a change to or from it."""
    assert _rows(
        run(ch, {"columns": ["a"]}, measures=_measures([[1, 0], [NAN, 0], [1, 0], [NAN, 0], [3, 0]]))["changes"]
    ) == [("a", 20, 40, 1.0, 3.0)]


@pytest.mark.logic
def test_rows_that_start_together_are_not_compared(run: Run, refused: Refused) -> None:
    """Two tiles with 1 and 2 faces all the time are no change of the number; with equal numbers nothing is refused."""
    tiles = _measures([[1, 0], [2, 0], [1, 0], [2, 0]]).model_copy(update={"start_ns": numpy.array([0, 0, 10, 10])})
    error = refused(ch, {"columns": ["a"]}, measures=tiles)
    assert isinstance(error, ContentFault) and "start together" in str(error)
    assert _rows(run(ch, {"columns": ["b"]}, measures=tiles)["changes"]) == []


@pytest.mark.logic
def test_nothing_changing_is_an_empty_result(run: Run) -> None:
    """Constant columns give no row and keep the columns."""
    assert _rows(run(ch, {}, measures=_measures([[1, 0], [1, 0]]))["changes"]) == []


@pytest.mark.logic
def test_intervals_that_cannot_be_compared_are_refused(refused: Refused) -> None:
    """No value columns, an unknown column, and columns of two units are content faults."""
    for error in (
        refused(ch, {}, measures=_measures(None)),
        refused(ch, {"columns": ["c"]}, measures=_measures([[1, 0]])),
        refused(ch, {}, measures=_measures([[1, 0]], units=("1", "s"))),
    ):
        assert isinstance(error, ContentFault)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.changes::", "signal.changes/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
