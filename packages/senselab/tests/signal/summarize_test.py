"""`signal.summarize`: statistics of the value columns of intervals, over all rows or per label."""

from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.signal.tasks import summarize
from senselab.signal.tasks.floor import FLOOR_DBFS
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
NS = 1_000_000_000
SLOW = settings(max_examples=40)


def _valued(  # noqa: PLR0913 - one argument per column of the intervals
    starts: list[int],
    ends: list[int],
    labels: list[int],
    values: numpy.ndarray | list[list[float]],
    names: tuple[str, ...],
    units: tuple[str, ...],
) -> Intervals:
    return Intervals(
        start_ns=numpy.array(starts, dtype=numpy.int64) * NS,
        end_ns=numpy.array(ends, dtype=numpy.int64) * NS,
        label=numpy.array(labels, dtype=numpy.int64),
        clock_id="clock:a",
        time_step_ns=NS // 10,
        value_names=names,
        value_units=units,
        values=numpy.asarray(values, dtype=numpy.float64),
    )


def _windows() -> Intervals:
    """Five windows, three labelled 1 and two labelled 0 and given out of label order, two value columns."""
    values = [[1.0, 10.0], [2.0, 20.0], [9.0, 5.0], [4.0, 40.0], [3.0, 60.0]]
    return _valued([0, 1, 2, 3, 4], [1, 2, 3, 4, 5], [1, 1, 0, 1, 0], values, ("a", "b"), ("dB", "Hz"))


def _columns(out: Intervals) -> dict[str, list[float]]:
    assert out.values is not None
    return {n: out.values[:, i].tolist() for i, n in enumerate(out.value_names)}


@pytest.mark.logic
def test_summarize_per_group(run: Run) -> None:
    """Over `label`, each label has one row: its first start and last end, and each statistic of each column.

    Label 0 holds rows 2 and 4: a = 9, 3 and b = 5, 60. Label 1 holds rows 0, 1 and 3: a = 1, 2, 4 and b = 10, 20, 40.
    """
    out = run(summarize, {"stats": ["mean", "count", "iqr"], "over": "label"}, measures=_windows())["summary"]
    assert out.label.tolist() == [0, 1]
    assert out.start_ns.tolist() == [2 * NS, 0] and out.end_ns.tolist() == [5 * NS, 4 * NS]
    assert out.value_names == ("a.mean", "a.count", "a.iqr", "b.mean", "b.count", "b.iqr")
    assert out.value_units == ("dB", "1", "dB", "Hz", "1", "Hz")
    got = _columns(out)
    assert got["a.mean"] == [6.0, pytest.approx(7 / 3)] and got["a.count"] == [2.0, 3.0]
    assert got["a.iqr"] == [3.0, 1.5] and got["b.mean"] == [32.5, pytest.approx(70 / 3)]
    assert out.clock_id == "clock:a" and out.time_step_ns == NS // 10


@pytest.mark.logic
def test_without_a_key_all_rows_are_one_group_spanning_them(run: Run) -> None:
    """With no `over` the statistics are over every row, in one interval from the first start to the last end."""
    out = run(summarize, {"stats": ["mean", "median", "std", "iqr", "count"]}, measures=_windows())["summary"]
    assert out.start_ns.tolist() == [0] and out.end_ns.tolist() == [5 * NS] and out.label.tolist() == [0]
    got = _columns(out)
    assert got["a.mean"] == [3.8] and got["a.median"] == [3.0] and got["a.count"] == [5.0]
    assert got["a.std"] == [pytest.approx(numpy.std([1, 2, 9, 4, 3]))] and got["a.iqr"] == [2.0]
    assert got["b.median"] == [20.0] and got["b.iqr"] == [30.0]


@pytest.mark.logic
def test_each_column_keeps_its_own_statistics_whatever_the_order_of_stats_and_rows(run: Run) -> None:
    """Columns differ, so a statistic under another column's name or another group's row shows."""
    out = run(summarize, {"stats": ["median", "mean"], "over": "label"}, measures=_windows())["summary"]
    got = _columns(out)
    assert out.value_names == ("a.median", "a.mean", "a.count", "b.median", "b.mean", "b.count")
    assert got["a.median"] == [6.0, 2.0] and got["b.median"] == [32.5, 20.0]
    assert got["a.mean"][1] == pytest.approx(7 / 3) and got["b.mean"][0] == 32.5


@pytest.mark.logic
def test_floor_valued_decibel_readings_are_unmeasured_and_leave_the_statistics_and_the_count(run: Run) -> None:
    """A `dB` reading at `FLOOR_DBFS` is a band with no power: in no statistic, not counted; `Hz` is not masked."""
    values = [[FLOOR_DBFS, FLOOR_DBFS], [-20.0, 0.0], [-10.0, FLOOR_DBFS], [FLOOR_DBFS, 3.0]]
    source = _valued([0, 1, 2, 3], [1, 2, 3, 4], [0, 0, 1, 1], values, ("level", "freq"), ("dB", "Hz"))
    out = run(summarize, {"stats": ["mean", "count", "std"], "over": "label"}, measures=source)["summary"]
    got = _columns(out)
    assert got["level.mean"] == [-20.0, -10.0] and got["level.count"] == [1.0, 1.0] and got["level.std"] == [0.0, 0.0]
    assert got["freq.count"] == [2.0, 2.0] and got["freq.mean"] == [
        pytest.approx(FLOOR_DBFS / 2),
        pytest.approx((FLOOR_DBFS + 3) / 2),
    ]


@pytest.mark.logic
def test_missing_values_are_in_no_statistic_and_a_column_with_none_measured_is_missing(run: Run) -> None:
    """A NaN is not counted and not averaged; a group whose readings are all missing reads NaN, and count 0."""
    nan = numpy.nan
    source = _valued(
        [0, 1, 2, 3],
        [1, 2, 3, 4],
        [0, 0, 1, 1],
        [[1.0, nan], [3.0, nan], [nan, 5.0], [nan, 7.0]],
        ("a", "b"),
        ("Hz", "s"),
    )
    out = run(summarize, {"stats": ["mean", "median", "count"], "over": "label"}, measures=source)["summary"]
    got = _columns(out)
    assert got["a.mean"][0] == 2.0 and got["a.median"][0] == 2.0 and got["a.count"] == [2.0, 0.0]
    assert numpy.isnan(got["a.mean"][1]) and numpy.isnan(got["a.median"][1])
    assert got["b.count"] == [0.0, 2.0] and got["b.mean"][1] == 6.0 and numpy.isnan(got["b.mean"][0])


@pytest.mark.logic
@pytest.mark.parametrize("unit", ["dB", "dBFS", "Hz"])
@pytest.mark.parametrize("stat", [s for s in summarize.Stat if s is not summarize.Stat.COUNT])
def test_a_statistic_of_nothing_measured_is_missing_with_a_count_of_zero(run: Run, stat: str, unit: str) -> None:
    """In a column of any unit, a missing reading and one of a level column at the floor measure nothing."""
    unmeasured = numpy.nan if unit == "Hz" else FLOOR_DBFS
    source = _valued([0, 1, 2], [1, 2, 3], [0, 0, 1], [[unmeasured], [numpy.nan], [5.0]], ("x",), (unit,))
    out = run(summarize, {"stats": [stat], "over": "label"}, measures=source)["summary"]
    assert out.value_names == (f"x.{stat}", "x.count") and out.value_units == (unit, "1")
    got = _columns(out)
    assert numpy.isnan(got[f"x.{stat}"][0]) and got[f"x.{stat}"][1] == (0.0 if stat in ("std", "iqr") else 5.0)
    assert got["x.count"] == [0.0, 1.0]


@pytest.mark.logic
@SLOW
@given(
    rows=st.lists(
        st.tuples(st.integers(0, 3), st.floats(-50, 50, allow_nan=False), st.floats(-50, 50, allow_nan=False)),
        min_size=1,
        max_size=30,
    )
)
def test_groups_are_the_labels_in_order_and_each_statistic_is_numpys_over_the_group(
    rows: list[tuple[int, float, float]],
) -> None:
    """Over any rows the output has one row per distinct label, ascending, with numpy's statistics of its rows."""
    n = len(rows)
    source = _valued(
        list(range(n)),
        [i + 1 for i in range(n)],
        [r[0] for r in rows],
        [[r[1], r[2]] for r in rows],
        ("x", "y"),
        ("g", "g"),
    )
    from senselab_core.kernel.wire import from_wire_form, wire_form
    from senselab_core.runtime.audio_io import READER

    [result] = summarize.handle(
        None,
        [{"id": "a", "inputs": {"measures": wire_form(source, READER)}}],
        {"stats": ["mean", "median", "std", "iqr", "count"], "over": "label", "backend_params": {}},
    )
    out = from_wire_form(result["outputs"]["summary"])
    assert isinstance(out, Intervals)
    labels = sorted({r[0] for r in rows})
    assert out.label.tolist() == labels
    got = _columns(out)
    for k, label in enumerate(labels):
        x = numpy.array([r[1] for r in rows if r[0] == label])
        assert got["x.mean"][k] == pytest.approx(x.mean()) and got["x.median"][k] == pytest.approx(numpy.median(x))
        assert got["x.std"][k] == pytest.approx(x.std()) and got["x.count"][k] == x.size
        assert got["x.iqr"][k] == pytest.approx(numpy.percentile(x, 75) - numpy.percentile(x, 25))


@pytest.mark.logic
def test_text_labels_are_the_groups_and_intervals_without_rows_are_refused(run: Run, refused: Refused) -> None:
    """Speaker names group their rows and label the result; no rows is an error, not an empty summary."""
    named = _windows().model_copy(update={"label": numpy.array(["bo", "bo", "ada", "bo", "ada"])})
    out = run(summarize, {"stats": ["count"], "over": "label"}, measures=named)["summary"]
    assert out.label.tolist() == ["ada", "bo"] and _columns(out) == {"a.count": [2.0, 3.0], "b.count": [2.0, 3.0]}
    empty = _valued([], [], [], numpy.empty((0, 1)), ("a",), ("dB",))
    error = refused(summarize, {"stats": ["count"]}, measures=empty)
    assert isinstance(error, ContentFault) and "no rows" in str(error)


@pytest.mark.logic
def test_intervals_without_value_columns_are_refused_with_the_task_that_gives_them(refused: Refused) -> None:
    """A row count is `count` of nothing: intervals with no values have nothing to summarise."""
    bare = Intervals(
        start_ns=numpy.array([0]), end_ns=numpy.array([NS]), label=numpy.array([0]), clock_id="c", time_step_ns=1
    )
    error = refused(summarize, {"stats": ["mean"]}, measures=bare)
    assert isinstance(error, ContentFault) and "signal.spectrum" in str(error)


@pytest.mark.logic
def test_params_refuse_no_statistics_repeated_ones_and_other_keys() -> None:
    """At least one statistic, each once, and a key the intervals have."""
    bad: dict[str, Any]
    for bad in (
        {"stats": []},
        {"stats": ["mean", "mean"]},
        {"stats": ["mode"]},
        {"stats": ["mean"], "over": "speaker"},
    ):
        with pytest.raises(ValidationError):
            summarize.SummarizeParams.model_validate(bad)


@pytest.mark.logic
def test_min_and_max_leave_out_missing_readings_and_the_floor(run: Run) -> None:
    """The smallest and largest measured readings; with none, missing in a column of any unit."""
    rows = [[3.0, FLOOR_DBFS], [numpy.nan, -20.0], [1.0, -30.0]]
    out = [_extremes(run, numpy.array(part)) for part in (rows, [[numpy.nan, FLOOR_DBFS]])]
    assert out[0] == [1.0, 3.0, -30.0, -20.0]
    assert numpy.isnan(out[1]).all()


def _extremes(run: Run, values: numpy.ndarray) -> list[float]:
    start = numpy.arange(len(values), dtype=numpy.int64)
    measures = Intervals(
        start_ns=start,
        end_ns=start + 1,
        label=numpy.zeros(len(values), dtype=numpy.int64),
        clock_id="c",
        time_step_ns=1,
        value_names=("count", "level"),
        value_units=("1", "dBFS"),
        values=values,
    )
    summary = run(summarize, {"stats": ["min", "max"]}, measures=measures)["summary"]
    assert isinstance(summary, Intervals) and summary.values is not None
    columns = _columns(summary)
    return [columns[name][0] for name in ("count.min", "count.max", "level.min", "level.max")]


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.summarize::", "signal.summarize/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
