"""`signal.select_rows` and `signal.select_embeddings`: rows by label or by the value of a column."""

import math
from typing import Any

import numpy
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab._api.describe import describe
from senselab.signal.tasks import select_rows, summarize
from senselab.signal.tasks.columns import COMPARISONS
from senselab.signal.tasks.floor import FLOOR_DBFS
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import EmbeddingRows, Intervals
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
NS = 1_000_000_000
NAN = math.nan


def _rows(values: list[float], unit: str = "1", labels: list[Any] | None = None, name: str = "track") -> Intervals:
    """Return a row of 1 s for each of `values`, in a column `name`, beside a column with the row's number."""
    count = len(values)
    return Intervals(
        start_ns=numpy.arange(count, dtype=numpy.int64) * NS,
        end_ns=numpy.arange(1, count + 1, dtype=numpy.int64) * NS,
        label=numpy.array(labels if labels is not None else ["T0"] * count, dtype=None if count else "<U2"),
        clock_id="clock:a",
        time_step_ns=NS // 10,
        value_names=(name, "at"),
        value_units=(unit, "1"),
        values=numpy.array([values, range(count)], dtype=numpy.float64).T.reshape(count, 2),
    )


def _embeddings(count: int, missing: int | None = None) -> EmbeddingRows:
    """Return `count` embeddings, each filled with its row's number plus 1, and none in the row `missing`."""
    vectors = numpy.repeat(numpy.arange(1, count + 1, dtype=numpy.float32)[:, None], 3, axis=1)
    if missing is not None:
        vectors[missing] = numpy.nan
    causes = tuple("too-short" if i == missing else None for i in range(count))
    return EmbeddingRows(vectors=vectors, missing=causes, space="faces@1")


def _at(run: Run, rows: Intervals, **params: Any) -> list[int]:  # noqa: ANN401 - params of the task
    """Return the numbers of the rows of `rows` that are selected."""
    found = run(select_rows, params, rows=rows)["rows"]
    assert isinstance(found, Intervals) and found.values is not None
    assert (found.clock_id, found.time_step_ns, found.value_units) == ("clock:a", NS // 10, rows.value_units)
    at = found.values[:, 1].astype(int).tolist()
    assert found.start_ns.tolist() == [i * NS for i in at] and found.label.tolist() == rows.label[at].tolist()
    return list(at)


@pytest.mark.logic
@pytest.mark.parametrize(("op", "kept"), [(">", [2]), (">=", [1, 2]), ("<", [0, 4]), ("<=", [0, 1, 4]), ("==", [1])])
def test_rows_are_selected_by_the_value_of_a_column(run: Run, op: str, kept: list[int]) -> None:
    """The rows whose value fulfills the comparison, whole and in order; one without a value is not kept."""
    rows = _rows([1.0, 2.0, 3.0, NAN, -5.0])
    assert _at(run, rows, column="track", op=op, value=2.0, unit="1") == kept


@pytest.mark.logic
@given(values=st.lists(st.one_of(st.just(NAN), st.integers(-3, 3).map(float)), max_size=8), value=st.integers(-3, 3))
def test_the_operators_are_those_of_check_rules(values: list[float], value: int) -> None:
    """For every operator, a row is kept when `labels.check_rules` would say yes to its value."""
    for op, holds in COMPARISONS.items():
        rule = select_rows.SelectRowsParams(column="track", op=op, value=value, unit="1")
        kept = select_rows.selected(_rows(values), rule).tolist()
        assert kept == [not math.isnan(v) and bool(holds(v, value)) for v in values]


@pytest.mark.logic
def test_a_missing_value_is_kept_when_asked(run: Run) -> None:
    """A NaN, and in a `dB` column the lowest level, is no value: `if_missing` alone says what happens to its row."""
    rule = {"column": "track", "op": "<", "value": -10.0, "unit": "dB"}
    levels = _rows([-20.0, NAN, FLOOR_DBFS, 0.0], unit="dB")
    assert _at(run, levels, **rule) == [0]
    assert _at(run, levels, **rule, if_missing=True) == [0, 1, 2]


@pytest.mark.logic
def test_rows_are_selected_by_label(run: Run) -> None:
    """Any of the labels given; a label that is a number is given as its digits; a label no row has selects none."""
    assert _at(run, _rows([0.0] * 4, labels=["P0", "P1", "P0", "P2"]), labels=["P0", "P2"]) == [0, 2, 3]
    assert _at(run, _rows([0.0] * 3, labels=[0, 1, 10]), labels=["1"]) == [1]
    assert _at(run, _rows([0.0] * 2), labels=["P9"]) == []


@pytest.mark.logic
def test_no_row_left_is_a_result(run: Run) -> None:
    """No rows with the columns and units they had, and the same from no rows."""
    rule = {"column": "track", "op": ">", "value": 9.0, "unit": "1"}
    assert _at(run, _rows([1.0]), **rule) == [] and _at(run, _rows([]), **rule) == []


@pytest.mark.logic
def test_embeddings_stay_with_their_rows(run: Run) -> None:
    """Both outputs hold the same rows in the same order, with the cause of a missing embedding."""
    given = {"rows": _rows([1.0, 2.0, 1.0, 1.0]), "embeddings": _embeddings(4, missing=2)}
    out = run(select_rows, {"column": "track", "op": "==", "value": 1.0, "unit": "1"}, **given)
    assert out["rows"].values[:, 1].tolist() == [0.0, 2.0, 3.0]
    assert out["embeddings"].vectors[:, 0].tolist() == pytest.approx([1.0, NAN, 4.0], nan_ok=True)
    assert out["embeddings"].missing == (None, "too-short", None) and out["embeddings"].space == "faces@1"


@pytest.mark.logic
def test_what_the_rule_cannot_read_is_refused(refused: Refused) -> None:
    """A column that is not there, another unit than the column's, and embeddings of another number of rows."""
    rule = {"column": "track", "op": ">", "value": 0.0, "unit": "1"}
    for changed, said in (({"column": "person"}, "track"), ({"unit": "s"}, "'s'")):
        error = refused(select_rows, {**rule, **changed}, rows=_rows([1.0]))
        assert isinstance(error, ContentFault) and said in str(error)
    error = refused(select_rows, rule, rows=_rows([1.0]), embeddings=_embeddings(2))
    assert isinstance(error, ContentFault) and "2 embeddings" in str(error)


@pytest.mark.logic
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"labels": []},
        {"labels": ["a"], "column": "track", "op": ">", "value": 0.0, "unit": "1"},
        {"column": "track", "op": ">", "value": 0.0},
        {"column": "track", "op": ">", "value": NAN, "unit": "1"},
        {"column": "track", "op": "!=", "value": 0.0, "unit": "1"},
        {"labels": ["a"], "if_missing": True},
    ],
)
def test_a_rule_that_is_not_whole_is_refused(params: dict[str, Any]) -> None:
    """Either labels, or a column with its operator, value, and unit."""
    with pytest.raises(ValidationError):
        select_rows.SelectRowsParams(**params)


@pytest.mark.logic
def test_describe_says_that_a_rule_is_needed() -> None:
    """No param is required alone, so the two ways to give a rule are named, and the example call has one."""
    document = describe("signal.select_rows")
    assert "['labels'] or ['column', 'op', 'value', 'unit'] must be given" in document["call"]["keys"]["params"]
    assert document["call"]["example"]["params"] == {"labels": ["P0"]}


@pytest.mark.logic
def test_one_persons_rows_are_summarized(run: Run) -> None:
    """The rows of one track, then their mean."""
    mine = run(select_rows, {"column": "track", "op": "==", "value": 1.0, "unit": "1"}, rows=_rows([1.0, 2.0, 1.0]))
    summary = run(summarize, {"stats": ["mean"]}, measures=mine["rows"])["summary"]
    assert summary.values is not None and summary.values.tolist() == [[1.0, 1.0]]


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.select_rows", "signal.select_embeddings"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The tasks and backends satisfy the generated contract."""
    case()
