"""`Table.of`: what it reads, what it refuses, and that no message names a group or an item."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy
import pytest
from senselab.evaluation import Table

pytestmark = pytest.mark.logic

SECRET = "SECRET-ID"
"""A mark every group and item id carries, so a message that repeats one is seen."""
NAMES = {"item": "clip", "group": "person", "label": "truth"}


def _columns(**changed: object) -> dict[str, Any]:
    base = {
        "clip": [f"{SECRET}-c{i}" for i in range(6)],
        "person": [f"{SECRET}-p{i // 2}" for i in range(6)],
        "truth": ["a", "b", "a", "b", "a", "b"],
        "guess": ["a", "b", "b", "b", "a", None],
        "p_b": [0.1, 0.9, 0.6, 0.7, 0.2, float("nan")],
        "part": ["train", "train", "train", "train", "test", "test"],
        "k": [1, 1, 2, 2, 3, 3],
    }
    return base | changed


def _table(data: Any = None, **names: Any) -> Table:  # noqa: ANN401 - any supported container, any column name
    return Table.of(_columns() if data is None else data, **({**NAMES, "predicted": "guess"} | names))


def _frame(columns: Mapping[str, Any]) -> Any:  # noqa: ANN401 - a pandas data frame
    import pandas

    return pandas.DataFrame(dict(columns))


def _rows(columns: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [dict(zip(columns, row, strict=True)) for row in zip(*columns.values(), strict=True)]


@pytest.mark.parametrize("container", [_rows, _frame], ids=["rows", "frame"])
def test_every_container_reads_as_the_same_table(container: Callable[[Mapping[str, Any]], Any]) -> None:
    """Columns, rows and a data frame of the same values are one table, with one digest."""
    names = {"score": "p_b", "positive": "b", "split": "part"}
    assert _table(container(_columns()), **names).digest == _table(**names).digest


def test_the_digest_follows_the_values() -> None:
    """One changed label changes the digest; a renamed column does not."""
    changed = _columns(truth=["b", "b", "a", "b", "a", "b"])
    renamed = {("who" if name == "person" else name): values for name, values in _columns().items()}
    assert _table(changed).digest != _table().digest
    assert _table(renamed, group="who").digest == _table().digest


def test_equal_numbers_are_one_name() -> None:
    """A column a data frame turned to floats, because one value is missing, still matches whole-number labels."""
    table = _table(_columns(truth=[0, 1, 0, 1, 0, 1], guess=[0.0, 1.0, 1.0, 1.0, 0.0, float("nan")]))
    assert table.label == ("0", "1", "0", "1", "0", "1")
    assert table.predicted == ("0", "1", "1", "1", "0", None)


def test_two_spellings_of_one_id_are_one_group() -> None:
    """A composed and a decomposed accent, or a trailing space, do not make a second group that would hide a leak."""
    table = _table(_columns(person=["Jos\u00e9", "Jose\u0301", "x", "x ", "y", "y"]))
    assert len(set(table.group)) == 3


def test_a_table_is_read_only_and_its_repr_names_no_one() -> None:
    """Fields and scores cannot be changed, and `repr` gives counts."""
    table = _table(score="p_b", positive="b")
    assert table.score is not None
    with pytest.raises(AttributeError):
        table.label = ()  # type: ignore[misc]
    with pytest.raises(ValueError, match="read-only"):
        table.score[0, 0] = 1.0
    assert repr(table) == "Table(6 rows, 3 groups, 2 labels)"


def test_pandas_missing_values_are_missing() -> None:
    """`pandas.NA` and `NaT` are missing values, not the texts they print as."""
    import pandas

    assert _table(_columns(guess=["a", "b", "b", "b", pandas.NA, pandas.NaT])).predicted == ("a", "b", "b", "b") + (
        None,
        None,
    )


REFUSED: list[tuple[dict[str, Any], dict[str, Any], str]] = [
    ({}, {"group": "speaker"}, r"no column 'speaker' \(group=\)"),
    ({}, {"predicted": None}, "score= or predicted="),
    ({}, {"predicted": "truth"}, "label= and predicted= name the same column"),
    ({"person": [None, "", " ", float("nan"), "x", "y"]}, {}, "4 rows have no group"),
    ({"truth": ["a", None, "a", "b", "a", "b"]}, {}, "1 rows have no label"),
    ({"person": [["x"], b"y", "x", "x", "y", "y"]}, {}, "2 values of group= are neither text nor numbers"),
    ({"clip": [f"{SECRET}-c{i // 2}" for i in range(6)]}, {}, "3 rows repeat an item"),
    ({"truth": ["a", "b"]}, {}, "label= has 2 values for 6 rows"),
    (
        {"p_b": [0.1, "0.2", True, 0.4, 0.5, 0.6]},
        {"score": "p_b", "positive": "b"},
        "2 scores are not numbers; convert",
    ),
    ({"p_b": [0.1, float("inf"), 0.3, 0.4, 0.5, 0.6]}, {"score": "p_b", "positive": "b"}, "1 scores are infinite"),
    ({}, {"score": "p_b"}, "positive="),
    ({}, {"score": "p_b", "positive": "c"}, "no row has the positive label 'c'"),
    ({"truth": list("abcabc")}, {"score": "p_b", "positive": "b"}, "3 labels"),
    ({}, {"score": {"a": "p_a", "b": "p_b"}, "positive": "b"}, "positive="),
    ({}, {"score": {"b": "p_b"}}, "1 labels of the table have no score column"),
    ({}, {"score": {}}, "2 labels of the table have no score column"),
    ({}, {"score": {"": "p_x", "b": "p_b", "a": "p_a"}}, "1 keys of score= are missing values"),
    ({}, {"score": {None: "p_x", float("nan"): "p_y", "b": "p_b", "a": "p_a"}}, "2 keys of score= are missing values"),
    ({"truth": [0, 1] * 3}, {"score": {0: "p_a", 1: "p_b", "1": "p_x"}}, "1 keys of score= repeat a label"),
    ({}, {"score": {"a": "p_b", "b": "p_b"}}, "score= of 'a' and score= of 'b' name the same column"),
    ({"truth": [0, 1] * 3}, {"score": {1: "truth", 0: "p_b"}}, "label= and score= of '1' name the same column"),
    ({}, {"group": "truth"}, "group= and label= name the same column"),
    ({}, {"score": "clip", "positive": "b"}, "item= and score= of 'b' name the same column"),
    ({}, {"predicted": "k", "fold": "k"}, "fold= and predicted= name the same column"),
    ({"p_b": [0.1, 10**400, 0.3, 0.4, 0.5, 0.6]}, {"score": "p_b", "positive": "b"}, "1 scores are infinite"),
    ({"part": ["train", "dev", None, "test", "test", "test"]}, {"split": "part"}, "2 rows have a split other than"),
    ({"k": [1, 1, 2, 2, 3, None]}, {"fold": "k"}, "1 rows have no fold"),
]


@pytest.mark.parametrize(("changed", "names", "message"), REFUSED)
def test_a_bad_table_is_refused_in_counts(changed: dict[str, Any], names: dict[str, Any], message: str) -> None:
    """Each defect is refused with its count, and no message holds a group or item id."""
    with pytest.raises(ValueError, match=message) as caught:
        _table(_columns(**changed), **names)
    assert SECRET not in str(caught.value)


def test_a_column_may_say_how_rows_belong_together_twice() -> None:
    """One row per person, or one site per fold, is a table: only what is scored needs a column of its own."""
    assert len(_table(_columns(), group="clip")) == len(_table(_columns(), group="k", fold="k")) == 6


def test_an_empty_table_is_refused() -> None:
    """A table needs a row."""
    with pytest.raises(ValueError, match="no rows"):
        _table([])


def test_rows_without_a_key_are_counted() -> None:
    """A row that lacks a named key is refused rather than read as missing."""
    rows = _rows(_columns())
    del rows[2]["guess"]
    with pytest.raises(ValueError, match=r"1 of 6 rows have no column 'guess'"):
        _table(rows)


def test_an_item_may_repeat_across_folds_with_one_group_and_label() -> None:
    """With split= and fold= an item has a row per fold; its group and label must not change between them."""
    twice = {name: [*values, *values] for name, values in _columns().items()} | {"k": [1] * 6 + [2] * 6}
    assert len(_table(twice, split="part", fold="k").item) == 12
    twice["person"][0] = "another"
    with pytest.raises(ValueError, match="1 items change group or label between folds"):
        _table(twice, split="part", fold="k")


def test_scores_per_label_follow_their_names() -> None:
    """`score=` as a mapping gives one column per label, in the order of `score_labels`."""
    table = _table(_columns(p_a=[0.5] * 6), score={"b": "p_b", "a": "p_a"})
    assert table.score is not None
    assert table.score_labels == ("b", "a")
    assert table.score[:, 1].tolist() == [0.5] * 6
    assert numpy.isnan(table.score[5, 0])
