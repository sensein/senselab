"""`Splits.from_table`: a table's own split column holds under `unseen_group`, or is refused in counts."""

import ast
import itertools
import re
import textwrap
from collections.abc import Sequence
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab.evaluation import Splits, SplitViolation, Table

pytestmark = pytest.mark.logic

SECRET = "SECRET-ID"
ROLES = ("train", "val", "test")


def _table(
    groups: Sequence[object],
    labels: Sequence[str],
    split: Sequence[str] | None = None,
    fold: Sequence[object] | None = None,
) -> Table:
    data: dict[str, Sequence[object]] = {
        "item": [f"{SECRET}-{i}" for i in range(len(groups))],
        "group": [f"{SECRET}-{g}" for g in groups],
        "label": labels,
        "guess": labels,
        "split": split or [],
        "fold": fold or [],
    }
    return Table.of(
        data,
        item="item",
        group="group",
        label="label",
        predicted="guess",
        split="split" if split else None,
        fold="fold" if fold else None,
    )


def test_a_clean_split_gives_its_rows() -> None:
    """Each role's rows come back, with the digest of the table they were read from."""
    table = _table("ppqqrs", "ababab", ["train", "train", "val", "val", "test", "test"])
    splits = Splits.from_table(table, "unseen_group")
    assert (splits.protocol, splits.folds, splits.table) == ("unseen_group", (), table.digest)
    assert {role: splits.rows(role).tolist() for role in ROLES} == {"train": [0, 1], "val": [2, 3], "test": [4, 5]}


def test_folds_without_roles_are_tested_in_turn() -> None:
    """With fold= alone, a row is tested in its own fold and trained on in the others."""
    splits = Splits.from_table(_table("ppqqrr", "ababab", fold=[1, 1, 2, 2, 10, 10]), "unseen_group")
    assert splits.folds == ("1", "2", "10")
    assert splits.rows("test", fold=2).tolist() == [2, 3]
    assert splits.rows("train", fold=2).tolist() == [0, 1, 4, 5]
    assert splits.rows("test").tolist() == [0, 1, 2, 3, 4, 5]


REFUSED = [
    (("ppqqps", "ababab", ["train"] * 4 + ["test"] * 2, None), "1 groups are on more than one side"),
    (("ppqqqs", "ababab", ["train"] * 2 + ["val"] * 2 + ["test"] * 2, None), "1 groups are on more than one side"),
    (("ppqqpp", "ababab", None, [1, 1, 2, 2, 3, 3]), "1 groups are on more than one side"),
    (("ppqq", "abab", ["test"] * 4, None), "no train rows"),
    (("ppqq", "abab", ["train", "train", "val", "val"], None), "no test rows"),
    (("ppqq", "aaab", ["train", "train", "test", "test"], None), "1 labels are missing from training"),
    (("ppqqrr", "ababac", None, [1, 1, 2, 2, 3, 3]), "1 labels are missing from training"),
    (("ppqq", "abab", None, [1, 1, 1, 1]), "one fold"),
    (("ppqq", "abab", None, None), "no split= or fold="),
]


@pytest.mark.parametrize(("columns", "message"), REFUSED)
def test_a_split_that_does_not_hold_is_refused_in_counts(columns: tuple, message: str) -> None:  # type: ignore[type-arg]
    """A leak, an empty side and a class training never saw are refused, naming no group."""
    with pytest.raises(SplitViolation, match=message) as caught:
        Splits.from_table(_table(*columns), "unseen_group")
    assert SECRET not in str(caught.value)


def test_one_leaking_fold_of_several_is_refused() -> None:
    """With split= and fold=, each fold is checked by itself: a group may change role between folds, not within one."""
    data: dict[str, list[Any]] = {
        "item": [0, 1, 2, 3] * 2,
        "group": ["p", "p", "q", "q"] * 2,
        "label": ["a", "b"] * 4,
        "split": ["train", "train", "test", "test", "test", "test", "train", "train"],
        "fold": [1] * 4 + [2] * 4,
        "guess": ["a", "b"] * 4,
    }
    names = {name: name for name in ("item", "group", "label", "split", "fold")} | {"predicted": "guess"}
    assert Splits.from_table(Table.of(data, **names), "unseen_group").rows("test", fold=2).tolist() == [4, 5]
    data["split"][5] = "train"
    with pytest.raises(SplitViolation, match="1 groups are on more than one side"):
        Splits.from_table(Table.of(data, **names), "unseen_group")


SPELLINGS = [
    ("S1", "s1"),
    ("07", 7),
    ("7.0", 7),
    ("007.00", 7),
    ("1" * 30, "0" + "1" * 30),
    ("s 1", "s  1"),
    ("S 1", "S1"),
    ("s 1", "s\u00a01"),
    ("s1", "s1\u200b"),
    ("\ufeffs1", "S1"),
]
APART = [
    ("s1", "s2"),
    ("s01", "s1"),
    ("N-1", "N_1"),
    ("1_0", 10),
    ("1.5", 1),
    ("1.1", "1.10"),
    ("1e3", 1000),
    ("0", "00.5"),
    ("1" * 30 + "1", "1" * 30 + "2"),
]


def _plain(first: object, second: object, **sides: list[object]) -> Table:
    """A table whose groups are not marked: `first` and `second` are its two groups, two rows each."""
    data = {"item": range(4), "group": [first, first, second, second], "label": list("abab"), "guess": list("abab")}
    names = {"item": "item", "group": "group", "label": "label", "predicted": "guess"}
    return Table.of(data | sides, **names, **{name: name for name in sides})


@pytest.mark.parametrize(
    "sides", [{"split": ["train"] * 2 + ["test"] * 2}, {"fold": [1, 1, 2, 2]}], ids=["split", "fold"]
)
@pytest.mark.parametrize(("first", "second"), SPELLINGS)
def test_ids_that_are_almost_the_same_on_two_sides_are_refused(
    first: object, second: object, sides: dict[str, list[object]]
) -> None:
    """Two ids that differ in case, spacing or number format may be one person: the message has a count and the fix."""
    with pytest.raises(SplitViolation, match="^1 groups are spelled in several ways on different sides") as caught:
        Splits.from_table(_plain(first, second, **sides), "unseen_group")
    assert "if they are one person" in str(caught.value) and "if they are two" in str(caught.value)
    assert not any(repr(name) in str(caught.value) for name in (first, second))


@pytest.mark.parametrize(("first", "second"), APART)
def test_ids_that_are_clearly_different_are_two_groups(first: object, second: object) -> None:
    """Only whole numbers are compared as numbers, and exactly: 1.1 and 1.10 can be two people of one site."""
    table = _plain(first, second, split=["train", "train", "test", "test"])
    assert Splits.from_table(table, "unseen_group").rows("test").tolist() == [2, 3]


@pytest.mark.parametrize(("first", "second"), SPELLINGS)
def test_the_documented_recipe_finds_the_pair(
    first: object, second: object, capsys: pytest.CaptureFixture[str]
) -> None:
    """The lines in the docstring of `from_table` print the ids the message only counts."""
    recipe = (Splits.from_table.__doc__ or "").split("```")[1].removeprefix("python")
    exec(textwrap.dedent(recipe), {"re": re, "itertools": itertools, "data": {"speaker": [first, first, second, "q"]}})
    found = ast.literal_eval(capsys.readouterr().out)
    assert [set(ids) for ids in found] == [{str(first), str(second)}]


def test_a_label_a_fold_does_not_hold_is_no_fault() -> None:
    """A label is asked of training only in the folds that validate or test on it."""
    data: dict[str, list[Any]] = {
        "item": [0, 1, 2, 3, 4, 5, 6],
        "group": list("pqrstuv"),
        "label": list("aaabcbc"),
        "split": ["train", "test", "train", "train", "train", "test", "test"],
        "fold": [1, 1, 2, 2, 2, 2, 2],
        "guess": list("aaabcbc"),
    }
    names = {name: name for name in ("item", "group", "label", "split", "fold")} | {"predicted": "guess"}
    assert Splits.from_table(Table.of(data, **names), "unseen_group").rows("test").tolist() == [1, 5, 6]


def test_a_fold_without_training_is_counted_among_the_folds() -> None:
    """One empty side in one of two folds is told from a table that has none anywhere."""
    table = _table("pqrs", "abab", ["train", "test", "test", "test"], fold=[1, 1, 2, 2])
    with pytest.raises(SplitViolation, match="no train rows in 1 of 2 folds"):
        Splits.from_table(table, "unseen_group")


def test_two_spellings_on_one_side_are_no_leak() -> None:
    """Only a pair of ids on different sides is refused."""
    labels = ["train"] * 4 + ["test"] * 2
    data = {"i": range(6), "g": ["S1", "S1", "s1", "s1", "q", "q"], "y": list("ababab"), "p": list("ababab")}
    fine = Table.of(data | {"split": labels}, item="i", group="g", label="y", predicted="p", split="split")
    assert Splits.from_table(fine, "unseen_group").rows("test").tolist() == [4, 5]


def test_a_defect_in_several_folds_is_counted_once() -> None:
    """A group or label that breaks the split in two folds is one group or label, not two."""
    fold = [1, 1, 1, 1, 2, 2, 2, 2]
    data: dict[str, list[Any]] = {
        "item": [0, 1, 2, 3] * 2,
        "group": ["p", "p", "q", "r"] * 2,
        "label": ["a", "b", "a", "b"] * 2,
        "guess": ["a", "b", "a", "b"] * 2,
        "split": ["train", "test", "train", "test"] * 2,
        "fold": fold,
    }
    names = {name: name for name in ("item", "group", "label", "split", "fold")} | {"predicted": "guess"}
    with pytest.raises(SplitViolation, match="^1 groups are on more than one side"):
        Splits.from_table(Table.of(data, **names), "unseen_group")
    data["group"] = ["p", "q", "r", "s"] * 2
    with pytest.raises(SplitViolation, match="^1 labels are missing from training"):
        Splits.from_table(Table.of(data, **names), "unseen_group")


def test_a_label_only_validated_and_tested_on_is_refused() -> None:
    """Rows of a label in val and test do not make up for none in train."""
    table = _table("pqrs", "aabb", ["train", "test", "val", "test"])
    with pytest.raises(SplitViolation, match="^1 labels are missing from training"):
        Splits.from_table(table, "unseen_group")


def test_rows_without_a_fold_are_those_of_every_fold() -> None:
    """Every row is trained on in some fold; a missing value is not a way to ask for every fold."""
    splits = Splits.from_table(_table("ppqq", "abab", fold=[1, 1, 2, 2]), "unseen_group")
    assert splits.rows("train").tolist() == splits.rows("test").tolist() == [0, 1, 2, 3]
    for missing in (float("nan"), "", " "):
        with pytest.raises(ValueError, match="fold= is a missing value"):
            splits.rows("test", fold=missing)


def test_other_protocols_and_folds_are_refused() -> None:
    """The protocol has no silent substitute, and a fold is one the table has."""
    table = _table("ppqq", "abab", fold=[1, 1, 2, 2])
    with pytest.raises(ValueError, match="'unseen_group'"):
        Splits.from_table(table, "seen_group")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no fold '3'"):
        Splits.from_table(table, "unseen_group").rows("test", fold=3)


@settings(max_examples=150, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 5), st.sampled_from(ROLES)), min_size=2, max_size=30))
def test_a_group_is_refused_exactly_when_it_has_two_roles(rows: list[tuple[int, str]]) -> None:
    """Over any assignment of rows, the count of leaking groups is the one a direct count gives."""
    groups, roles = [g for g, _ in rows], [r for _, r in rows]
    leaking = sum(len({r for h, r in rows if h == g}) > 1 for g in set(groups))
    table = _table(groups, ["a"] * len(rows), roles)
    if not {"train", "test"} <= set(roles):
        message = "no (train|test) rows"
    elif leaking:
        message = f"^{leaking} groups are"
    else:
        splits = Splits.from_table(table, "unseen_group")
        assert numpy.concatenate([splits.rows(role) for role in ROLES]).size == len(rows)
        return
    with pytest.raises(SplitViolation, match=message):
        Splits.from_table(table, "unseen_group")
