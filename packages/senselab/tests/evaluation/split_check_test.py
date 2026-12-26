"""`Splits.from_table`: a table's own split column holds under `unseen_group`, or is refused in counts."""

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
