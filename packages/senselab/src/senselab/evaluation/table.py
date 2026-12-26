"""The table an evaluation reads: one row per item, with its group, its label, and what a model said of it."""

import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from functools import cached_property
from typing import Any

import numpy
from senselab_core.kernel._base import frozen_array, value_digest
from senselab_worker.canonical import canonical_scalar, canonical_text

ROLES = ("train", "val", "test")
"""The roles a `split` column gives its rows."""

Columns = Any
"""A data frame, a mapping of column names to values, or a list of rows, each a mapping."""


def _is_missing(value: object) -> bool:
    """Whether `value` is None, NaN, blank text, or a missing value of pandas, which is not imported for this."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return True
    if isinstance(value, (float, numpy.floating)):
        return math.isnan(value)
    pandas = sys.modules.get("pandas")
    return pandas is not None and (value is pandas.NA or value is pandas.NaT)


def as_name(value: object) -> str | None:
    """Return `value` as the text it is compared by, None when it is missing.

    Equal numbers are one name (1.0 is `1`), as are spellings that differ in surrounding space or in Unicode form.

    Raises:
        TypeError: `value` is neither text nor a number nor a bool.
    """
    if _is_missing(value):
        return None
    scalar = canonical_scalar(value)
    if isinstance(scalar, float) and scalar.is_integer():
        scalar = int(scalar)
    return canonical_text(str(scalar).strip())


def ordered(names: Iterable[str]) -> tuple[str, ...]:
    """Return the distinct `names`, sorted as whole numbers when every one is, else as text."""
    distinct = set(names)
    if all(name.removeprefix("-").isdecimal() for name in distinct):
        return tuple(sorted(distinct, key=lambda name: (int(name), name)))
    return tuple(sorted(distinct))


def _float(value: Any) -> float:  # noqa: ANN401 - any number
    """Return `value` as a float; a whole number too large for one is infinite."""
    try:
        return float(value)
    except OverflowError:
        return math.inf


class _Reader:
    """Reads named columns of one container, all of one length."""

    def __init__(self, data: Columns) -> None:
        if isinstance(data, Mapping) or hasattr(data, "columns"):
            self._names: object = data if isinstance(data, Mapping) else data.columns
            self._column: Callable[[str], list[object]] = lambda name: list(data[name])
            self.rows: int | None = None if isinstance(data, Mapping) else len(data)
        elif isinstance(data, Sequence) and all(isinstance(row, Mapping) for row in data):
            self._names = None
            self._column = lambda name: self._of_rows(data, name)
            self.rows = len(data)
        else:
            raise TypeError(f"a table is a data frame, a mapping of columns or a list of rows, not {type(data)}")

    @staticmethod
    def _of_rows(rows: Sequence[Mapping[str, object]], name: str) -> list[object]:
        absent = sum(name not in row for row in rows)
        if absent:
            raise ValueError(f"{absent} of {len(rows)} rows have no column {name!r}")
        return [row[name] for row in rows]

    def column(self, name: str, role: str) -> list[object]:
        """Return the values of the column `name`, read for the argument `role`."""
        if self._names is not None and name not in self._names:  # type: ignore[operator]
            raise ValueError(f"the table has no column {name!r} ({role}=)")
        values = self._column(name)
        if self.rows is None:
            self.rows = len(values)
        if len(values) != self.rows:
            raise ValueError(f"{role}= has {len(values)} values for {self.rows} rows")
        if not values:
            raise ValueError("the table has no rows")
        return values

    def names(self, name: str, role: str) -> tuple[str | None, ...]:
        """Return the column `name` as text, None where a value is missing."""
        found: list[str | None] = []
        refused = 0
        for value in self.column(name, role):
            try:
                found.append(as_name(value))
            except TypeError:
                refused += 1
        if refused:
            raise ValueError(f"{refused} values of {role}= are neither text nor numbers")
        return tuple(found)

    def complete(self, name: str, role: str) -> tuple[str, ...]:
        """Return the column `name` as text; a missing value is refused."""
        found = self.names(name, role)
        kept = tuple(value for value in found if value is not None)
        if len(kept) != len(found):
            raise ValueError(f"{len(found) - len(kept)} rows have no {role}; every row needs one")
        return kept

    def numbers(self, name: str) -> numpy.ndarray:
        """Return the column `name` as float64, NaN where a value is missing."""
        found: list[float] = []
        refused = 0
        for value in self.column(name, "score"):
            if _is_missing(value):
                found.append(math.nan)
            elif isinstance(value, (int, float, numpy.integer, numpy.floating)) and not isinstance(value, bool):
                found.append(_float(value))
            else:
                refused += 1
        if refused:
            raise ValueError(f"{refused} scores are not numbers; convert the column to float")
        numbers = numpy.array(found, dtype=numpy.float64)
        infinite = int(numpy.isinf(numbers).sum())
        if infinite:
            raise ValueError(f"{infinite} scores are infinite; a score is finite, or missing")
        return numbers


@dataclass(frozen=True, eq=False, repr=False)
class Table:
    """One row per item (per item and fold with both `split` and `fold`), built by `Table.of` and never changed.

    Attributes:
        item: Each row's item id.
        group: Each row's group, usually the person recorded.
        label: Each row's true label.
        predicted: Each row's predicted label, None where the model gave none; None without the column.
        score: Scores as rows by `score_labels`, NaN where missing; None without the column.
        score_labels: The label each score column is for.
        positive: The positive label of a two-label table.
        split: Each row's role, one of `ROLES`; None without the column.
        fold: Each row's fold; None without the column.
    """

    item: tuple[str, ...]
    group: tuple[str, ...]
    label: tuple[str, ...]
    predicted: tuple[str | None, ...] | None
    score: numpy.ndarray | None
    score_labels: tuple[str, ...]
    positive: str | None
    split: tuple[str, ...] | None
    fold: tuple[str, ...] | None

    @classmethod
    def of(  # noqa: PLR0913 - one argument per column the table may name
        cls,
        data: Columns,
        *,
        item: str,
        group: str,
        label: str,
        predicted: str | None = None,
        score: str | Mapping[str, str] | None = None,
        positive: str | None = None,
        split: str | None = None,
        fold: str | None = None,
    ) -> "Table":
        """Return the table of the named columns of `data`: a data frame, a mapping of columns or a list of rows.

        Ids and labels are compared as text without surrounding space, so 1, 1.0 and "1 " are one name; `S1` and `s1`
        are two. A split is refused when two such spellings of a group are on different sides.
        A row the model failed on stays in the table with a missing prediction or score.

        Args:
            data: The container the columns are read from.
            item: The column of item ids.
            group: The column of the group (the person) a split must keep on one side.
            label: The column of true labels.
            predicted: The column of predicted labels.
            score: The column of scores of the `positive` label, or a mapping of each label to its column.
            positive: The positive label, of a table with two labels.
            split: The column of each row's role: `train`, `val` or `test`.
            fold: The column of folds. Alone, each row is tested in its fold and trained on in the others; with
                `split`, the table has a row per item and fold.

        Raises:
            TypeError: `data` is none of these containers.
            ValueError: a column is not there, is named for two uses or does not fit its use. Messages give counts,
                never ids.
        """
        if predicted is None and score is None:
            raise ValueError("name the model's output: score= or predicted=")
        read = _Reader(data)
        items = read.complete(item, "item")
        labels = read.complete(label, "label")
        outcome = as_name(positive)
        _check_positive(outcome, set(labels), score)
        by_label = _score_columns(score, outcome, set(labels))
        _distinct(
            [("item=", item), ("group=", group), ("fold=", fold)],
            [("label=", label), ("predicted=", predicted), *((f"score= of {k!r}", v) for k, v in by_label.items())],
        )
        table = cls(
            item=items,
            group=read.complete(group, "group"),
            label=labels,
            predicted=None if predicted is None else read.names(predicted, "predicted"),
            score=frozen_array(numpy.column_stack([read.numbers(c) for c in by_label.values()])) if by_label else None,
            score_labels=tuple(by_label),
            positive=outcome,
            split=None if split is None else _roles(read.names(split, "split")),
            fold=None if fold is None else read.complete(fold, "fold"),
        )
        table._check_items()
        return table

    def _check_items(self) -> None:
        per_fold = self.split is not None and self.fold is not None
        rows = set(zip(self.item, self.fold or (), strict=True)) if per_fold else set(self.item)
        if len(rows) != len(self.item):
            repeated = len(self.item) - len(rows)
            raise ValueError(f"{repeated} rows repeat an item{' within a fold' if per_fold else ''}; give one row each")
        if per_fold:
            facts = set(zip(self.item, self.group, self.label, strict=True))
            changing = len(facts) - len(set(self.item))
            if changing:
                raise ValueError(f"{changing} items change group or label between folds")

    @cached_property
    def digest(self) -> str:
        """The sha256 of the table's values; column names and the container are not part of it."""
        return value_digest("senselab.evaluation.Table", {f.name: getattr(self, f.name) for f in fields(self)})

    def __len__(self) -> int:
        """Return the number of rows."""
        return len(self.item)

    def __repr__(self) -> str:
        """Return the table's counts; ids are never shown."""
        return f"Table({len(self)} rows, {len(set(self.group))} groups, {len(set(self.label))} labels)"


def _distinct(kept: Iterable[tuple[str, str | None]], scored: Iterable[tuple[str, str | None]]) -> None:
    """Refuse a `scored` column with a second use; the `kept` ones, which say how rows belong together, may be one."""
    used = {name: use for use, name in kept if name is not None}
    for use, name in scored:
        if name is not None and used.setdefault(name, use) != use:
            raise ValueError(f"{used[name]} and {use} name the same column")


def _score_columns(score: str | Mapping[str, str] | None, positive: str | None, labels: set[str]) -> dict[str, str]:
    """Return the score column of each label, by the label's name."""
    if score is None:
        return {}
    if isinstance(score, str):
        return {} if positive is None else {positive: score}
    named = [(as_name(key), column) for key, column in score.items()]
    columns = {name: column for name, column in named if name is not None}
    missing = sum(name is None for name, _ in named)
    if missing:
        raise ValueError(f"{missing} keys of score= are missing values; each key is a label")
    if len(columns) != len(named):
        raise ValueError(f"{len(named) - len(columns)} keys of score= repeat a label (1 and '1' are one)")
    unscored = len(labels - columns.keys())
    if unscored:
        raise ValueError(f"{unscored} labels of the table have no score column")
    return columns


def _check_positive(positive: str | None, labels: set[str], score: str | Mapping[str, str] | None) -> None:
    if positive is None:
        if isinstance(score, str):
            raise ValueError("one score column needs positive=, the label it scores")
        return
    if isinstance(score, Mapping):
        raise ValueError("positive= goes with one score column; with a column per label, leave it out")
    if len(labels) > 2:  # noqa: PLR2004 - a positive label has one other
        raise ValueError(f"positive= is for two labels; the table has {len(labels)} labels")
    if positive not in labels:
        raise ValueError(f"no row has the positive label {positive!r}")


def _roles(values: Sequence[str | None]) -> tuple[str, ...]:
    kept = tuple(value for value in values if value in ROLES)
    if len(kept) != len(values):
        raise ValueError(f"{len(values) - len(kept)} rows have a split other than {', '.join(ROLES)}, in lower case")
    return kept
