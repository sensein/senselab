"""The split a table carries, checked: no group on two sides, no empty side, no class training never saw."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal, get_args

import numpy

from senselab.evaluation._codes import codes, group_codes
from senselab.evaluation.table import ROLES, Table, as_name, ordered

Protocol = Literal["unseen_group"]
"""What a score claims: `unseen_group`, that the model works on groups it was not trained on."""


class SplitViolation(ValueError):
    """A table's split does not meet its protocol, or cannot be told to; the message gives counts, never ids."""


def check_protocol(protocol: object) -> None:
    """Refuse a protocol that is not checked here.

    Raises:
        ValueError: `protocol` is not `unseen_group`.
    """
    if protocol not in get_args(Protocol):
        raise ValueError(f"protocol is 'unseen_group', not {protocol!r}")


_WHOLE = re.compile(r"(-?)0*([0-9]+)(?:\.0+)?")
"""A whole number, however many zeros are before it or after its point."""


def _likeness(name: str) -> str:
    """Return what `name` shares with other spellings of it: no case, space, invisible characters or idle zeros."""
    visible = "".join(c for c in name if unicodedata.category(c) != "Cf")
    text = "".join(visible.casefold().split())
    whole = _WHOLE.fullmatch(text)
    return whole[1] + whole[2] if whole else text


def _on_several(keys: numpy.ndarray, sides: numpy.ndarray) -> numpy.ndarray:
    """Return the distinct `keys` whose rows are on more than one of the `sides`."""
    pairs = numpy.unique(numpy.column_stack([keys, sides]), axis=0)
    distinct, counts = numpy.unique(pairs[:, 0], return_counts=True)
    found: numpy.ndarray = distinct[counts > 1]
    return found


@dataclass(frozen=True, eq=False, repr=False)
class Splits:
    """Which rows of a table are trained on, validated on and tested on, once the protocol was found to hold.

    Attributes:
        protocol: The protocol that was checked.
        table: The digest of the table the split was read from.
        folds: The folds in order; empty when the table has none.
    """

    protocol: Protocol
    table: str
    folds: tuple[str, ...]
    _fold: numpy.ndarray
    _role: numpy.ndarray | None

    @classmethod
    def from_table(cls, table: Table, protocol: Protocol) -> "Splits":
        r"""Return the split in the `split` and `fold` columns of `table`.

        Ids on different sides that differ only in case, spacing or the zeros of a whole number (`01`, `1.0`) are
        refused, for they may be one group. The message has their count; to find them, with `re` and `itertools`:

        ```python
        key = lambda i: re.sub(r"^0+(?=\d)|\.0+$|\s", "", "".join(filter(str.isprintable, i.casefold())))
        alike = itertools.groupby(sorted({str(i) for i in data["speaker"]}, key=key), key)
        print([ids for _, found in alike if len(ids := list(found)) > 1])
        ```

        Other spellings are not caught: `s01` and `s1`, or `N-1` and `N_1`, are two groups.

        Raises:
            ValueError: `protocol` is not one of `Protocol`.
            SplitViolation: the table has neither column, or in some fold a group is on two sides, no row is trained
                on or tested, a label is missing from training, or two ids on different sides are spelled alike.
        """
        check_protocol(protocol)
        if table.split is None and table.fold is None:
            raise SplitViolation("the table has no split= or fold= column to check")
        folds = () if table.fold is None else ordered(table.fold)
        fold = numpy.zeros(len(table), numpy.int64) if table.fold is None else codes(table.fold, folds)
        role = None if table.split is None else codes(table.split, ROLES)
        if role is None:
            _check_in_turn(table, fold, len(folds))
        else:
            _check_roles(table, fold, role, max(len(folds), 1))
        return cls(protocol, table.digest, folds, fold, role)

    def rows(self, role: str, fold: object = None) -> numpy.ndarray:
        """Return the numbers of the rows with `role` in `fold`; without `fold`, in any fold.

        Raises:
            ValueError: `role` is not one of `ROLES`, or `fold` is a missing value or not in the table.
        """
        if role not in ROLES:
            raise ValueError(f"a role is one of {', '.join(ROLES)}, not {role!r}")
        name = as_name(fold)
        if name is None and fold is not None:
            raise ValueError("fold= is a missing value; leave it out for every fold")
        if name is not None and name not in self.folds:
            raise ValueError(f"the table has no fold {name!r}; it has {len(self.folds)}")
        inside = numpy.ones(len(self._fold), bool) if name is None else self._fold == self.folds.index(name)
        if self._role is not None:
            return numpy.flatnonzero(inside & (self._role == ROLES.index(role)))
        if role == "val":
            return numpy.empty(0, numpy.intp)
        return numpy.flatnonzero(inside if role == "test" or name is None else ~inside)


def _check_groups(table: Table, fold: numpy.ndarray, side: numpy.ndarray) -> None:
    """Refuse a group with rows on several sides within a fold, by its id and then by what alike ids share."""
    group, _ = group_codes(table.group)
    alike, _ = group_codes([_likeness(name) for name in dict.fromkeys(table.group)])
    for key, fault in (
        (group, "are on more than one side of a split; each must stay on one"),
        (
            alike[group],
            "are spelled in several ways on different sides of a split (case, spacing or idle zeros); spell the ids "
            "the same way if they are one person, or make them clearly different if they are two",
        ),
    ):
        size = int(key.max()) + 1
        leaking = len(numpy.unique(_on_several(fold * size + key, side) % size))
        if leaking:
            raise SplitViolation(f"{leaking} groups {fault}")


def _check_labels(unseen: int) -> None:
    if unseen:
        raise SplitViolation(f"{unseen} labels are missing from training in a fold that validates or tests on them")


def _check_in_turn(table: Table, fold: numpy.ndarray, folds: int) -> None:
    """Check folds that are each tested once, by a model trained on all the others."""
    if folds == 1:
        raise SplitViolation("fold= has one fold, which leaves no row to train on; add split= to give each row's role")
    _check_groups(table, numpy.zeros_like(fold), fold)
    label, labels = group_codes(table.label)
    _check_labels(labels - len(_on_several(label, fold)))


def _check_roles(table: Table, fold: numpy.ndarray, role: numpy.ndarray, folds: int) -> None:
    """Check each fold's own train, val and test rows."""
    sides = numpy.zeros((folds, len(ROLES)), numpy.intp)
    numpy.add.at(sides, (fold, role), 1)
    for needed in ("train", "test"):
        empty = int((sides[:, ROLES.index(needed)] == 0).sum())
        if empty:
            where = f" in {empty} of {folds} folds" if table.fold is not None else ""
            raise SplitViolation(
                f"split= has no {needed} rows{where}, so the split cannot be checked; add them, or leave split= out"
            )
    _check_groups(table, fold, role)
    label, labels = group_codes(table.label)
    cells = numpy.zeros((folds, labels, len(ROLES)), numpy.intp)
    numpy.add.at(cells, (fold, label, role), 1)
    trained = cells[:, :, ROLES.index("train")]
    unseen = (trained == 0) & (cells.sum(axis=2) > 0)
    _check_labels(int(unseen.any(axis=0).sum()))
