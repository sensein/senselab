"""The split a table carries, checked: no group on two sides, no empty side, no class training never saw."""

from dataclasses import dataclass
from typing import Literal, get_args

import numpy

from senselab.evaluation.table import ROLES, Table, as_name, codes, ordered

Protocol = Literal["unseen_group"]
"""What a score claims: `unseen_group`, that the model works on groups it was not trained on."""


class SplitViolation(ValueError):
    """A table's split does not meet its protocol; the message gives counts, never ids."""


def check_protocol(protocol: object) -> None:
    """Refuse a protocol that is not checked here.

    Raises:
        ValueError: `protocol` is not `unseen_group`.
    """
    if protocol not in get_args(Protocol):
        raise ValueError(f"protocol is 'unseen_group', not {protocol!r}")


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
        """Return the split in the `split` and `fold` columns of `table`.

        Raises:
            ValueError: `protocol` is not one of `Protocol`.
            SplitViolation: the table has neither column, or in some fold a group is on two sides, no row is trained
                on or tested, or a label is missing from training.
        """
        check_protocol(protocol)
        if table.split is None and table.fold is None:
            raise SplitViolation("the table has no split= or fold= column to check")
        folds = () if table.fold is None else ordered(table.fold)
        fold = numpy.zeros(len(table), numpy.intp) if table.fold is None else codes(table.fold, folds)
        role = None if table.split is None else codes(table.split, ROLES)
        if role is None:
            _check_in_turn(table, fold, len(folds))
        else:
            _check_roles(table, fold, role, max(len(folds), 1))
        return cls(protocol, table.digest, folds, fold, role)

    def rows(self, role: str, fold: object = None) -> numpy.ndarray:
        """Return the numbers of the rows with `role` in `fold`; without `fold`, in any fold.

        Raises:
            ValueError: `role` is not one of `ROLES`, or the table has no such fold.
        """
        if role not in ROLES:
            raise ValueError(f"a role is one of {', '.join(ROLES)}, not {role!r}")
        name = as_name(fold)
        if name is not None and name not in self.folds:
            raise ValueError(f"the table has no fold {name!r}; it has {len(self.folds)}")
        inside = numpy.ones(len(self._fold), bool) if name is None else self._fold == self.folds.index(name)
        if self._role is not None:
            return numpy.flatnonzero(inside & (self._role == ROLES.index(role)))
        if role == "val":
            return numpy.empty(0, numpy.intp)
        return numpy.flatnonzero(inside if role == "test" or name is None else ~inside)


def _refuse(groups: int, labels: int) -> None:
    if groups:
        raise SplitViolation(f"{groups} groups are on more than one side of a split; each must stay on one")
    if labels:
        raise SplitViolation(f"{labels} labels are missing from training in a fold that validates or tests on them")


def _check_in_turn(table: Table, fold: numpy.ndarray, folds: int) -> None:
    """Check folds that are each tested once, by a model trained on all the others."""
    if folds == 1:
        raise SplitViolation("fold= has one fold, which leaves no row to train on; add split= to give each row's role")
    labels = codes(table.label, ordered(table.label))
    spread = len(_on_several(labels, fold))
    _refuse(len(_on_several(codes(table.group, ordered(table.group)), fold)), len(numpy.unique(labels)) - spread)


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
    groups, labels = ordered(table.group), ordered(table.label)
    leaking = _on_several(fold * len(groups) + codes(table.group, groups), role)
    cells = numpy.zeros((folds, len(labels), len(ROLES)), numpy.intp)
    numpy.add.at(cells, (fold, codes(table.label, labels), role), 1)
    trained = cells[:, :, ROLES.index("train")]
    unseen = (trained == 0) & (cells.sum(axis=2) > 0)
    _refuse(len(numpy.unique(leaking % len(groups))), int(unseen.any(axis=0).sum()))
