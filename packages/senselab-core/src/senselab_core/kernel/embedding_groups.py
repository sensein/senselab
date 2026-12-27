"""The groups found among embeddings of one space, one row per embedding."""

import itertools
import math
from collections import Counter
from collections.abc import Mapping
from typing import Annotated, Literal

import numpy
from pydantic import BeforeValidator, Field, StringConstraints, model_validator

from senselab_core.kernel._base import ArrayForm, Frozen, NonEmptyStr, as_int64_array, as_numeric_array, require_finite
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.embedding_space import embedding_purpose
from senselab_core.kernel.formats import FormatTag, Formatted

Cosine = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
Status = Literal["grouped", "unsure", "left_out"]
Reason = Annotated[str, StringConstraints(pattern=r"^[a-z]+(-[a-z]+)*$")]


def _cosines(v: object) -> numpy.ndarray:
    a = require_finite(as_numeric_array(v, 1), "a similarity column", nan_is_missing=True)
    if numpy.any(numpy.abs(a) > 1):
        raise ValueError("a similarity is a cosine, from -1 to 1")
    return a


def _places(v: object) -> numpy.ndarray:
    a = as_int64_array(v, "places")
    if numpy.any(a < 0):
        raise ValueError("a place is counted from 0")
    return a


CosineArray = Annotated[
    numpy.ndarray,
    BeforeValidator(_cosines),
    ArrayForm(("number",), 1, None, "One cosine per embedding or per group, from -1 to 1; a NaN is a missing one."),
]
PlaceArray = Annotated[
    numpy.ndarray,
    BeforeValidator(_places),
    ArrayForm(("integer",), 1, None, "One place per embedding, counting from 0."),
]


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'s' * (n != 1)}"


LINES = 10
"""The most groups, and the most pairs of groups, that the text of an `EmbeddingGroups` has a line for, and the most
absent values whose place it gives."""


def _listed(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{name} {n}" for name, n in counts.items())


def group_label(index: int) -> str:
    """Return the label of the group that is the `index`-th to appear, from 0."""
    return f"P{index}"


class GroupPair(Frozen):
    """Two groups that may be one, by label, and the mean cosine between their members."""

    first: NonEmptyStr
    second: NonEmptyStr
    similarity: Cosine


class EmbeddingGroups(Formatted):
    """The group of each of a list of embeddings, a row per embedding in the order given.

    `label` is `P0`, `P1`, ... by first appearance, on `grouped` rows alone; a label is local to the list it was made
    on. An `unsure` or `left_out` row has a `reason` in its place.

    `source` is the place, in the list given, of the value that held the embedding, and `row` its row there: 0 for an
    `Embedding`. A row of `EmbeddingRows` without an embedding is not here.

    `absent_source` is the place of each value of that list that was absent as a whole, and `absent_cause` why: a
    cause of the content. A value whose every row lacks an embedding is not one of them.

    `nearest` and `second_nearest` are the two most similar groups with a label, and `similarity` and
    `second_similarity` the mean cosine to their members, the embedding itself left out. The only one with its label has
    no nearest, and the closest other group as its second. Only `label` says that an embedding is in a group.

    The embeddings are in `space`, in which two at least `same_from` alike were taken as the same and two under
    `different_below` as different. `clustered` is how many were compared with one another: of more, a sample was, and
    the others joined the groups found in it.

    `lowest_similarity` holds, per group in the order of the labels, the lowest cosine between two embeddings with its
    label, a NaN for a group of one. `may_be_one` are the closest pairs of groups at least `different_below` alike,
    the most alike first, and `may_be_one_count` how many such pairs there are.
    """

    format: FormatTag = "embedding-groups@2.0"

    space: NonEmptyStr
    same_from: Cosine
    different_below: Cosine
    source: PlaceArray
    row: PlaceArray
    label: tuple[NonEmptyStr | None, ...]
    status: tuple[Status, ...]
    reason: tuple[Reason | None, ...]
    nearest: tuple[NonEmptyStr | None, ...]
    similarity: CosineArray
    second_nearest: tuple[NonEmptyStr | None, ...]
    second_similarity: CosineArray
    clustered: Annotated[int, Field(ge=1)]
    lowest_similarity: CosineArray
    may_be_one: tuple[GroupPair, ...] = ()
    may_be_one_count: Annotated[int, Field(ge=0)] = 0
    absent_source: PlaceArray
    absent_cause: tuple[NonEmptyStr, ...]

    @model_validator(mode="after")
    def _check_rows(self) -> "EmbeddingGroups":
        closest = (self.nearest, self.similarity, self.second_nearest, self.second_similarity)
        columns = (self.source, self.row, self.label, self.reason, *closest)
        if {len(column) for column in columns} != {len(self.status)}:
            raise ValueError("columns differ in length")
        places = zip(self.source.tolist(), self.row.tolist(), strict=True)
        if any(a >= b for a, b in itertools.pairwise(places)):
            raise ValueError("source and row name each embedding once, in the order given")
        if self.clustered > len(self.status):
            raise ValueError(f"clustered {self.clustered} of {len(self.status)} embeddings")
        if self.different_below > self.same_from:
            raise ValueError(f"different_below {self.different_below} is over same_from {self.same_from}")
        for i, (label, status, reason) in enumerate(zip(self.label, self.status, self.reason, strict=True)):
            if (label is not None) != (status == "grouped") or (reason is None) != (status == "grouped"):
                raise ValueError(f"row {i} is {status} with label {label!r} and reason {reason!r}")
        if (labels := list(self.sizes)) != [group_label(i) for i in range(len(labels))]:
            raise ValueError(f"labels are P0, P1, ... by first appearance, got {labels}")
        return self

    @model_validator(mode="after")
    def _check_absent(self) -> "EmbeddingGroups":
        places = self.absent_source.tolist()
        if len(places) != len(self.absent_cause) or any(a >= b for a, b in itertools.pairwise(places)):
            raise ValueError("absent_source names each absent value once, in the order given, with one absent_cause")
        if held := sorted(set(places) & set(self.source.tolist())):
            raise ValueError(f"the values at {held} are absent and hold an embedding")
        return self

    @model_validator(mode="after")
    def _check_nearest(self) -> "EmbeddingGroups":
        sizes = self.sizes
        for names, values in ((self.nearest, self.similarity), (self.second_nearest, self.second_similarity)):
            for i, (name, missing) in enumerate(zip(names, numpy.isnan(values).tolist(), strict=True)):
                if (name is None) != missing or (name is not None and name not in sizes):
                    raise ValueError(f"row {i} names group {name!r} for a similarity of {values[i]}")
        if numpy.any(self.second_similarity > self.similarity):
            raise ValueError("second_similarity is at most similarity")
        pairs = zip(self.similarity.tolist(), self.second_similarity.tolist(), strict=True)
        rows = zip(self.label, self.nearest, self.second_nearest, pairs, strict=True)
        for i, (label, first, second, (similarity, second_similarity)) in enumerate(rows):
            alone = label is not None and sizes[label] == 1
            if (first is None) != (alone or not sizes) or (label is not None and first not in (None, label)):
                raise ValueError(f"row {i} with label {label!r} has {first!r} as its nearest group")
            if (second is None) != (len(sizes) <= 1) or (second is not None and second in (first, label)):
                raise ValueError(f"row {i} has {second!r} as its second group, of {len(sizes)}")
            if label is not None and (similarity < self.same_from or second_similarity >= self.same_from):
                raise ValueError(f"row {i} is in {label!r} at {similarity}, and at {second_similarity} to the second")
        return self

    @model_validator(mode="after")
    def _check_groups(self) -> "EmbeddingGroups":
        sizes = self.sizes
        if numpy.isnan(self.lowest_similarity).tolist() != [size == 1 for size in sizes.values()]:
            raise ValueError("lowest_similarity holds one value per group, a NaN for a group of one")
        order = {label: i for i, label in enumerate(sizes)}
        pairs = [(order.get(p.first, -1), order.get(p.second, -1)) for p in self.may_be_one]
        if any(not 0 <= first < second for first, second in pairs) or len(set(pairs)) != len(pairs):
            raise ValueError("may_be_one holds each pair of labels once, the first to appear first")
        alike = [p.similarity for p in self.may_be_one]
        if alike != sorted(alike, reverse=True) or (alike and alike[-1] < self.different_below):
            raise ValueError("may_be_one holds pairs at least different_below alike, the most alike first")
        if not len(pairs) <= self.may_be_one_count <= math.comb(len(sizes), 2):
            raise ValueError(f"may_be_one_count {self.may_be_one_count} for {len(pairs)} pairs of {len(sizes)} groups")
        return self

    @property
    def sizes(self) -> Counter[str]:
        """The number of embeddings in each group, by label, in order of appearance."""
        return Counter(label for label in self.label if label is not None)

    def reasons(self, status: Status) -> Mapping[str, int]:
        """Return the number of embeddings of `status` for each reason."""
        held = zip(self.status, self.reason, strict=True)
        return Counter(reason for found, reason in held if found == status and reason is not None)

    def _group_lines(self) -> list[str]:
        unsure = Counter(near for near, status in zip(self.nearest, self.status, strict=True) if status == "unsure")
        sizes = self.sizes
        shown = {label for label, _ in sizes.most_common(LINES)}
        lines = []
        for (label, size), lowest in zip(sizes.items(), self.lowest_similarity.tolist(), strict=True):
            if label not in shown:
                continue
            line = f"{label}: {_count(size, 'embedding')}"
            if unsure[label]:
                line += f"; the closest named group of {unsure[label]} unsure"
            if lowest < self.different_below:
                line += f"; two members are less alike ({lowest:.2f}) than the first number of `band`"
            elif size > 1:
                line += f"; lowest similarity between two members {lowest:.2f}"
            lines.append(line)
        if rest := [size for label, size in sizes.items() if label not in shown]:
            lines.append(f"{_count(len(rest), 'more group')}, of at most {_count(max(rest), 'embedding')} each")
        return lines

    def __str__(self) -> str:
        """Return a line per group and per pair that may be one, and one each for the unsure, left out and absent."""
        purpose = embedding_purpose(self.space, REGISTRY)
        one = "person" if purpose == "tells-people-apart" else "group"
        rows = len(self.status)
        first = f"{_count(len(self.sizes), 'group')} of {_count(rows, 'embedding')}. Labels are local to this list."
        lines = [first + " A group can hold more than one person." * (purpose != "other")]
        if self.clustered < rows:
            lines.append(
                f"{self.clustered} of the {rows} were clustered; the others joined the group they were most like, "
                "if any."
            )
        lines += self._group_lines()
        lines += [
            f"{p.first} and {p.second} may be one {one} (similarity {p.similarity:.2f})"
            for p in self.may_be_one[:LINES]
        ]
        if more := self.may_be_one_count - len(self.may_be_one[:LINES]):
            lines.append(f"{_count(more, 'more pair')} may be one, none more alike")
        if held := self.reasons("unsure"):
            alike = (self.second_similarity >= self.same_from).tolist()
            rows_of_two = zip(self.status, alike, self.nearest, self.second_nearest, strict=True)
            both = Counter(f"{a} and {b}" for found, two, a, b in rows_of_two if two and found == "unsure")
            where = ", ".join(f"{n} like both {names}" for names, n in both.most_common(LINES))
            lines.append(f"{sum(held.values())} unsure ({_listed(held)}){': ' * bool(where)}{where}")
        if held := self.reasons("left_out"):
            lines.append(f"{sum(held.values())} left out ({_listed(held)})")
        if places := self.absent_source.tolist():
            shown = ", ".join(map(str, places[:LINES]))
            shown += f" and {len(places) - LINES} more" if len(places) > LINES else ""
            were, at = ("was", "place") if len(places) == 1 else ("were", "places")
            why = _listed(Counter(self.absent_cause))
            lines.append(f"{len(places)} of the values given {were} absent ({why}): {at} {shown}, counting from 0")
        return "\n".join(lines)
