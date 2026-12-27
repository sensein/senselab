"""The groups found among embeddings of one space, one row per embedding."""

from collections import Counter
from collections.abc import Mapping
from typing import Annotated, Literal

import numpy
from pydantic import BeforeValidator, Field, StringConstraints, model_validator

from senselab_core.kernel._base import ArrayForm, Frozen, NonEmptyStr, as_numeric_array, require_finite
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


CosineArray = Annotated[
    numpy.ndarray,
    BeforeValidator(_cosines),
    ArrayForm(("number",), 1, None, "One cosine per embedding, from -1 to 1; a NaN is a missing one."),
]


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'s' * (n != 1)}"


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

    `nearest` and `second_nearest` are the two most similar groups and `similarity` and `second_similarity` the mean
    cosine to their members, the embedding itself left out, so that one alone in its group has the closest other group
    as its second and no nearest. Only `label` says that an embedding is in a group.

    The embeddings are in `space`, in which two at least `same_from` alike were taken as the same and two under
    `different_below` as different. `may_be_one` are the pairs of groups at least `different_below` alike.
    """

    format: FormatTag = "embedding-groups@1.0"

    space: NonEmptyStr
    same_from: Cosine
    different_below: Cosine
    label: tuple[NonEmptyStr | None, ...]
    status: tuple[Status, ...]
    reason: tuple[Reason | None, ...]
    nearest: tuple[NonEmptyStr | None, ...]
    similarity: CosineArray
    second_nearest: tuple[NonEmptyStr | None, ...]
    second_similarity: CosineArray
    may_be_one: tuple[GroupPair, ...] = ()

    @model_validator(mode="after")
    def _check_rows(self) -> "EmbeddingGroups":
        columns = (self.label, self.reason, self.nearest, self.similarity, self.second_nearest, self.second_similarity)
        if {len(column) for column in columns} != {len(self.status)}:
            raise ValueError("columns differ in length")
        if self.different_below > self.same_from:
            raise ValueError(f"different_below {self.different_below} is over same_from {self.same_from}")
        for i, (label, status, reason) in enumerate(zip(self.label, self.status, self.reason, strict=True)):
            if (label is not None) != (status == "grouped") or (reason is None) != (status == "grouped"):
                raise ValueError(f"row {i} is {status} with label {label!r} and reason {reason!r}")
        if (labels := list(self.sizes)) != [group_label(i) for i in range(len(labels))]:
            raise ValueError(f"labels are P0, P1, ... by first appearance, got {labels}")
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
        for i, (label, first, second) in enumerate(zip(self.label, self.nearest, self.second_nearest, strict=True)):
            alone = label is not None and sizes[label] == 1
            expected = first is not None or second is None if label is None else first == label
            if not (expected or (alone and first is None)):
                raise ValueError(f"row {i} with label {label!r} has {first!r} as its nearest group")
            if second is not None and second in (first, label):
                raise ValueError(f"row {i} names group {second!r} twice")
        return self

    @model_validator(mode="after")
    def _check_pairs(self) -> "EmbeddingGroups":
        order = {label: i for i, label in enumerate(self.sizes)}
        pairs = [(order.get(p.first, -1), order.get(p.second, -1)) for p in self.may_be_one]
        if any(not 0 <= first < second for first, second in pairs) or len(set(pairs)) != len(pairs):
            raise ValueError("may_be_one holds each pair of labels once, the first to appear first")
        return self

    @property
    def sizes(self) -> Mapping[str, int]:
        """The number of embeddings in each group, by label, in order of appearance."""
        return Counter(label for label in self.label if label is not None)

    def reasons(self, status: Status) -> Mapping[str, int]:
        """Return the number of embeddings of `status` for each reason."""
        held = zip(self.status, self.reason, strict=True)
        return Counter(reason for found, reason in held if found == status and reason is not None)

    def __str__(self) -> str:
        """Return a line per group, one per pair that may be one, and one each for what is unsure and left out."""
        people = embedding_purpose(self.space, REGISTRY) == "tells-people-apart"
        lines = [
            f"{_count(len(self.sizes), 'group')} of {_count(len(self.status), 'embedding')}. Labels are local to this "
            "list.",
            *(f"{label}: {size}" for label, size in self.sizes.items()),
            *(
                f"{p.first} and {p.second} may be one {'person' if people else 'group'} (similarity {p.similarity:.2f})"
                for p in self.may_be_one
            ),
        ]
        if held := self.reasons("unsure"):
            rows = zip(self.status, self.nearest, self.second_nearest, strict=True)
            near = Counter(", then ".join(filter(None, names)) for status, *names in rows if status == "unsure")
            where = ", ".join(f"{n} closest to {names}" for names, n in near.items() if names)
            lines.append(f"{sum(held.values())} unsure ({_listed(held)}){': ' * bool(where)}{where}")
        if held := self.reasons("left_out"):
            lines.append(f"{sum(held.values())} left out ({_listed(held)})")
        return "\n".join(lines)
