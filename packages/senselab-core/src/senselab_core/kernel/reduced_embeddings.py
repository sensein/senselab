"""The reduced vectors of a group of embeddings of one space, one row per embedding."""

import itertools
from collections import Counter
from collections.abc import Mapping
from typing import Annotated, Literal

import numpy
from pydantic import BeforeValidator, model_validator

from senselab_core.kernel._base import ArrayForm, NonEmptyStr, as_numeric_array, require_finite
from senselab_core.kernel.formats import FormatTag, Formatted
from senselab_core.kernel.places import PlaceArray, check_absent_places
from senselab_core.kernel.results import check_missing_rows


def _vectors(v: object) -> numpy.ndarray:
    a = as_numeric_array(v, 2)
    if a.shape[1] == 0 or not a.shape[0]:
        raise ValueError("reduced vectors hold at least one row and one component")
    return require_finite(a, "reduced vectors", nan_is_missing=True)


def _shares(v: object) -> numpy.ndarray:
    a = require_finite(as_numeric_array(v, 1), "explained variance ratios")
    if numpy.any((a < 0) | (a > 1)):
        raise ValueError("an explained variance ratio is a share, from 0 to 1")
    if numpy.any(numpy.diff(a) > 0):
        raise ValueError("explained variance ratios are in decreasing order")
    return a


def _listed(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{cause} {n}" for cause, n in counts.items())


class ReducedEmbeddings(Formatted):
    """Each embedding of a list reduced to fewer dimensions, together, in the order given.

    `vectors` holds one row for each row of each value that was present, in the order given: `source` is the place
    of its value in that list, and `row` its row in that value. A row without an embedding is NaN throughout and
    has its cause in `missing`; the other rows have `missing` None. `absent_source` is the place of each value of
    the list that was absent as a whole, and `absent_cause` why.

    `space` names the fit: the input space with the digest of the fit, so vectors from another fit have another
    space. `explained_variance_ratio` holds, one per component, the share of the variance of all dimensions of the
    vectors that were reduced that the component explains, in decreasing order; it is None for a method that has
    no such shares, which `pca` is not.
    """

    format: FormatTag = "reduced-embeddings@1.0"

    space: NonEmptyStr
    method: Literal["pca"]
    vectors: Annotated[
        numpy.ndarray,
        BeforeValidator(_vectors),
        ArrayForm(("number",), 2, None, "One reduced embedding per row, one component per column."),
    ]
    missing: tuple[NonEmptyStr | None, ...]
    source: PlaceArray
    row: PlaceArray
    explained_variance_ratio: (
        Annotated[
            numpy.ndarray,
            BeforeValidator(_shares),
            ArrayForm(("number",), 1, None, "The share of the variance each component explains, from 0 to 1."),
        ]
        | None
    )
    absent_source: PlaceArray
    absent_cause: tuple[NonEmptyStr, ...]

    @model_validator(mode="after")
    def _check_rows(self) -> "ReducedEmbeddings":
        if (
            len(self.source) != len(self.vectors)
            or len(self.row) != len(self.vectors)
            or len(self.missing) != len(self.vectors)
        ):
            raise ValueError(f"source, row and missing name each of the {len(self.vectors)} rows once")
        if self.explained_variance_ratio is None:
            if self.method == "pca":
                raise ValueError("pca gives explained_variance_ratio")
        elif len(self.explained_variance_ratio) != self.vectors.shape[1]:
            raise ValueError(
                f"explained_variance_ratio has {len(self.explained_variance_ratio)} shares for "
                f"{self.vectors.shape[1]} components"
            )
        if all(cause is not None for cause in self.missing):
            raise ValueError("reduced vectors hold at least one vector, not only missing rows")
        check_missing_rows(self.vectors, self.missing)
        places = zip(self.source.tolist(), self.row.tolist(), strict=True)
        if any(a >= b for a, b in itertools.pairwise(places)):
            raise ValueError("source and row name each row once, in the order given")
        return self

    @model_validator(mode="after")
    def _check_absent(self) -> "ReducedEmbeddings":
        check_absent_places(self.absent_source, self.absent_cause, self.source)
        return self

    def __str__(self) -> str:
        """Return the numbers of rows, components, missing and absent rows, the variance held, and the space."""
        rows, size = self.vectors.shape
        missing = Counter(self.missing)
        absent = Counter(self.absent_cause)
        parts = [f"{type(self).__name__}: {rows} rows of {size} components by {self.method}"]
        if self.explained_variance_ratio is not None:
            parts.append(f"{float(self.explained_variance_ratio.sum()):.2%} of the variance")
        if without := {cause: n for cause, n in missing.items() if cause is not None}:
            parts.append(f"{sum(without.values())} without a vector ({_listed(Counter(without))})")
        if absent:
            parts.append(f"{len(self.absent_source)} absent ({_listed(absent)})")
        parts.append(f"space {self.space!r}")
        return ", ".join(parts)

    __repr__ = __str__
