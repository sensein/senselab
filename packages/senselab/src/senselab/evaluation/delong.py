"""DeLong's comparison of two AUROCs on the same rows, one row per person."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

import numpy
from pydantic import Field
from scipy.stats import norm
from senselab_core.kernel._base import Frozen, FrozenMapping, value_digest

from senselab.evaluation._output import bullets, p_text, plain, text_table
from senselab.evaluation._ranking import placements
from senselab.evaluation.classification import FOLDS_SHARE, Scored, ranked_together
from senselab.evaluation.resampling import DEFAULTS
from senselab.evaluation.splits import Protocol
from senselab.evaluation.table import Table, as_name

NO_ERROR = "the areas do not vary from row to row, so there is no error"


class DeLongSettings(Frozen):
    """How `delong` makes its bounds, and when it gives none.

    Attributes:
        confidence: The nominal coverage of the bounds.
        min_each: The fewest rows of either label bounds and a p-value are given for.
    """

    confidence: Annotated[float, Field(gt=0, lt=1)] = DEFAULTS["confidence"]
    min_each: Annotated[int, Field(ge=2)] = DEFAULTS["delong"]["min_each"]


@dataclass(frozen=True)
class DeLong:
    """What `delong` found: print it, or take `to_dict()`. Nothing is drawn, so there is no seed.

    Attributes:
        protocol: The protocol both tables' splits are to meet.
        evidence: `checked` when both tables have a split and it was found to meet the protocol, else `declared`.
        rows: Rows scored.
        groups: Groups those rows are from, one each.
        positives: Rows with the positive label.
        negatives: Rows with the other one.
        folds: Folds whose test rows are ranked together, those of the table with more; 0 without folds.
        fold: The fold scored, when one was asked for.
        first: The first classifier's AUROC, None when it is undefined.
        second: The second's.
        value: The first minus the second.
        first_variance: The variance of `first`; it and what follows are None when `reason` says why.
        second_variance: That of `second`.
        covariance: The covariance of the two.
        standard_error: That of `value`.
        low: The lower bound of `value`.
        high: The upper bound.
        z: `value` over its standard error.
        p_value: The two-sided p-value of no difference, from the normal distribution. It is not adjusted for the
            number of comparisons.
        reason: Why something is None, else None.
        settings: The coverage of the bounds and the fewest rows of a label (`DeLongSettings`).
        digest: Identifies the tables, the protocol, the fold and the settings.
        versions: The version of each package that computed the values.
    """

    protocol: Protocol
    evidence: Literal["checked", "declared"]
    rows: int
    groups: int
    positives: int
    negatives: int
    folds: int
    fold: str | None
    first: float | None
    second: float | None
    value: float | None
    settings: Mapping[str, object]
    digest: str
    versions: Mapping[str, str]
    first_variance: float | None = None
    second_variance: float | None = None
    covariance: float | None = None
    standard_error: float | None = None
    low: float | None = None
    high: float | None = None
    z: float | None = None
    p_value: float | None = None
    reason: str | None = None

    @property
    def notes(self) -> tuple[str, ...]:
        """What to know before reading the numbers."""
        if self.folds < 2 or self.value is None:  # noqa: PLR2004 - several folds
            return ()
        return (ranked_together(self.folds), *([FOLDS_SHARE] if self.low is not None else []))

    def to_dict(self) -> dict[str, Any]:
        """Return the comparison as plain JSON values, with its notes."""
        found: dict[str, Any] = plain(self)
        return found | {"notes": list(self.notes)}

    def __str__(self) -> str:
        """Return the areas, the difference, its bounds and p-value, then what is missing and the notes."""
        shown = ["-" if v is None else f"{v:.3f}" for v in (self.first, self.second)]
        signed = ["-" if v is None else f"{v:+.3f}" for v in (self.value, self.low, self.high)]
        row = (*shown, signed[0], "-" if self.low is None else " to ".join(signed[1:]), p_text(self.p_value))
        parts = [
            f"DeLong, {self.protocol} ({self.evidence}): AUROC over {self.positives} positive and {self.negatives} "
            "other rows, one per group",
            text_table(("first", "second", "difference", "interval", "p"), [row], names=0),
            bullets("No interval", [self.reason] if self.reason else []),
            bullets("Notes", self.notes),
        ]
        return "\n\n".join(part for part in parts if part)


def covariances(first: numpy.ndarray, second: numpy.ndarray, positive: numpy.ndarray) -> numpy.ndarray:
    """Return DeLong's `(2, 2)` covariance matrix of the AUROCs of two scores; each label has two rows or more."""
    placed = numpy.stack([placements(score, positive) for score in (first, second)])
    return numpy.asarray(sum(numpy.cov(placed[:, side]) / side.sum() for side in (positive, ~positive)))


def delong(
    first: Table, second: Table, protocol: Protocol, *, fold: object = None, settings: DeLongSettings | None = None
) -> DeLong:
    """Return the AUROCs of two classifiers on the same test rows and DeLong's test of their difference.

    There are no bounds and no p-value with fewer than 40 rows of either label, as the bounds would be too narrow; the
    areas are given all the same. The limit is a setting of `DeLongSettings`. Even with 40 or more rows of each label,
    95 % bounds can miss the true difference in about 8 % of cases rather than 5 %. That holds up to a true AUROC of
    0.97. At 0.99 against 0.95 it was about 12 %, and nearer to 1 it was not measured and is likely more.

    The method takes every row as independent of the others. Tables with several rows of a person are refused, as the
    bounds would be too narrow: `compare_classifiers` draws whole people and gives the difference of their AUROCs too.
    There is no form of the test for such tables here.

    The variances are for the chance in who was tested, with the scores as they are, and do not cover training the
    models again. With several folds the models share training groups, so their scores are not independent, and the
    bounds can be too narrow and the p-value too small.

    ```python
    names = {"item": "clip", "group": "speaker", "label": "hoarse", "positive": "yes"}
    old, new = (sl.evaluation.Table.of(data, **names, score=column) for column in ("p_old", "p_new"))
    print(sl.evaluation.delong(new, old, "unseen_group"))
    ```

    Args:
        first: The rows of one classifier, from `Table.of` with `positive=` and one `score=` column.
        second: Those of the other, for the same items.
        protocol: What the scores claim: `unseen_group`, that no scored group was trained on.
        fold: Compare on this fold's test rows alone; by default on those of every fold together.
        settings: The coverage of the bounds, and the fewest rows of a label.

    Raises:
        ValueError: a group has more than one row, a table has no score of a positive label, or as
            `compare_classifiers`.
        SplitViolation: a table's split does not meet `protocol`.
    """
    how = settings or DeLongSettings()
    one, two = Scored.pair(first, second, protocol, fold)
    if one.positive is None or first.score is None or second.score is None:
        raise ValueError("DeLong's test needs positive= and one score= column in both tables")
    repeated = int((numpy.bincount(one.group) > 1).sum())
    if repeated:
        raise ValueError(
            f"{repeated} of {one.groups} groups have more than one row, and DeLong's test takes rows as independent; "
            "use compare_classifiers, which draws whole groups"
        )
    areas = [scored.metrics()["auroc"] for scored in (one, two)]
    positive = one.truth == one.positive
    a, b = (area.value for area in areas)
    made = how.model_dump(mode="json")
    found = DeLong(
        protocol=protocol,
        evidence="checked" if one.evidence == two.evidence == "checked" else "declared",
        rows=len(one.rows),
        groups=one.groups,
        positives=int(positive.sum()),
        negatives=int((~positive).sum()),
        folds=max(one.folds, two.folds),
        fold=as_name(fold),
        first=a,
        second=b,
        value=None if a is None or b is None else a - b,
        settings=FrozenMapping(made),
        digest=value_digest(
            "senselab.evaluation.DeLong",
            {"tables": [first.digest, second.digest], "protocol": protocol, "fold": as_name(fold), "settings": made},
        ),
        versions=FrozenMapping(one.versions | two.versions),
        reason="; ".join(f"{at}: {s.reason}" for at, s in zip(("first", "second"), areas, strict=True) if s.reason)
        or None,
    )
    fewest = min(found.positives, found.negatives)
    if found.value is None:
        return found
    if fewest < how.min_each:
        return replace(
            found, reason=f"{fewest} rows of a label, below the minimum of {how.min_each} (the setting min_each)"
        )
    spread = covariances(first.score[one.rows, 0], second.score[two.rows, 0], positive)
    error = math.sqrt(max(0.0, float(spread[0, 0] + spread[1, 1] - 2 * spread[0, 1])))
    if error <= DEFAULTS["same_value"]:
        return replace(found, reason=NO_ERROR)
    reach = float(norm.ppf((1 + how.confidence) / 2)) * error
    return replace(
        found,
        first_variance=float(spread[0, 0]),
        second_variance=float(spread[1, 1]),
        covariance=float(spread[0, 1]),
        standard_error=error,
        low=found.value - reach,
        high=found.value + reach,
        z=found.value / error,
        p_value=float(2 * norm.sf(abs(found.value / error))),
    )
