"""How well a classifier does on a table, against chance and against another one, with intervals over whole groups."""

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import cached_property
from importlib.metadata import version
from typing import Any, Literal

import numpy
from senselab_core.kernel._base import FrozenMapping, value_digest

from senselab.evaluation._codes import codes, group_codes
from senselab.evaluation._confusion import confusion, matthews, per_label
from senselab.evaluation._output import bullets, data_frame, p_text, plain, text_table
from senselab.evaluation._ranking import placements, weighted_metrics
from senselab.evaluation.resampling import (
    DEFAULTS,
    Interval,
    Resampling,
    bounds,
    group_draws,
    rare_failures,
    refusal,
    worst_coverage,
)
from senselab.evaluation.splits import Protocol, Splits, check_protocol
from senselab.evaluation.table import Table, as_name, ordered

NO_PREDICTED = "the table has no predicted= column"
NO_SCORE = "the table has no score= column"
FOLDS_SHARE = (
    "The models of the folds share training groups, so their predictions are not independent. The intervals take no "
    "account of that and can be too narrow."
)


@dataclass(frozen=True)
class Score:
    """A metric beside what a chance or trivial predictor scores, and its interval over whole groups.

    Attributes:
        value: The metric, None when it is undefined.
        chance: The value of a predictor that has learned nothing, None when that is undefined too.
        reason: Why `value` or its interval is None, else None.
        low: The lower bound of the interval, None without one.
        high: The upper bound.
    """

    value: float | None
    chance: float | None
    reason: str | None = None
    low: float | None = None
    high: float | None = None

    @property
    def lift(self) -> float | None:
        """The value above chance, None when either is undefined."""
        return None if self.value is None or self.chance is None else self.value - self.chance

    @property
    def normalized_lift(self) -> float | None:
        """The lift as a share of the room above chance, None when there is none."""
        if self.lift is None or self.chance is None or self.chance >= 1:
            return None
        return self.lift / (1 - self.chance)


@dataclass(frozen=True)
class LabelScore:
    """One label's counts and metrics; a metric is None when it is undefined.

    Attributes:
        examples: Rows with this true label.
        groups: Groups those rows are from.
        prevalence: Share of the rows with this true label.
        predicted: Share of the rows predicted as this label.
        precision: Share of those predictions that are right; None when there are none.
        recall: Share of the examples predicted right; None when there are none.
        f1: The harmonic mean of precision and recall; None without examples.
        reason: Why a metric is None, else None.
    """

    examples: int
    groups: int
    prevalence: float
    predicted: float | None
    precision: float | None
    recall: float | None
    f1: float | None
    reason: str | None = None


@dataclass(frozen=True)
class ClassificationReport:
    """What `classification_report` found: print it, or take `to_dict()` or `to_frame(name)`.

    Attributes:
        protocol: The protocol the split is to meet.
        evidence: `checked` when the table's own split was found to meet it, `declared` when the table has none.
        rows: Rows scored.
        groups: Groups those rows are from.
        largest_group: Rows of the group with the most.
        folds: Folds whose test rows are scored together; 0 when the table has none.
        fold: The fold scored, when one was asked for.
        without_prediction: Rows with no predicted label, each a miss.
        metrics: Each metric by name; `balanced_accuracy` first, the one to lead with.
        labels: Each label's scores, over every label of the table.
        confusion: A row of counts per true label, a column per label in the order of `labels` and a last one for no
            prediction; empty without predicted labels.
        positive: The positive label, if the table names one.
        settings: How the intervals were made, the seed and the number of draws among it (`Resampling`).
        digest: Identifies the table, the protocol, the fold and the settings.
        versions: The version of each package that computed the values.
    """

    protocol: Protocol
    evidence: Literal["checked", "declared"]
    rows: int
    groups: int
    largest_group: int
    folds: int
    fold: str | None
    without_prediction: int
    metrics: Mapping[str, Score]
    labels: Mapping[str, LabelScore]
    confusion: tuple[tuple[int, ...], ...]
    positive: str | None
    settings: Mapping[str, object]
    digest: str
    versions: Mapping[str, str]

    @property
    def notes(self) -> tuple[str, ...]:
        """What to know before reading the numbers."""
        return tuple(_notes(self))

    def to_dict(self) -> dict[str, Any]:
        """Return the report as plain JSON values, with its notes and each metric's lifts."""
        found: dict[str, Any] = plain(self) | {"notes": list(self.notes)}
        found["metrics"] = {name: _with_lifts(score) for name, score in self.metrics.items()}
        return found

    def to_frame(self, name: str) -> Any:  # noqa: ANN401 - a pandas data frame
        """Return the table `metrics`, `labels` or `confusion` as a data frame.

        `confusion` has a row per true and predicted label; `predicted` is None for the rows without a prediction.

        Raises:
            ValueError: `name` is none of these.
            MissingExtra: pandas is not installed.
        """
        answers = [*self.labels, None]
        counts = zip(self.labels, self.confusion, strict=True) if self.confusion else ()
        return data_frame(
            name,
            {
                "metrics": (
                    ("metric", "value", "chance", "reason", "low", "high", "lift", "normalized_lift"),
                    ({"metric": metric} | _with_lifts(score) for metric, score in self.metrics.items()),
                ),
                "labels": (
                    ("label", *(f.name for f in fields(LabelScore))),
                    ({"label": label} | plain(score) for label, score in self.labels.items()),
                ),
                "confusion": (
                    ("label", "predicted", "rows"),
                    (
                        {"label": label, "predicted": answer, "rows": rows}
                        for label, row in counts
                        for answer, rows in zip(answers, row, strict=True)
                    ),
                ),
            },
        )

    def __str__(self) -> str:
        """Return the metrics and the labels as text tables, then what is undefined and the notes."""
        columns = [f.name for f in fields(LabelScore) if f.name != "reason"]
        metrics = [
            (n, _shown(s.value), _bounds(s.low, s.high), _shown(s.chance), _shown(s.lift, "+.3f"))
            for n, s in self.metrics.items()
        ]
        labels = [(n, *(_shown(getattr(s, column)) for column in columns)) for n, s in self.labels.items()]
        parts = [
            _heading(self),
            text_table(("metric", "value", "interval", "chance", "lift"), metrics),
            text_table(("label", *columns), labels),
            bullets("Undefined", _undefined([*self.metrics.items(), *self.labels.items()])),
            bullets("No interval", _without_interval(self.metrics)),
            bullets("Notes", self.notes),
        ]
        return "\n\n".join(part for part in parts if part)


def _with_lifts(score: Score) -> dict[str, Any]:
    found: dict[str, Any] = plain(score)
    return found | {"lift": score.lift, "normalized_lift": score.normalized_lift}


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _shown(value: float | None, style: str = ".3f") -> str:
    return "-" if value is None else format(value, style) if isinstance(value, float) else str(value)


def _heading(found: "ClassificationReport | ClassifierComparison") -> str:
    where = f" in fold {found.fold}" if found.fold else f" in {_count(found.folds, 'fold')}" if found.folds else ""
    return f"{found.protocol} ({found.evidence}): {_count(found.rows, 'row')} of {_count(found.groups, 'group')}{where}"


def _bounds(low: float | None, high: float | None, style: str = ".3f") -> str:
    return "-" if low is None else f"{_shown(low, style)} to {_shown(high, style)}"


def _undefined(scores: Sequence[tuple[str, Any]]) -> list[str]:
    """Return a line per `reason` of the `scores` with a value that is None, with the names it is given for."""
    return [
        f"{', '.join(names)}: {reason}"
        for reason, names in _by_reason((n, s) for n, s in scores if getattr(s, "value", None) is None).items()
    ]


def _without_interval(scores: Mapping[str, "Score | Difference"]) -> list[str]:
    """Return a line per reason of the values without an interval, without names when it is that of all of them."""
    valued = [(name, score) for name, score in scores.items() if score.value is not None]
    return [
        reason if len(names) == len(valued) else f"{', '.join(names)}: {reason}"
        for reason, names in _by_reason(valued).items()
    ]


def _by_reason(scores: Iterable[tuple[str, Any]]) -> dict[str, list[str]]:
    named: dict[str, list[str]] = {}
    for name, score in scores:
        if score.reason:
            named.setdefault(score.reason, []).append(name)
    return named


def _notes(report: ClassificationReport) -> Iterator[str]:
    ranks = "auroc" in report.metrics and report.metrics["auroc"].value is not None
    if report.evidence == "declared":
        yield "Nothing was checked: the table has no split= or fold= column, so every row is scored."
    if "f1_positive" in report.metrics:
        yield f"The chance of f1_positive is that of always answering {report.positive!r}."
    if report.without_prediction:
        ranked = " but auroc and pr_auc, which read its score" if ranks else ""
        yield (
            f"No prediction for {report.without_prediction} of {_count(report.rows, 'row')}: a miss in every metric"
            f"{ranked}. Leaving an answer out can score better than a wrong one."
        )
    absent = sum(score.examples == 0 for score in report.labels.values())
    if absent:
        labels = _count(len(report.labels), "label")
        yield f"No scored examples of {absent} of {labels}: left out of the means and of their chance."
    if len(report.labels) - absent == 1:
        yield "Every scored row has one label, so no metric can be above chance."
    if ranks and report.folds > 1:
        yield ranked_together(report.folds)
    yield f"The largest group has {report.largest_group} of {_count(report.rows, 'row')}."
    yield _label_groups_note({name: score.groups for name, score in report.labels.items() if score.examples})
    yield from _interval_notes(report.metrics, report.groups, report.folds)


def ranked_together(folds: int) -> str:
    """Return the note on AUROC and PR-AUC over the scores of several folds."""
    return (
        f"The scores of all {folds} folds are ranked together: folds with scores on different scales lower auroc and "
        "pr_auc."
    )


def _label_groups_note(groups: Mapping[str, int]) -> str:
    listed = ", ".join(f"{name} {count}" for name, count in groups.items())
    return f"Groups with rows of each label: {listed}. One with rows of two labels counts for both."


def _interval_notes(scores: Mapping[str, "Score | Difference"], groups: int, folds: int) -> Iterator[str]:
    """Return what an interval covers and how far such intervals held, when there is one."""
    if all(score.low is None for score in scores.values()):
        return
    yield (
        "The intervals are for the chance in which groups were tested, with the predictions as they are. They leave "
        "out how a model would change if it were trained again."
    )
    if folds > 1:
        yield FOLDS_SHARE
    yield f"Measured for error rates, not for these metrics: {rare_failures()}"
    if groups < DEFAULTS["min_groups"]:
        near, held = worst_coverage(groups)
        yield f"With {near} groups, 95 % intervals of an error rate held the true value {held:.0%} of the time or more."


def classification_report(
    table: Table, protocol: Protocol, *, fold: object = None, intervals: Resampling | None = None
) -> ClassificationReport:
    """Return the scores of the predictions in `table`, each beside what chance gives.

    There is no interval with fewer than 60 groups (people), or fewer than 40 with rows of the rarest label, as it
    would be too narrow; the metrics are given all the same. Both limits are settings of `Resampling`. Even with 40 or
    more of each label a 95 % interval can miss the true value in about 9 % of cases rather than 5 %, most often for
    `auroc`, then for `balanced_accuracy` and `pr_auc`. That holds up to a true AUROC of 0.97; at 0.99 it was about
    15 %, and nearer to 1 it was not measured and is likely more.

    With a `split` or `fold` column the test rows are scored, and only once the split is found to meet `protocol`.
    Without one every row is scored and the report says `declared`. Either way senselab sees only the table: it cannot
    know whether a model made elsewhere was trained on these groups. Folds are pooled as they are, so their models'
    scores must share a scale for `auroc` and `pr_auc`.

    Chance is what guessing at the labels' prevalence gives (for `balanced_accuracy` and `macro_f1`, one over the
    number of labels with scored rows), for `accuracy` the commonest label, for `f1_positive` always answering the
    positive label, for `auroc` 0.5 and for `pr_auc` the prevalence. `mcc` is 0 when every row or every prediction has
    one label. With a score column per label, `auroc` and `pr_auc` are means of each label against the rest.

    A label with no scored examples is left out of every mean and of its chance. A row without a prediction is a miss,
    except in `auroc` and `pr_auc`, which read its score; leaving an answer out can score better than a wrong one.
    Rows weigh the same, whatever group they are from.

    An interval is for the chance in which groups (people) were tested: whole groups are drawn again and the metric is
    computed from their predictions as they are. It does not cover training the model again. With several folds the
    models share training groups, so their predictions are not independent, and the interval can be too narrow. A
    draw that lacks one of the labels counts as having no value.

    ```python
    table = sl.evaluation.Table.of(
        data, item="clip", group="speaker", label="hoarse", predicted="answer", score="p", positive="yes", split="part"
    )
    print(sl.evaluation.classification_report(table, "unseen_group"))
    ```

    Args:
        table: The rows, from `Table.of`.
        protocol: What the scores claim: `unseen_group`, that no scored group was trained on.
        fold: Score this fold's test rows alone; by default those of every fold together.
        intervals: How the intervals are made: the fewest groups one is given for, the draws, the seed.

    Raises:
        ValueError: `protocol` is not one of `Protocol`, `fold` is a missing value or not in the table, or an item is
            tested in several folds and `fold` is not given.
        SplitViolation: the table's split does not meet `protocol`.
    """
    how = intervals or Resampling()
    scored = Scored.of(table, protocol, fold)
    metrics = scored.metrics()
    reasons = {
        name: refusal(own, how, scored.label_groups)
        for name, own in scored.own().items()
        if metrics[name].value is not None
    }
    drawn = _drawn([scored], how) if None in reasons.values() else [{}]
    for name, reason in reasons.items():
        found = Interval(None, None, reason) if reason else bounds(drawn[0][name], how)
        metrics[name] = replace(metrics[name], low=found.low, high=found.high, reason=found.reason)
    settings = how.model_dump(mode="json")
    return ClassificationReport(
        protocol=protocol,
        evidence=scored.evidence,
        rows=len(scored.rows),
        groups=scored.groups,
        largest_group=scored.largest_group,
        folds=scored.folds,
        fold=as_name(fold),
        without_prediction=scored.without_prediction,
        metrics=FrozenMapping(metrics),
        labels=FrozenMapping(
            _label_scores(scored.vocabulary, scored.truth, scored.group, scored.prevalence, scored.matrix)
        ),
        confusion=() if scored.matrix is None else tuple(tuple(row) for row in scored.matrix.tolist()),
        positive=table.positive,
        settings=FrozenMapping(settings),
        digest=value_digest(
            "senselab.evaluation.ClassificationReport",
            {
                "table": table.digest,
                "protocol": protocol,
                "fold": as_name(fold),
                "settings": settings,
            },
        ),
        versions=FrozenMapping(scored.versions),
    )


@dataclass(frozen=True)
class Difference:
    """A metric of two classifiers on the same rows, and the first's minus the second's.

    Attributes:
        first: The first classifier's value, None when it is undefined.
        second: The second's.
        value: The first minus the second, None when either is undefined.
        low: The lower bound of the interval of the difference, None without one.
        high: The upper bound.
        p_value: The two-sided p-value of no difference, from the draws of the interval; None without one. It is not
            adjusted for the number of metrics or of comparisons.
        reason: Why the difference or its interval is None, else None.
    """

    first: float | None
    second: float | None
    value: float | None
    low: float | None = None
    high: float | None = None
    p_value: float | None = None
    reason: str | None = None


@dataclass(frozen=True)
class ClassifierComparison:
    """What `compare_classifiers` found: print it, or take `to_dict()` or `to_frame("metrics")`.

    Attributes:
        protocol: The protocol both tables' splits are to meet.
        evidence: `checked` when both tables have a split and it was found to meet the protocol, else `declared`.
        rows: Rows scored.
        groups: Groups those rows are from.
        largest_group: Rows of the group with the most.
        folds: Folds whose test rows are scored together, those of the table with more; 0 without folds.
        fold: The fold scored, when one was asked for.
        label_groups: The groups with rows of each label; one with rows of two labels counts for both.
        without_prediction: Rows the first and the second classifier gave no label for, each a miss.
        metrics: Each metric's difference by name.
        positive: The positive label, if the tables name one.
        settings: How the intervals and p-values were made, the seed and the number of draws among it (`Resampling`).
        digest: Identifies the tables, the protocol, the fold and the settings.
        versions: The version of each package that computed the values.
    """

    protocol: Protocol
    evidence: Literal["checked", "declared"]
    rows: int
    groups: int
    largest_group: int
    folds: int
    fold: str | None
    label_groups: Mapping[str, int]
    without_prediction: tuple[int, int]
    metrics: Mapping[str, Difference]
    positive: str | None
    settings: Mapping[str, object]
    digest: str
    versions: Mapping[str, str]

    @property
    def notes(self) -> tuple[str, ...]:
        """What to know before reading the numbers."""
        declared = "At least one table has no split= or fold= column, so its split was not checked."
        first, second = self.without_prediction
        ranks = "auroc" in self.metrics and self.metrics["auroc"].value is not None
        ranked = " but auroc and pr_auc" if "auroc" in self.metrics else ""
        missed = f"Rows without a prediction, a miss in every metric{ranked}: first {first}, second {second}."
        return (
            *([declared] if self.evidence == "declared" else []),
            *([missed] if first or second else []),
            *([ranked_together(self.folds)] if ranks and self.folds > 1 else []),
            f"The largest group has {self.largest_group} of {_count(self.rows, 'row')}.",
            _label_groups_note(self.label_groups),
            *_interval_notes(self.metrics, self.groups, self.folds),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the comparison as plain JSON values, with its notes."""
        found: dict[str, Any] = plain(self)
        return found | {"notes": list(self.notes)}

    def to_frame(self, name: str) -> Any:  # noqa: ANN401 - a pandas data frame
        """Return the table `metrics` as a data frame.

        Raises:
            ValueError: `name` is another one.
            MissingExtra: pandas is not installed.
        """
        columns = ("metric", *(f.name for f in fields(Difference)))
        return data_frame(
            name, {"metrics": (columns, ({"metric": n} | plain(found) for n, found in self.metrics.items()))}
        )

    def __str__(self) -> str:
        """Return the metrics as a text table, then what is undefined and the notes."""
        rows = [
            (n, _shown(d.first), _shown(d.second), _shown(d.value, "+.3f"), _bounds(d.low, d.high, "+.3f"))
            + (p_text(d.p_value),)
            for n, d in self.metrics.items()
        ]
        parts = [
            _heading(self),
            text_table(("metric", "first", "second", "difference", "interval", "p"), rows),
            bullets("Undefined", _undefined([*self.metrics.items()])),
            bullets("No interval", _without_interval(self.metrics)),
            bullets("Notes", self.notes),
        ]
        return "\n\n".join(part for part in parts if part)


def compare_classifiers(
    first: Table, second: Table, protocol: Protocol, *, fold: object = None, intervals: Resampling | None = None
) -> ClassifierComparison:
    """Return each metric of two classifiers on the same test rows, the first's minus the second's.

    There is no interval and no p-value with fewer than 60 groups (people), or fewer than 40 with rows of the rarest
    label, as it would be too narrow; the metrics are given all the same. Both limits are settings of `Resampling`.
    Even with 40 or more of each label a 95 % interval can miss the true difference in about 7 % of cases rather than
    5 %. That holds up to a true AUROC of 0.97; at 0.99 it was about 9 %, and nearer to 1 it was not measured and is
    likely more.

    The interval and the p-value of a difference draw whole groups (people), the same ones for both classifiers. They
    are for the chance in which groups were tested, with the predictions as they are, and do not cover training the
    models again. With several folds the models share training groups, so their predictions are not independent, and
    the interval can be too narrow and the p-value too small. The p-value is twice the smaller share of
    draws on either side of 0, with 1 added to the draws counted and to all of them, so it is never 0. It is not
    adjusted for the number of metrics or of comparisons.

    The tables are matched by item, in any order of rows. The metrics are those of `classification_report`.

    ```python
    names = {"item": "clip", "group": "speaker", "label": "hoarse", "split": "part"}
    old, new = (sl.evaluation.Table.of(data, **names, predicted=column) for column in ("old", "new"))
    print(sl.evaluation.compare_classifiers(new, old, "unseen_group"))
    ```

    Args:
        first: The rows of one classifier, from `Table.of`.
        second: Those of the other, for the same items.
        protocol: What the scores claim: `unseen_group`, that no scored group was trained on.
        fold: Compare on this fold's test rows alone; by default on those of every fold together.
        intervals: How the intervals and p-values are made: the fewest groups one is given for, the draws, the seed.

    Raises:
        ValueError: the test rows differ in their items, groups or true labels, or the tables in their positive label;
            the message has the counts. Also as `classification_report`.
        SplitViolation: a table's split does not meet `protocol`.
    """
    how = intervals or Resampling()
    one, two = Scored.pair(first, second, protocol, fold)
    pair, owns = (one.metrics(), two.metrics()), (one.own(), two.own())
    found: dict[str, Difference] = {}
    for name in dict.fromkeys([*pair[0], *pair[1]]):
        a, b = (metrics.get(name, Score(None, None, NO_SCORE)) for metrics in pair)
        if a.value is None or b.value is None:
            why = "; ".join(f"{at}: {score.reason}" for at, score in (("first", a), ("second", b)) if score.reason)
            found[name] = Difference(a.value, b.value, None, reason=why)
        else:
            reason = refusal(owns[0][name] - owns[1][name], how, one.label_groups)
            found[name] = Difference(a.value, b.value, a.value - b.value, reason=reason)
    if any(d.value is not None and d.reason is None for d in found.values()):
        drawn = _drawn([one, two], how)
        for name, d in found.items():
            if d.value is not None and d.reason is None:
                found[name] = replace(d, **vars(bounds(drawn[0][name] - drawn[1][name], how)))
    settings = how.model_dump(mode="json")
    return ClassifierComparison(
        protocol=protocol,
        evidence="checked" if one.evidence == two.evidence == "checked" else "declared",
        rows=len(one.rows),
        groups=one.groups,
        largest_group=one.largest_group,
        folds=max(one.folds, two.folds),
        fold=as_name(fold),
        label_groups=FrozenMapping(one.label_groups),
        without_prediction=(one.without_prediction, two.without_prediction),
        metrics=FrozenMapping(found),
        positive=first.positive,
        settings=FrozenMapping(settings),
        digest=value_digest(
            "senselab.evaluation.ClassifierComparison",
            {
                "tables": [first.digest, second.digest],
                "protocol": protocol,
                "fold": as_name(fold),
                "settings": settings,
            },
        ),
        versions=FrozenMapping(one.versions | two.versions),
    )


@dataclass(frozen=True)
class Scored:
    """The rows of a table that are scored, their labels as positions in `vocabulary` and their groups as numbers."""

    table: Table
    rows: numpy.ndarray
    vocabulary: tuple[str, ...]
    truth: numpy.ndarray
    group: numpy.ndarray
    groups: int
    evidence: Literal["checked", "declared"]
    folds: int

    @classmethod
    def of(cls, table: Table, protocol: Protocol, fold: object, like: "Scored | None" = None) -> "Scored":
        """Return the test rows of `table`, or all without a split; with `like`, in the order of its items.

        Raises:
            ValueError, SplitViolation: as `classification_report`, and when the rows do not hold what `like` does.
        """
        check_protocol(protocol)
        splits = None if table.split is None and table.fold is None else Splits.from_table(table, protocol)
        if splits is None and fold is not None:
            raise ValueError("fold= needs a table with a fold column")
        rows = numpy.arange(len(table)) if splits is None else splits.rows("test", fold)
        repeated = len(rows) - len({table.item[i] for i in rows})
        if repeated:
            raise ValueError(f"{repeated} test rows repeat an item of another fold; score one with fold=")
        if like is not None:
            rows = _aligned(table, rows, like)
        vocabulary = ordered([*table.label, *(p for p in table.predicted or () if p is not None), *table.score_labels])
        group, groups = group_codes([table.group[i] for i in rows])
        return cls(
            table=table,
            rows=rows,
            vocabulary=vocabulary,
            truth=codes(table.label, vocabulary)[rows],
            group=group,
            groups=groups,
            evidence="declared" if splits is None else "checked",
            folds=0 if splits is None else len(splits.folds) if fold is None else 1,
        )

    @classmethod
    def pair(cls, first: Table, second: Table, protocol: Protocol, fold: object) -> "tuple[Scored, Scored]":
        """Return the scored rows of both tables, in the order of the first's items.

        Raises:
            ValueError, SplitViolation: as `of`, and when the tables have different positive labels.
        """
        if first.positive != second.positive:
            raise ValueError("the tables have different positive labels; give both the same positive=")
        one = cls.of(first, protocol, fold)
        return one, cls.of(second, protocol, fold, like=one)

    @cached_property
    def prevalence(self) -> numpy.ndarray:
        """The share of the rows with each label."""
        return numpy.bincount(self.truth, minlength=len(self.vocabulary)) / len(self.rows)

    @cached_property
    def predicted(self) -> numpy.ndarray | None:
        """The position of each row's predicted label, that after the last for none; None without the column."""
        if self.table.predicted is None:
            return None
        return codes([self.table.predicted[i] for i in self.rows], [*self.vocabulary, None])

    @cached_property
    def matrix(self) -> numpy.ndarray | None:
        """The counts by true and predicted label."""
        return None if self.predicted is None else confusion(self.truth, self.predicted, len(self.vocabulary))

    @property
    def without_prediction(self) -> int:
        """The rows with no predicted label, 0 without the column."""
        return 0 if self.matrix is None else int(self.matrix[:, -1].sum())

    @cached_property
    def label_groups(self) -> dict[str, int]:
        """The groups with rows of each label that has rows; a group with rows of two labels counts for both."""
        held = numpy.unique(numpy.column_stack([self.truth, self.group]), axis=0)[:, 0]
        return {
            self.vocabulary[at]: int(count) for at, count in zip(*numpy.unique(held, return_counts=True), strict=True)
        }

    @property
    def largest_group(self) -> int:
        """The rows of the group with the most."""
        return int(numpy.bincount(self.group).max())

    @property
    def positive(self) -> int | None:
        """The position of the positive label."""
        return None if self.table.positive is None else self.vocabulary.index(self.table.positive)

    @property
    def versions(self) -> dict[str, str]:
        """The versions of what computed the values."""
        ranked = {} if self.table.score is None else {"scikit-learn": version("scikit-learn")}
        return {"senselab": version("senselab"), "numpy": numpy.__version__} | ranked

    def metrics(self) -> dict[str, Score]:
        """Return each metric of all the rows, without intervals."""
        found = _label_metrics(self.matrix, self.prevalence, self.positive)
        if self.table.score is None:
            return found
        labels = codes(self.table.score_labels, self.vocabulary)
        return found | _ranking_metrics(self.table.score[self.rows], self.truth, labels, self.prevalence)

    def _ranked(self) -> list[tuple[numpy.ndarray, numpy.ndarray]]:
        """Return the scores and the positive rows of each label some rows have and some lack; none with a gap."""
        if self.table.score is None or numpy.isnan(self.table.score[self.rows]).any():
            return []
        scores = self.table.score[self.rows].T
        labels = codes(self.table.score_labels, self.vocabulary)
        return [(s, self.truth == at) for s, at in zip(scores, labels, strict=True) if 0 < self.prevalence[at] < 1]

    def own(self) -> dict[str, numpy.ndarray]:
        """Return what each group adds to each metric, `(groups, labels)`: how wrong its rows of each label are.

        For the label metrics that is the share of them not predicted right; for the ranking metrics the mean share of
        the other labels' rows that they are ranked on the wrong side of. It is 0 for a label the group has no row of.
        """
        found: dict[str, numpy.ndarray] = {}
        if self.predicted is not None:
            wrong = self._by_group(self.predicted != self.truth)
            found = dict.fromkeys(_label_metrics(self.matrix, self.prevalence, self.positive), wrong)
        ranked = self._ranked()
        if ranked:
            placed = self._by_group(1 - numpy.mean([placements(score, side) for score, side in ranked], axis=0))
            found |= {"auroc": placed, "pr_auc": placed}
        return found

    def _by_group(self, values: numpy.ndarray) -> numpy.ndarray:
        """Return the mean of `values` over each group's rows of each label, 0 without one."""
        labels = len(self.vocabulary)
        at, cells = self.group * labels + self.truth, self.groups * labels
        sums, rows = numpy.bincount(at, weights=values, minlength=cells), numpy.bincount(at, minlength=cells)
        return (sums / numpy.maximum(rows, 1)).reshape(self.groups, labels)

    def drawn(self, times: numpy.ndarray) -> dict[str, numpy.ndarray]:
        """Return each metric when each group is there as often as a row of `times`, `(draws, groups)`, says.

        It is NaN where it is undefined and where the rows drawn lack a label that the rows have.
        """
        labels = len(self.vocabulary)
        by_label = numpy.bincount(self.group * labels + self.truth, minlength=self.groups * labels)
        held = times @ by_label.reshape(self.groups, labels).astype(float)
        there = held > 0
        lacking = (there.sum(axis=1) < (self.prevalence > 0).sum()) | (there.sum(axis=1) == 1)
        found: dict[str, numpy.ndarray] = {}
        if self.predicted is not None:
            cells = labels * (labels + 1)
            at = (self.group * labels + self.truth) * (labels + 1) + self.predicted
            counts = numpy.bincount(at, minlength=self.groups * cells).reshape(self.groups, cells).astype(float)
            each = [
                _label_metrics(matrix, matrix.sum(axis=1) / matrix.sum(), self.positive)
                for matrix in (times @ counts).reshape(-1, labels, labels + 1)
            ]
            found = {n: numpy.array([m[n].value for m in each], dtype=float) for n in each[0]}
        ranked = self._ranked()
        if ranked:
            weights = times[:, self.group]
            both = numpy.array([weighted_metrics(score, side, weights) for score, side in ranked])
            found |= dict(zip(("auroc", "pr_auc"), both.mean(axis=0), strict=True))
        return {name: numpy.where(lacking, numpy.nan, values) for name, values in found.items()}


def _aligned(table: Table, rows: numpy.ndarray, like: Scored) -> numpy.ndarray:
    """Return `rows` of `table` in the order of the items of `like`.

    Raises:
        ValueError: the items, their groups or their true labels are not the same; the message has the counts.
    """
    at = {table.item[i]: i for i in rows}
    other = {like.table.item[i]: i for i in like.rows}
    both = [(i, at[item]) for item, i in other.items() if item in at]
    counts = (
        (len(at.keys() ^ other.keys()), "items in only one"),
        (sum(like.table.group[i] != table.group[j] for i, j in both), "items with another group"),
        (sum(like.table.label[i] != table.label[j] for i, j in both), "items with another true label"),
    )
    said = ", ".join(f"{what}: {count}" for count, what in counts if count)
    if said:
        raise ValueError(f"the two tables do not hold the same test rows: {said}")
    return numpy.array([j for _, j in both])


def _drawn(scored: Sequence[Scored], how: Resampling) -> list[dict[str, numpy.ndarray]]:
    """Return the metrics of each of `scored` in every draw of groups, the same draws for all."""
    groups = scored[0].groups
    blocks: list[list[dict[str, numpy.ndarray]]] = [[] for _ in scored]
    for block in group_draws(groups, how, DEFAULTS["block_cells"] * groups // len(scored[0].rows)):
        apart = block + groups * numpy.arange(len(block))[:, None]
        times = numpy.bincount(apart.ravel(), minlength=block.size).reshape(block.shape).astype(float)
        for held, one in zip(blocks, scored, strict=True):
            held.append(one.drawn(times))
    return [{name: numpy.concatenate([b[name] for b in held]) for name in held[0]} for held in blocks]


def _defined(value: float) -> float | None:
    return None if math.isnan(value) else float(value)


def _why_undefined(examples: int, predicted: int | None) -> str | None:
    """Return why a label with this many examples and predictions has an undefined metric, None when it has none."""
    if predicted is None:
        return NO_PREDICTED
    reasons = ["no scored examples"] * (examples == 0) + ["never predicted"] * (predicted == 0)
    return " and ".join(reasons) or None


def _label_metrics(matrix: numpy.ndarray | None, prevalence: numpy.ndarray, positive: int | None) -> dict[str, Score]:
    """Return the metrics of the predicted labels; without a `matrix` each is None."""
    even = 1 / int((prevalence > 0).sum())
    chance = {"balanced_accuracy": even, "macro_f1": even, "mcc": 0.0, "accuracy": float(prevalence.max())}
    if positive is not None:
        share = float(prevalence[positive])
        chance["f1_positive"] = 2 * share / (1 + share)
    if matrix is None:
        return {name: Score(None, c, NO_PREDICTED) for name, c in chance.items()}
    _, recall, f1 = per_label(matrix)
    values = {
        "balanced_accuracy": float(numpy.nanmean(recall)),
        "macro_f1": float(numpy.nanmean(f1)),
        "mcc": matthews(matrix),
        "accuracy": float(numpy.trace(matrix) / matrix.sum()),
    }
    if positive is not None:
        values["f1_positive"] = float(f1[positive])
    return {
        name: Score(defined, chance[name], "no row has the positive label" if defined is None else None)
        for name, defined in ((name, _defined(value)) for name, value in values.items())
    }


def _ranking_metrics(
    score: numpy.ndarray, truth: numpy.ndarray, labels: numpy.ndarray, prevalence: numpy.ndarray
) -> dict[str, Score]:
    """Return AUROC and average precision, each a mean over the columns whose label some rows have and some lack."""
    from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: PLC0415 - imported on use

    usable = [(column, label) for column, label in enumerate(labels) if 0 < prevalence[label] < 1]
    chance = float(numpy.mean([prevalence[label] for _, label in usable])) if usable else None
    missing = int(numpy.isnan(score).any(axis=1).sum())
    if missing or not usable:
        reason = f"no score for {_count(missing, 'row')}" if missing else "every row has one label"
        return {"auroc": Score(None, 0.5, reason), "pr_auc": Score(None, chance, reason)}
    found = {"auroc": (roc_auc_score, 0.5), "pr_auc": (average_precision_score, chance)}
    return {
        name: Score(float(numpy.mean([metric(truth == label, score[:, c]) for c, label in usable])), floor)
        for name, (metric, floor) in found.items()
    }


def _label_scores(
    vocabulary: Sequence[str],
    truth: numpy.ndarray,
    groups: numpy.ndarray,
    prevalence: numpy.ndarray,
    matrix: numpy.ndarray | None,
) -> dict[str, LabelScore]:
    undefined = numpy.full(len(vocabulary), numpy.nan)
    precision, recall, f1 = (undefined,) * 3 if matrix is None else per_label(matrix)
    predicted = undefined if matrix is None else matrix[:, :-1].sum(axis=0) / len(truth)
    examples = numpy.bincount(truth, minlength=len(vocabulary))
    held = numpy.unique(numpy.column_stack([truth, groups]), axis=0)
    people = numpy.bincount(held[:, 0], minlength=len(vocabulary))
    return {
        name: LabelScore(
            examples=int(examples[i]),
            groups=int(people[i]),
            prevalence=float(prevalence[i]),
            predicted=_defined(predicted[i]),
            precision=_defined(precision[i]),
            recall=_defined(recall[i]),
            f1=_defined(f1[i]),
            reason=_why_undefined(int(examples[i]), None if matrix is None else int(matrix[:, i].sum())),
        )
        for i, name in enumerate(vocabulary)
    }
