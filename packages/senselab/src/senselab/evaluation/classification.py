"""How well a classifier does on a table, against chance: label metrics, ranking metrics and a row per label."""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from importlib.metadata import version
from typing import Any, Literal

import numpy
from senselab_core.kernel._base import FrozenMapping, value_digest

from senselab.evaluation._codes import codes, group_codes
from senselab.evaluation._confusion import confusion, matthews, per_label
from senselab.evaluation._output import bullets, data_frame, plain, text_table
from senselab.evaluation.splits import Protocol, Splits, check_protocol
from senselab.evaluation.table import Table, as_name, ordered

NO_PREDICTED = "the table has no predicted= column"


@dataclass(frozen=True)
class Score:
    """A metric beside what a chance or trivial predictor scores.

    Attributes:
        value: The metric, None when it is undefined.
        chance: The value of a predictor that has learned nothing, None when that is undefined too.
        reason: Why `value` is None, else None.
    """

    value: float | None
    chance: float | None
    reason: str | None = None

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
        digest: Identifies the table, the protocol and the fold.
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
                    ("metric", "value", "chance", "reason", "lift", "normalized_lift"),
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
        where = f" in fold {self.fold}" if self.fold else f" in {_count(self.folds, 'fold')}" if self.folds else ""
        what = f"{self.protocol} ({self.evidence}): {_count(self.rows, 'row')} of {_count(self.groups, 'group')}{where}"
        columns = [f.name for f in fields(LabelScore) if f.name != "reason"]
        metrics = [(n, _shown(s.value), _shown(s.chance), _shown(s.lift, "+.3f")) for n, s in self.metrics.items()]
        labels = [(n, *(_shown(getattr(s, column)) for column in columns)) for n, s in self.labels.items()]
        parts = [
            what,
            text_table(("metric", "value", "chance", "lift"), metrics),
            text_table(("label", *columns), labels),
            bullets("Undefined", _undefined([*self.metrics.items(), *self.labels.items()])),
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


def _undefined(scores: Sequence[tuple[str, Score | LabelScore]]) -> list[str]:
    """Return a line per reason, with the names it is given for."""
    named: dict[str, list[str]] = {}
    for name, score in scores:
        if score.reason:
            named.setdefault(score.reason, []).append(name)
    return [f"{', '.join(names)}: {reason}" for reason, names in named.items()]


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
        yield (
            f"The scores of all {report.folds} folds are ranked together: folds with scores on different scales lower "
            "auroc and pr_auc."
        )
    yield f"The largest group has {report.largest_group} of {_count(report.rows, 'row')}."
    if report.largest_group > 1:
        yield "No intervals yet: rows of a group are not independent, so a value is less certain than its rows suggest."


def classification_report(table: Table, protocol: Protocol, *, fold: object = None) -> ClassificationReport:
    """Return the scores of the predictions in `table`, each beside what chance gives.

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

    Raises:
        ValueError: `protocol` is not one of `Protocol`, `fold` is a missing value or not in the table, or an item is
            tested in several folds and `fold` is not given.
        SplitViolation: the table's split does not meet `protocol`.
    """
    check_protocol(protocol)
    splits = None if table.split is None and table.fold is None else Splits.from_table(table, protocol)
    if splits is None and fold is not None:
        raise ValueError("fold= needs a table with a fold column")
    rows = numpy.arange(len(table)) if splits is None else splits.rows("test", fold)
    items = {table.item[i] for i in rows}
    if len(items) != len(rows):
        raise ValueError(f"{len(rows) - len(items)} test rows repeat an item of another fold; score one with fold=")
    vocabulary = ordered([*table.label, *(p for p in table.predicted or () if p is not None), *table.score_labels])
    truth = codes(table.label, vocabulary)[rows]
    prevalence = numpy.bincount(truth, minlength=len(vocabulary)) / len(rows)
    matrix = _matrix(table, rows, truth, vocabulary)
    metrics = _label_metrics(matrix, prevalence, None if table.positive is None else vocabulary.index(table.positive))
    versions = {"senselab": version("senselab"), "numpy": numpy.__version__}
    if table.score is not None:
        metrics |= _ranking_metrics(table.score[rows], truth, codes(table.score_labels, vocabulary), prevalence)
        versions["scikit-learn"] = version("scikit-learn")
    groups = group_codes(table.group)[0][rows]
    name = as_name(fold)
    return ClassificationReport(
        protocol=protocol,
        evidence="declared" if splits is None else "checked",
        rows=len(rows),
        groups=len(numpy.unique(groups)),
        largest_group=int(numpy.bincount(groups).max()),
        folds=0 if splits is None else len(splits.folds) if name is None else 1,
        fold=name,
        without_prediction=0 if matrix is None else int(matrix[:, -1].sum()),
        metrics=FrozenMapping(metrics),
        labels=FrozenMapping(_label_scores(vocabulary, truth, groups, prevalence, matrix)),
        confusion=() if matrix is None else tuple(tuple(row) for row in matrix.tolist()),
        positive=table.positive,
        digest=value_digest(
            "senselab.evaluation.ClassificationReport", {"table": table.digest, "protocol": protocol, "fold": name}
        ),
        versions=FrozenMapping(versions),
    )


def _defined(value: float) -> float | None:
    return None if math.isnan(value) else float(value)


def _why_undefined(examples: int, predicted: int | None) -> str | None:
    """Return why a label with this many examples and predictions has an undefined metric, None when it has none."""
    if predicted is None:
        return NO_PREDICTED
    reasons = ["no scored examples"] * (examples == 0) + ["never predicted"] * (predicted == 0)
    return " and ".join(reasons) or None


def _matrix(table: Table, rows: numpy.ndarray, truth: numpy.ndarray, vocabulary: Sequence[str]) -> numpy.ndarray | None:
    if table.predicted is None:
        return None
    position: dict[str | None, int] = {name: i for i, name in enumerate([*vocabulary, None])}
    return confusion(truth, numpy.array([position[table.predicted[i]] for i in rows]), len(vocabulary))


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
