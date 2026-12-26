"""How well a classifier does on a table, against chance: label metrics, ranking metrics and a row per label."""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from importlib.metadata import version
from typing import Any, Literal

import numpy
from senselab_core.kernel._base import FrozenMapping

from senselab.evaluation._codes import codes
from senselab.evaluation._confusion import confusion, matthews, per_label
from senselab.evaluation.splits import Protocol, Splits, check_protocol
from senselab.evaluation.table import Table, ordered


@dataclass(frozen=True)
class Score:
    """A metric beside what a chance or trivial predictor scores.

    Attributes:
        value: The metric, NaN when it is undefined.
        chance: The value of a predictor that has learned nothing.
        reason: Why `value` is NaN, else empty.
    """

    value: float
    chance: float
    reason: str = ""

    @property
    def lift(self) -> float:
        """The value above chance."""
        return self.value - self.chance

    @property
    def normalized_lift(self) -> float:
        """The lift as a share of the room above chance, NaN when there is none."""
        return self.lift / (1 - self.chance) if self.chance < 1 else math.nan


@dataclass(frozen=True)
class LabelScore:
    """One label's counts and metrics; a metric is NaN when it is undefined.

    Attributes:
        examples: Rows with this true label.
        groups: Groups those rows are from.
        prevalence: Share of the rows with this true label.
        predicted: Share of the rows predicted as this label.
        precision: Share of those predictions that are right; NaN when there are none.
        recall: Share of the examples predicted right; NaN when there are none.
        f1: The harmonic mean of precision and recall; NaN without examples.
    """

    examples: int
    groups: int
    prevalence: float
    predicted: float
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class ClassificationReport:
    """What `classification_report` found; print it for a table, or take `to_dict()`.

    Attributes:
        protocol: The protocol the split is to meet.
        evidence: `checked` when the table's own split was found to meet it, `declared` when the table has none.
        rows: Rows scored.
        groups: Groups those rows are from.
        folds: Folds whose test rows are scored together; 0 when the table has none.
        without_prediction: Rows with no predicted label, each a miss.
        metrics: Each metric by name; `balanced_accuracy` first, the one to lead with.
        labels: Each label's scores, over every label of the table.
        confusion: A row of counts per true label, a column per label in the order of `labels` and a last one for no
            prediction; empty without predicted labels.
        positive: The positive label, if the table names one.
        table: The digest of the table.
        versions: The version of each package that computed the values.
    """

    protocol: Protocol
    evidence: Literal["checked", "declared"]
    rows: int
    groups: int
    folds: int
    without_prediction: int
    metrics: Mapping[str, Score]
    labels: Mapping[str, LabelScore]
    confusion: tuple[tuple[int, ...], ...]
    positive: str | None
    table: str
    versions: Mapping[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Return the report as plain JSON values, an undefined value as None and each metric with its lifts."""
        plain: dict[str, Any] = _plain(self)
        for name, score in self.metrics.items():
            plain["metrics"][name] |= {"lift": _plain(score.lift), "normalized_lift": _plain(score.normalized_lift)}
        return plain

    def __str__(self) -> str:
        """Return the report as two text tables, the metrics and the labels."""
        return "\n".join(_lines(self))


def _plain(value: object) -> Any:  # noqa: ANN401 - a JSON value
    if is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return None if isinstance(value, float) and math.isnan(value) else value


def _lines(report: ClassificationReport) -> Iterator[str]:
    folds = f" in {report.folds} folds" if report.folds else ""
    yield f"{report.protocol} ({report.evidence}): {report.rows} rows of {report.groups} groups{folds}"
    if report.without_prediction:
        yield f"{report.without_prediction} rows have no prediction and count as misses"
    yield ""
    yield from _aligned(
        ("metric", "value", "chance", "lift", ""),
        [(n, f"{s.value:.3f}", f"{s.chance:.3f}", f"{s.lift:+.3f}", s.reason) for n, s in report.metrics.items()],
    )
    yield ""
    names = [f.name for f in fields(LabelScore)]
    yield from _aligned(
        ("label", *names),
        [
            (label, *(f"{v:.3f}" if isinstance(v := getattr(score, name), float) else str(v) for name in names))
            for label, score in report.labels.items()
        ],
    )


def _aligned(head: Sequence[str], body: Sequence[Sequence[str]]) -> Iterator[str]:
    """Yield the rows with the first column flush left and the numbers flush right."""
    widths = [max(map(len, column)) for column in zip(head, *body, strict=True)]
    for row in (head, *body):
        cells = [row[0].ljust(widths[0]), *(cell.rjust(width) for cell, width in zip(row[1:], widths[1:], strict=True))]
        yield "  ".join(cells).rstrip()


def classification_report(table: Table, protocol: Protocol, *, fold: object = None) -> ClassificationReport:
    """Return the scores of the predictions in `table`, each beside what chance gives.

    With a `split` or `fold` column the test rows are scored, and only once the split is found to meet `protocol`.
    Without one every row is scored and the report says `declared`. Either way senselab sees only the table: it cannot
    know whether a model made elsewhere was trained on these groups. Folds are pooled as they are, so their models'
    scores must share a scale for `auroc` and `pr_auc`.

    Chance is an even guess over the labels present, for `accuracy` the commonest label, for `f1_positive` always
    answering the positive label, for `auroc` 0.5 and for `pr_auc` the prevalence. With a score column per label,
    `auroc` and `pr_auc` are means of each label against the rest.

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
        ValueError: `protocol` is not one of `Protocol`, the table has no such fold, or an item is tested in several
            folds and `fold` is not given.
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
    groups = numpy.array(codes(table.group, ordered(table.group)))[rows]
    return ClassificationReport(
        protocol=protocol,
        evidence="declared" if splits is None else "checked",
        rows=len(rows),
        groups=len(numpy.unique(groups)),
        folds=0 if splits is None else len(splits.folds) if fold is None else 1,
        without_prediction=0 if matrix is None else int(matrix[:, -1].sum()),
        metrics=FrozenMapping(metrics),
        labels=FrozenMapping(_label_scores(vocabulary, truth, groups, prevalence, matrix)),
        confusion=() if matrix is None else tuple(tuple(row) for row in matrix.tolist()),
        positive=table.positive,
        table=table.digest,
        versions=FrozenMapping(versions),
    )


def _matrix(table: Table, rows: numpy.ndarray, truth: numpy.ndarray, vocabulary: Sequence[str]) -> numpy.ndarray | None:
    if table.predicted is None:
        return None
    position: dict[str | None, int] = {name: i for i, name in enumerate([*vocabulary, None])}
    return confusion(truth, numpy.array([position[table.predicted[i]] for i in rows]), len(vocabulary))


def _label_metrics(matrix: numpy.ndarray | None, prevalence: numpy.ndarray, positive: int | None) -> dict[str, Score]:
    """Return the metrics of the predicted labels; without a `matrix` each is NaN."""
    even = 1 / int((prevalence > 0).sum())
    chance = {"balanced_accuracy": even, "macro_f1": even, "mcc": 0.0, "accuracy": float(prevalence.max())}
    if positive is not None:
        share = float(prevalence[positive])
        chance["f1_positive"] = 2 * share / (1 + share)
    if matrix is None:
        return {name: Score(math.nan, c, "the table has no predicted= column") for name, c in chance.items()}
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
        name: Score(value, chance[name], "no row has the positive label" if math.isnan(value) else "")
        for name, value in values.items()
    }


def _ranking_metrics(
    score: numpy.ndarray, truth: numpy.ndarray, labels: numpy.ndarray, prevalence: numpy.ndarray
) -> dict[str, Score]:
    """Return AUROC and average precision, each a mean over the columns whose label some rows have and some lack."""
    from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: PLC0415 - imported on use

    usable = [(column, label) for column, label in enumerate(labels) if 0 < prevalence[label] < 1]
    chance = float(numpy.mean([prevalence[label] for _, label in usable])) if usable else math.nan
    missing = int(numpy.isnan(score).any(axis=1).sum())
    reason = f"{missing} rows have no score" if missing else "" if usable else "every row has one label"
    if reason:
        return {"auroc": Score(math.nan, 0.5, reason), "pr_auc": Score(math.nan, chance, reason)}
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
            predicted=float(predicted[i]),
            precision=float(precision[i]),
            recall=float(recall[i]),
            f1=float(f1[i]),
        )
        for i, name in enumerate(vocabulary)
    }
