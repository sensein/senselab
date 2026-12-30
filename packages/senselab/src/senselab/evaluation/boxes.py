"""`box_report`: the boxes of a tool against labeled ones over a dataset, with average precision."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any, Literal, NamedTuple

import numpy
from pydantic import TypeAdapter
from senselab_core.kernel._base import FrozenMapping, value_digest
from senselab_core.kernel.results import Intervals
from senselab_worker.faults import ContentFault, UnsupportedInput

from senselab._api.call import ConfiguredTask
from senselab.evaluation._output import bullets, data_frame, plain, text_table
from senselab.evaluation.classification import _count, _shown
from senselab.evaluation.detection import Thresholds
from senselab.evaluation.resampling import DEFAULTS
from senselab.metrics.tasks import box_detection
from senselab.metrics.tasks.box_detection import BoxDetectionParams, Counts, Sides
from senselab.metrics.tasks.interval_detection import average_precision

Measured = Literal["recall", "precision", "f1", "false_per_frame"]
MEASURES: tuple[Measured, ...] = ("recall", "precision", "f1", "false_per_frame")
"""The measures of `metrics.box_detection` that a report has."""
_NO_SCORE = "the boxes have no score to rank them by: average precision needs a column `score`"


@dataclass(frozen=True)
class BoxReport:
    """What `box_report` found: print it, or take `to_dict()` or `to_frame()`.

    `found`, `false`, `ignored`, and `scores` are at the metric's own `min_overlap`.

    Attributes:
        recordings: Recordings scored, those of `truth`.
        without_labels: Recordings of `predictions` that `truth` lacks, which are left out.
        labeled_frames: Labeled frames, each tile of a picture being one.
        frames_not_looked_at: Those the tool did not look at.
        labeled_boxes: The labeled boxes that were to be found.
        found: Those that were.
        false: The tool's boxes that are not right.
        ignored: The tool's boxes that count nowhere.
        scores: `recall`, `precision`, `f1`, and `false_per_frame` of `metrics.box_detection`, over all recordings
            together; None for one over nothing.
        lowest_score: The lowest score of the tool's boxes that pass `min_score`; None without any.
        mean_ap: The mean of `ap`; None when that is.
        ap: The average precision at each of `settings["thresholds"]`; None without a labeled box or without scores.
        reached: The share of the labeled boxes found at each of these, where the precision-recall curve ends; None
            without a labeled box.
        reason: Why `ap` is None, else None.
        settings: The params of the metric without `measure`, and `thresholds`.
        versions: The version of each package that computed the values.
        digest: Identifies the inputs and the settings.
    """

    recordings: int
    without_labels: int
    labeled_frames: int
    frames_not_looked_at: int
    labeled_boxes: int
    found: int
    false: int
    ignored: int
    scores: Mapping[str, float | None]
    lowest_score: float | None
    mean_ap: float | None
    ap: tuple[float, ...] | None
    reached: tuple[float, ...] | None
    reason: str | None
    settings: Mapping[str, Any]
    versions: Mapping[str, str]
    digest: str

    @property
    def notes(self) -> tuple[str, ...]:
        """What to know before reading the numbers."""
        return tuple(_notes(self))

    def to_dict(self) -> dict[str, Any]:
        """Return the report as plain JSON values, with its notes."""
        found: dict[str, Any] = plain(self)
        return found | {"notes": list(self.notes)}

    def to_frame(self) -> Any:  # noqa: ANN401 - a pandas data frame
        """Return a row for each overlap, with `ap` and `reached`.

        Raises:
            MissingExtra: pandas is not installed.
        """
        columns = ("overlap", "ap", "reached")
        return data_frame("ap", {"ap": (columns, (dict(zip(columns, row, strict=True)) for row in _rows(self)))})

    def __str__(self) -> str:
        """Return the scores and the average precision at each overlap as text tables, then the notes."""
        scores = [("mean_ap", self.mean_ap), *self.scores.items()]
        parts = [
            f"{_count(self.recordings, 'recording')}, {_count(self.labeled_frames, 'labeled frame')}, labeled boxes: "
            f"{self.labeled_boxes}, found: {self.found}, false: {self.false}, ignored: {self.ignored}",
            text_table(("metric", "value"), [(name, _shown(value)) for name, value in scores]),
            text_table(("overlap", "ap", "reached"), [(f"{at:g}", _shown(a), _shown(r)) for at, a, r in _rows(self)]),
            bullets("Undefined", [f"mean_ap: {self.reason}"] if self.reason else []),
            bullets("Notes", self.notes),
        ]
        return "\n\n".join(part for part in parts if part)


def _rows(report: BoxReport) -> list[tuple[float, float | None, float | None]]:
    """Return each overlap with its average precision and the share found."""
    at = report.settings["thresholds"]
    nothing = (None,) * len(at)
    return list(zip(at, report.ap or nothing, report.reached or nothing, strict=True))


def _notes(report: BoxReport) -> Iterator[str]:
    if report.frames_not_looked_at:
        missed = report.settings["skipped"] == "missed"
        yield (
            f"The tool gave no row for {report.frames_not_looked_at} of "
            f"{_count(report.labeled_frames, 'labeled frame')}, which is read as not looked at: "
            + (
                "their boxes count as missed."
                if missed
                else 'they are left out. If it looked and found nothing, set `skipped="missed"`.'
            )
        )
    if report.without_labels:
        yield f"{_count(report.without_labels, 'recording')} of predictions= not in truth=: left out."
    if report.ap is not None and report.lowest_score is not None:
        yield (
            f"The lowest score of a box is {report.lowest_score:.3g}. A tool that leaves out boxes of a low score has "
            "a lower average precision: to compare tools, run each with its limit near 0."
        )


def box_report(
    predictions: Mapping[str, Intervals],
    truth: Mapping[str, Intervals],
    *,
    metric: ConfiguredTask | None = None,
    thresholds: Sequence[float] | None = None,
) -> BoxReport:
    """Return how well a tool's boxes fit the labeled ones of a dataset, with their average precision.

    Average precision (AP) is the precision of the tool's boxes averaged over the share of labeled boxes found, as the
    boxes are taken in from the highest score down. It is from 0 to 1, and higher is better, as are `recall`,
    `precision`, and `f1`; of `false_per_frame`, lower is better.

    `metrics.box_detection` says which boxes are right, are false, or count nowhere: a box on a frame that has no label
    counts nowhere, and so does one on a box marked in a column `ignore` of `truth`, such as a crowd.

    A labeled frame for which the tool gives no row is read as not looked at, and left out. A tool that writes no row
    where it finds nothing then scores too high: give it a row with a missing (NaN) box for such a frame, or a metric
    with `skipped="missed"`, which counts the boxes there as missed, as COCO does. Tools of senselab write such rows.

    For the average precision this is done at each of `thresholds`, and the boxes of all recordings are ranked together.
    The precision at a recall is the best one there or at any higher recall, and boxes of equal score are one step of
    the curve. COCO reads it at 101 places, which changes a value a little, and takes boxes of equal
    score one by one as they come, which changes it more the more boxes share a score.
    A tool without scores has no average precision: `ap` and `mean_ap` are None, and `reason` says why.

    All boxes are of one kind: call it for each, such as faces and bodies. To see tools side by side, with an interval
    for each score, give the same metric to `compare`, which has no average precision. The outputs of a run go in as
    they are: `box_report(results.outputs("faces"), labels)`.

    ```python
    import numpy
    import senselab as sl
    from senselab_core.kernel.results import Intervals

    SECOND = 1_000_000_000


    def boxes(rows, *more):  # the second, the left, top, width, and height of the box, and the values of `more`
        start = numpy.array([row[0] for row in rows]) * SECOND
        return Intervals(
            start_ns=start,
            end_ns=start + 1,
            label=["camera"] * len(rows), clock_id="recording", time_step_ns=1,
            value_names=("x", "y", "width", "height", *more),
            value_units=("px",) * 4 + ("1",) * len(more),
            values=numpy.array([row[1:] for row in rows], dtype=float),
        )


    labels = {"home": boxes([(0, 100, 80, 60, 70), (1, 104, 80, 60, 70)]), "clinic": boxes([(0, 300, 90, 50, 60)])}
    found = {
        "home": boxes([(0, 102, 78, 60, 72, 0.9), (1, 500, 10, 40, 40, 0.4)], "score"),
        "clinic": boxes([(0, 301, 92, 48, 60, 0.8)], "score"),
    }
    print(sl.evaluation.box_report(found, labels))
    ```

    Args:
        predictions: The tool's boxes in each recording, by its id, with a `score` for the average precision.
        truth: The labeled boxes in each recording.
        metric: `sl.metrics.BoxDetection(...)` with the settings of what counts, as for `compare`. Its `measure` is not
            used. None: the packaged settings.
        thresholds: The overlaps to give the average precision at, increasing. None: 0.5 to 0.95 by 0.05, as COCO.

    Raises:
        TypeError: `metric` is not `metrics.box_detection`, or a value is no `Intervals`, such as a recording's fault.
        ValueError: there is no recording; `predictions` lacks one of `truth`; one cannot be scored; some have scores
            and others have none; the tool looked at no labeled frame; or `thresholds` are not increasing overlaps.
    """
    params = _params(metric)
    at = _overlaps(thresholds)
    sides = _sides(predictions, truth, params)
    total = Counts(*map(sum, zip(*(box_detection.counted(one, params) for one in sides.values()), strict=True)))
    if not total.frames:
        raise ValueError(f"the tool looked at none of the {_count(total.skipped, 'labeled frame')}")
    curve = _curve(sides, params, at, total.labeled)
    settings = params.model_dump(mode="json", exclude={"measure"}) | {"thresholds": list(at)}
    return BoxReport(
        recordings=len(sides),
        without_labels=len(set(predictions) - set(truth)),
        labeled_frames=total.seen + total.skipped,
        frames_not_looked_at=total.skipped,
        labeled_boxes=total.labeled,
        found=total.found,
        false=total.false,
        ignored=total.ignored,
        scores=FrozenMapping({name: _score(total, params, name) for name in MEASURES}),
        lowest_score=curve.lowest_score,
        mean_ap=None if curve.ap is None else float(numpy.mean(curve.ap)),
        ap=curve.ap,
        reached=curve.reached,
        reason=curve.reason,
        settings=FrozenMapping(settings),
        versions=FrozenMapping({"senselab": version("senselab"), "numpy": numpy.__version__}),
        digest=value_digest(
            "senselab.evaluation.BoxReport",
            {"predictions": {name: predictions[name] for name in truth}, "truth": dict(truth), "settings": settings},
        ),
    )


class _Curve(NamedTuple):
    """The fields of a `BoxReport` that come from the ranked boxes."""

    lowest_score: float | None
    ap: tuple[float, ...] | None
    reached: tuple[float, ...] | None
    reason: str | None


def _curve(sides: Mapping[str, Sides], params: BoxDetectionParams, at: Sequence[float], labeled: int) -> _Curve:
    """Return what the boxes ranked by score give at each overlap of `at`."""
    scores = _scores(sides)
    lowest = None if scores is None else min((float(s[sides[k].given].min()) for k, s in scores.items()), default=None)
    ranked = [_ranked(sides, scores, params, overlap) for overlap in at]
    reason = "no labeled box" if not labeled else _NO_SCORE if scores is None else None
    ap = None if reason else tuple(average_precision(one.right, labeled, one.score) for one in ranked)
    reached = tuple(int(one.right.sum()) / labeled for one in ranked) if labeled else None
    return _Curve(lowest, ap, reached, reason)


def _overlaps(thresholds: Sequence[float] | None) -> tuple[float, ...]:
    """Return `thresholds`, or the packaged ones, checked."""
    given = DEFAULTS["boxes"]["thresholds"] if thresholds is None else thresholds
    return TypeAdapter(Thresholds).validate_python(tuple(given))


def _params(metric: ConfiguredTask | None) -> BoxDetectionParams:
    """Return the settings of what counts."""
    if metric is None:
        return BoxDetectionParams(measure="f1")
    if not isinstance(metric, ConfiguredTask) or not isinstance(metric.params, BoxDetectionParams):
        raise TypeError("metric= takes sl.metrics.BoxDetection(...), the task metrics.box_detection")
    return metric.params


def _sides(
    predictions: Mapping[str, Intervals], truth: Mapping[str, Intervals], params: BoxDetectionParams
) -> dict[str, Sides]:
    """Return the two sides of each recording of `truth`."""
    if not truth:
        raise ValueError("there is no recording in truth=")
    if lacking := [name for name in truth if name not in predictions]:
        raise ValueError(
            f"predictions= lacks {_count(len(lacking), 'recording')} of truth=, such as {lacking[0]!r}: leave it "
            "out of both, or give a row without a box for each frame the tool looked at"
        )
    found = {}
    for name, reference in truth.items():
        for given in (reference, predictions[name]):
            if not isinstance(given, Intervals):
                raise TypeError(f"the recording {name!r} has a {type(given).__name__} in place of Intervals")
        try:
            found[name] = box_detection.read_sides({"reference": reference, "hypothesis": predictions[name]}, params)
        except (ContentFault, UnsupportedInput) as error:
            raise ValueError(f"the recording {name!r} cannot be scored: {error}") from error
    return found


def _scores(sides: Mapping[str, Sides]) -> dict[str, numpy.ndarray] | None:
    """Return the score of each row of the recordings with a box that counts; None when these have no scores."""
    given = {name: one.scores() for name, one in sides.items() if one.given.any()}
    held = {name: score for name, score in given.items() if score is not None}
    if held and len(held) < len(given):
        bare = next(name for name in given if name not in held)
        raise ValueError(f"the boxes of {bare!r} have no score, and those of other recordings have one")
    return held if held or not given else None


class _Ranked(NamedTuple):
    """Whether each box that is right or false is right, and its score, the highest first."""

    right: numpy.ndarray
    score: numpy.ndarray


def _ranked(
    sides: Mapping[str, Sides], scores: Mapping[str, numpy.ndarray] | None, params: BoxDetectionParams, overlap: float
) -> _Ranked:
    """Return the boxes of all recordings, judged at `overlap`."""
    right, score = [numpy.zeros(0, dtype=bool)], [numpy.zeros(0)]
    for name, one in sides.items():
        for frame in box_detection.judged(one, params, overlap):
            counts = ~frame.nowhere
            right.append(frame.right[counts])
            score.append(numpy.zeros(counts.sum()) if scores is None else scores[name][frame.rows[counts]])
    rights, given = numpy.concatenate(right), numpy.concatenate(score)
    order = numpy.argsort(-given, kind="stable")
    return _Ranked(rights[order], given[order])


def _score(total: Counts, params: BoxDetectionParams, name: Measured) -> float | None:
    """Return the measure `name` of `total`, None for one over nothing."""
    metric = box_detection.metric(total, params.model_copy(update={"measure": name}))
    return metric.value if metric.denominator else None
