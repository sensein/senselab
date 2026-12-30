"""`detection_report`: detected events against the true ones over a dataset, beside two predictions made blindly."""

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from importlib import resources
from importlib.metadata import version
from numbers import Integral
from typing import Annotated, Any, NamedTuple

import numpy
from pydantic import AfterValidator, Field
from senselab_core.kernel._base import Frozen, FrozenMapping, value_digest
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.config import load_yaml

from senselab.evaluation._codes import codes
from senselab.evaluation._confusion import confusion, matthews, per_label
from senselab.evaluation._output import bullets, data_frame, plain, text_table
from senselab.evaluation.classification import Score, _count, _defined, _shown, _undefined, _with_lifts
from senselab.evaluation.table import as_name, ordered
from senselab.metrics.tasks._detection import SETTINGS as DETECTION
from senselab.metrics.tasks.event_detection import matched_pairs
from senselab.metrics.tasks.interval_detection import SCORE, average_precision, matches

DEFAULTS: Mapping[str, Any] = load_yaml(
    resources.files("senselab").joinpath("evaluation/data/evaluation.yaml"), "evaluation.yaml"
)["detection"]
"""The packaged settings of `detection_report`, `evaluation/data/evaluation.yaml`."""

ANY = "__any__"
"""The name of any label at all in `DetectionReport.presence`."""


def _increasing(values: tuple[float, ...]) -> tuple[float, ...]:
    if not values or any(b <= a for a, b in zip(values, values[1:], strict=False)):
        raise ValueError(f"give at least one threshold, each above the one before, got {list(values)}")
    return values


Overlap = Annotated[float, Field(gt=0.0, le=1.0)]
"""An intersection over union that a match needs."""
Thresholds = Annotated[tuple[Overlap, ...], AfterValidator(_increasing)]
"""The overlaps an average precision is given at."""


class DetectionSettings(Frozen):
    """What a detection report rarely needs to change.

    An overlap is a temporal intersection over union: the time two events share, as a part of the time they cover
    together.

    Attributes:
        thresholds: The overlaps `map` is the mean over, increasing.
        iou: The overlap a match needs in the interval scores and in `confusion`.
        tolerance_ns: How far apart the middles of two events may be in the event scores. None: one time step of the
            recording's true events.
        shuffle_draws: How often the detections are shuffled.
        seed: The seed of the shuffled detections.
    """

    thresholds: Thresholds = tuple(DETECTION["tiou_thresholds"])
    iou: Overlap = DETECTION["default_tiou"]
    tolerance_ns: Annotated[int | None, Field(ge=0)] = None
    shuffle_draws: Annotated[int, Field(ge=1)] = DEFAULTS["shuffle_draws"]
    seed: Annotated[int, Field(ge=0)] = DEFAULTS["seed"]


@dataclass(frozen=True)
class DetectionScore(Score):
    """A score beside what two predictions made without looking at the recordings get.

    Attributes:
        value: The score, None when it is undefined.
        chance: The mean score of the detections moved to random places in their recordings, with random scores; None
            when that is undefined or a duration is missing.
        reason: Why `value` is None, else None.
        whole_recording: The score of one detection of every label with a true event over the whole of every
            recording; None as `chance`.
    """

    whole_recording: float | None = None


@dataclass(frozen=True)
class PresenceScore:
    """Which recordings a label is found in, and how often in each; a score is None when it is undefined.

    Attributes:
        prevalence: Share of the recordings with a true event.
        tp: Recordings with a true event and a detection.
        fp: Recordings with a detection alone.
        fn: Recordings with a true event alone.
        tn: Recordings with neither.
        precision: Share of the recordings with a detection that have a true event.
        recall: Share of the recordings with a true event that have a detection.
        f1: The harmonic mean of precision and recall; None without a true event.
        balanced_accuracy: The mean of `recall` and of the share of the other recordings that have no detection.
        mcc: The Matthews correlation; 0 when all recordings are alike in their true events or in their detections.
        count_n: Recordings with a true event, which the four errors in the number of events are over.
        count_mae: Mean distance of the number of detections from the number of true events.
        count_exact: Share with the right number.
        count_off1: Share with a number at most one off.
        count_bias: Mean of the number of detections less the number of true events.
        reason: Why a score is None, else None.
    """

    prevalence: float
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float | None
    recall: float | None
    f1: float | None
    balanced_accuracy: float | None
    mcc: float
    count_n: int
    count_mae: float | None
    count_exact: float | None
    count_off1: float | None
    count_bias: float | None
    reason: str | None = None


@dataclass(frozen=True)
class DetectionReport:
    """What `detection_report` found: print it, or take `to_dict()` or `to_frame(name)`.

    The scores by name in `metrics` and `any_label`: `map`, the mean of `map@0.3` and the others at each threshold;
    `interval_f1@0.5`, `interval_precision@0.5` and `interval_recall@0.5`, of matches by overlap; `event_f1`,
    `event_precision` and `event_recall`, of matches by the distance of the middles.

    Attributes:
        recordings: Recordings scored: those in `truth`, `predictions` or `durations`.
        groups: Groups the recordings are from, None when none were given.
        largest_group: Recordings of the group with the most, None when none were given.
        only_in_truth: Recordings of `truth` that `predictions` lacks: their true events count as missed.
        only_in_predictions: Recordings of `predictions` that `truth` lacks: their detections count as wrong.
        labels: The labels of the true events and the detections.
        true_events: How many true events there are.
        detections: How many detections there are.
        true_instants: True events without duration, which no detection matches by overlap.
        detected_instants: Detections without duration, which match no event by overlap.
        tolerance_ns: How far apart the middles of a match may be, the least and the most over the recordings with true
            events; None without any.
        metrics: Each score by name, where a match needs the same label.
        any_label: The same scores where a match may have another label.
        matches: The matches behind the interval and the event scores, by `interval`, `event`, `interval_any_label` and
            `event_any_label`.
        ap: The average precision of each label at each of the thresholds; None for a label without a true event.
        presence: Which recordings each label is found in and how often, and `__any__` for any label at all.
        confusion: A row of counts per true label and a last one for detections without a match, a column per detected
            label in the order of `labels` and a last one for true events without a match.
        settings: The settings used.
        versions: The version of each package that computed the values.
        digest: Identifies the inputs and the settings.
    """

    recordings: int
    groups: int | None
    largest_group: int | None
    only_in_truth: int
    only_in_predictions: int
    labels: tuple[str, ...]
    true_events: int
    detections: int
    true_instants: int
    detected_instants: int
    tolerance_ns: tuple[int, int] | None
    metrics: Mapping[str, DetectionScore]
    any_label: Mapping[str, DetectionScore]
    matches: Mapping[str, int]
    ap: Mapping[str, tuple[float | None, ...]]
    presence: Mapping[str, PresenceScore]
    confusion: tuple[tuple[int, ...], ...]
    settings: Mapping[str, Any]
    versions: Mapping[str, str]
    digest: str

    @property
    def notes(self) -> tuple[str, ...]:
        """What to know before reading the numbers."""
        return tuple(_notes(self))

    def to_dict(self) -> dict[str, Any]:
        """Return the report as plain JSON values, with its notes and each score's lifts."""
        found: dict[str, Any] = plain(self) | {"notes": list(self.notes)}
        for name, scores in (("metrics", self.metrics), ("any_label", self.any_label)):
            found[name] = {metric: _with_lifts(score) for metric, score in scores.items()}
        return found

    def to_frame(self, name: str) -> Any:  # noqa: ANN401 - a pandas data frame
        """Return the table `metrics`, `any_label`, `labels` (average precision and presence) or `confusion`.

        `confusion` has a row per true and detected label; None is an event without a match.

        Raises:
            ValueError: `name` is none of these.
            MissingExtra: pandas is not installed.
        """
        ap = [f"ap@{t}" for t in self.settings["thresholds"]]
        names = [*self.labels, None]
        tables = {
            which: (
                ("metric", "value", "chance", "whole_recording", "reason", "lift", "normalized_lift"),
                ({"metric": metric} | _with_lifts(score) for metric, score in scores.items()),
            )
            for which, scores in (("metrics", self.metrics), ("any_label", self.any_label))
        }
        labels = (
            {"label": label} | dict(zip(ap, self.ap.get(label, ()), strict=False)) | plain(score)
            for label, score in self.presence.items()
        )
        counts = (
            {"label": label, "detected": detected, "events": events}
            for label, row in zip(names, self.confusion, strict=True)
            for detected, events in zip(names, row, strict=True)
        )
        return data_frame(
            name,
            {
                **tables,
                "labels": (("label", *ap, *(f.name for f in fields(PresenceScore))), labels),
                "confusion": (("label", "detected", "events"), counts),
            },
        )

    def __str__(self) -> str:
        """Return the scores and the labels as text tables, then what is undefined and the notes."""
        columns = ("prevalence", "precision", "recall", "balanced_accuracy", "mcc", "count_mae", "count_bias")
        labels = [
            (label, _shown(_mean(self.ap.get(label, ()))), *(_shown(getattr(score, c)) for c in columns))
            for label, score in self.presence.items()
        ]
        of = "" if self.groups is None else f" of {_count(self.groups, 'group')}"
        alone = (("truth=", self.only_in_truth), ("predictions=", self.only_in_predictions))
        lacking = ", ".join(f"{n} only in {side}" for side, n in alone if n)
        named = [*self.metrics.items(), *((f"{name} (any label)", s) for name, s in self.any_label.items())]
        parts = [
            f"{_count(self.recordings, 'recording')}{of}{f' ({lacking})' if lacking else ''}, "
            f"{_count(self.true_events, 'true event')}, {_count(self.detections, 'detection')}",
            _score_table(self.metrics),
            "Each label, by recording: is it there, and how often\n" + text_table(("label", "ap", *columns), labels),
            "The same scores when a match may have another label\n" + _score_table(self.any_label),
            bullets("Undefined", _undefined([*named, *self.presence.items()])),
            bullets("Notes", self.notes),
        ]
        return "\n\n".join(part for part in parts if part)


def _score_table(scores: Mapping[str, DetectionScore]) -> str:
    rows = [(name, _shown(s.value), _shown(s.chance), _shown(s.whole_recording)) for name, s in scores.items()]
    return text_table(("metric", "value", "shuffled", "whole recording"), rows)


def _notes(report: DetectionReport) -> Iterator[str]:
    given = report.settings
    if any(score.chance is not None for score in report.metrics.values()):
        yield (
            "shuffled: what the same detections get at random places in their recordings, with random scores: what "
            f"their number, labels, and lengths alone give. The mean of {_count(given['shuffle_draws'], 'draw')} (seed "
            f"{given['seed']})."
        )
        yield (
            "whole recording: what marking everything gets: every label with a true event from start to end of every "
            "recording."
        )
    elif report.true_events:
        yield "Without durations= for every recording there is no score for shuffled detections or whole recordings."
    if report.tolerance_ns is not None:
        apart = " to ".join(f"{ns / 1e9:g}" for ns in sorted(set(report.tolerance_ns)))
        yield (
            f"The event scores match events whose middles are at most {apart} s apart, the interval scores events with "
            f"an overlap of at least {given['iou']}."
        )
    if report.true_instants or report.detected_instants:
        yield (
            f"{report.true_instants} of {_count(report.true_events, 'true event')} and {report.detected_instants} of "
            f"{_count(report.detections, 'detection')} have no duration: they match nothing by overlap, so they count "
            "as missed or wrong in map and the interval scores. The event scores can match them."
        )
    if report.only_in_truth:
        yield f"{_only(report.only_in_truth)} only in truth=: the true events there count as missed."
    if report.only_in_predictions:
        yield f"{_only(report.only_in_predictions)} only in predictions=: the detections there count as wrong."
    absent = sum(values[0] is None for values in report.ap.values()) if report.true_events else 0
    if absent and report.metrics["map"].value is not None:
        yield f"No true events of {absent} of {_count(len(report.labels), 'label')}: left out of map."
    if report.largest_group is None:
        yield "No confidence intervals: recordings of one person are not independent. groups= counts the people."
    elif report.largest_group > 1:
        yield (
            f"No confidence intervals: the largest group has {report.largest_group} recordings, which are not "
            "independent, so a value is less certain than the number of recordings suggests."
        )


def _only(recordings: int) -> str:
    return f"{_count(recordings, 'recording')} {'is' if recordings == 1 else 'are'}"


class _Events(NamedTuple):
    """The events of one recording, highest score first; a NaN is no score."""

    start: numpy.ndarray
    end: numpy.ndarray
    label: numpy.ndarray
    score: numpy.ndarray

    def of(self, label: str | None) -> "_Events":
        """Return the events of `label`, or all of them when it is None."""
        if label is None:
            return self
        keep = self.label == label
        return _Events(*(column[keep] for column in self))


Recordings = Mapping[str, _Events]


def detection_report(
    predictions: Mapping[str, Intervals],
    truth: Mapping[str, Intervals],
    *,
    durations: Mapping[str, int] | None = None,
    groups: Mapping[str, object] | None = None,
    settings: DetectionSettings | None = None,
) -> DetectionReport:
    """Return the scores of the detected events of a dataset against the true ones.

    `map` is the mean average precision: the detections of all recordings are ranked together by score, and each, from
    the highest, takes the true event of its recording and label it overlaps most, if none has taken it. The average
    precision of a label is the area under the interpolated precision-recall curve, and `map` the mean over the labels
    with a true event and over `settings.thresholds` (the ActivityNet and OpenTAD convention). Detections of equal
    score count as one step of the curve, so neither their order nor the names of the recordings matter;
    `metrics.interval_detection` ranks them in the order given, so its `ap` of one recording can differ.

    A recording's detections are an `Intervals` with a value column `score`, as `labels.membership` writes, and the
    outputs of a run go in as they are: `detection_report(results.outputs("labels"), truth)`. Segments of
    `video.localize_events` have a score only when joined by `signal.merge_windows` with `score="agreement"`. Without
    one `map` is undefined, and the other scores take the detections from the earliest on. `Events` are refused.

    Times are compared as they are, whatever clock they name, so both sides count from the start of the recording.
    Matching does not hold a table of all pairs: memory grows with the number of events, and with the pairs whose
    middles are within the tolerance. Time grows with detections times true events of each recording.

    ```python
    import numpy
    import senselab as sl
    from senselab_core.kernel.results import Intervals

    SECOND = 1_000_000_000


    def events(rows, scores=None):
        starts, ends, labels = zip(*rows)
        return Intervals(
            start_ns=numpy.array(starts) * SECOND,
            end_ns=numpy.array(ends) * SECOND,
            label=numpy.array(labels),
            clock_id="recording",
            time_step_ns=SECOND,
            value_names=("score",) if scores else (),
            value_units=("probability",) if scores else (),
            values=numpy.array(scores)[:, None] if scores else None,
        )


    truth = {"a": events([(10, 20, "clap"), (40, 50, "clap")]), "b": events([(0, 5, "wave")])}
    found = {"a": events([(11, 20, "clap"), (70, 80, "clap")], [0.9, 0.5]), "b": events([(1, 5, "wave")], [0.8])}
    print(sl.evaluation.detection_report(found, truth, durations={"a": 90 * SECOND, "b": 30 * SECOND}))
    ```

    Args:
        predictions: The detected events of each recording, by its id. One left out counts as without detections, and
            so its true events as missed; the report counts such recordings.
        truth: The true events of each recording. One left out counts as without events, and so its detections as wrong.
        durations: The length of each recording in ns, for the two predictions beside each score. A recording only
            here has neither true events nor detections, and counts in `presence`.
        groups: The person, or another group, of each recording, which the report counts.
        settings: The overlaps, the tolerance, and the shuffling; see `DetectionSettings`.

    Raises:
        TypeError: a value is not an `Intervals`, such as the fault of a recording that failed.
        ValueError: there is no recording; `predictions` and `truth` share none; a recording has no group; a duration
            is not a whole number of ns above 0, or a true event starts after it; a label is `__any__`; or some
            detections have a score and others have none.
    """
    settings = settings or DetectionSettings()
    found, true = _sides(predictions, truth, durations or {})
    recordings = list(true)
    labels = _labels(found, true)
    people = _group_sizes(groups, recordings)
    known = _Truth(true, _tolerances(truth, recordings, settings), (*settings.thresholds, settings.iou))
    apart = [known.tolerance[name] for name, events in true.items() if len(events.start)]
    blind = _blind(found, true, durations or {}, settings)
    metrics, own = _beside(known, found, blind, labels)
    any_label, pooled = _beside(known, found, blind, (None,))
    return DetectionReport(
        recordings=len(recordings),
        groups=len(people) or None,
        largest_group=max(people.values(), default=None),
        only_in_truth=len(set(truth) - set(predictions)),
        only_in_predictions=len(set(predictions) - set(truth)),
        labels=labels,
        true_events=own.true,
        detections=own.found,
        true_instants=_instants(true),
        detected_instants=_instants(found),
        tolerance_ns=(min(apart), max(apart)) if apart else None,
        metrics=FrozenMapping(metrics),
        any_label=FrozenMapping(any_label),
        matches=FrozenMapping(own.matches() | pooled.matches("_any_label")),
        ap=FrozenMapping(dict(zip(labels, own.ap, strict=True))),
        presence=FrozenMapping(_presence(found, true, labels)),
        confusion=_confused(found, true, labels, settings.iou),
        settings=FrozenMapping(settings.model_dump()),
        versions=FrozenMapping({"senselab": version("senselab"), "numpy": numpy.__version__}),
        digest=_digest(predictions, truth, durations, groups, settings),
    )


def _sides(
    predictions: Mapping[str, Intervals], truth: Mapping[str, Intervals], durations: Mapping[str, int]
) -> tuple[Recordings, Recordings]:
    """Return the detections and the true events of every recording by name, refusing what cannot be scored."""
    recordings = sorted({*predictions, *truth, *durations})
    if not recordings:
        raise ValueError("give at least one recording in truth=, predictions= or durations=")
    found, true = _read("predictions", predictions, recordings), _read("truth", truth, recordings)
    if predictions and truth and not set(predictions) & set(truth):
        raise ValueError(f"no recording is in both: {min(predictions)!r} in predictions= and {min(truth)!r} in truth=")
    _check_scores(found)
    _check_durations(durations, true)
    return found, true


def _read(what: str, given: Mapping[str, Intervals], recordings: Sequence[str]) -> Recordings:
    """Return the events of each of `recordings`, by score, then time and label; none for one `given` leaves out."""
    if not isinstance(given, Mapping):
        raise TypeError(f"{what}= is a {type(given).__name__}; give an Intervals for each recording, as a dict")
    other = {name: type(value).__name__ for name, value in given.items() if not isinstance(value, Intervals)}
    if other:
        name, kind = next(iter(other.items()))
        raise TypeError(
            f"{len(other)} values of {what}= are not Intervals, such as {name!r}, a {kind}; without a recording in "
            "predictions= its true events count as missed, so leave it out of both"
        )
    none = numpy.zeros(0, dtype=numpy.int64)
    found = dict.fromkeys(recordings, _Events(none, none, none.astype(str), none.astype(float)))
    for name, value in given.items():
        score = numpy.full(len(value.start_ns), numpy.nan)
        if value.values is not None and SCORE in value.value_names:
            score = value.values[:, value.value_names.index(SCORE)].astype(float)
        order = numpy.lexsort((value.label, value.end_ns, value.start_ns, -score))
        found[name] = _Events(*(column[order] for column in (value.start_ns, value.end_ns, value.label, score)))
    return found


def _check_scores(found: Recordings) -> None:
    score = numpy.concatenate([events.score for events in found.values()])
    without = int(numpy.isnan(score).sum())
    if 0 < without < len(score):
        raise ValueError(f"{without} of {len(score)} detections have no {SCORE!r}; give all a score, or none")


def _check_durations(durations: Mapping[str, int], true: Recordings) -> None:
    bad = sum(not isinstance(v, Integral) or isinstance(v, bool) or v <= 0 for v in durations.values())
    if bad:
        raise ValueError(f"{bad} durations are not whole numbers of ns above 0")
    late = sum(bool((true[name].start > value).any()) for name, value in durations.items())
    if late:
        raise ValueError(f"{late} recordings have a true event that starts after their duration; durations are in ns")


def _instants(side: Recordings) -> int:
    """Return how many events have no duration."""
    return sum(int((events.start == events.end).sum()) for events in side.values())


def _labels(found: Recordings, true: Recordings) -> tuple[str, ...]:
    labels = ordered({name for side in (found, true) for events in side.values() for name in events.label.tolist()})
    if ANY in labels:
        raise ValueError(f"the label {ANY!r} is the report's name for any label; rename it")
    return labels


def _tolerances(
    truth: Mapping[str, Intervals], recordings: Sequence[str], settings: DetectionSettings
) -> dict[str, int]:
    """Return how far apart the middles of a match may be in each recording; 0 where `truth` has no time step."""
    if settings.tolerance_ns is not None:
        return dict.fromkeys(recordings, settings.tolerance_ns)
    steps = {name: value.time_step_ns * DETECTION["event_tolerance_frames"] for name, value in truth.items()}
    return dict.fromkeys(recordings, 0) | steps


def _digest(
    predictions: Mapping[str, Intervals],
    truth: Mapping[str, Intervals],
    durations: Mapping[str, int] | None,
    groups: Mapping[str, object] | None,
    settings: DetectionSettings,
) -> str:
    return value_digest(
        "senselab.evaluation.DetectionReport",
        {
            "predictions": dict(predictions),
            "truth": dict(truth),
            "durations": {name: int(value) for name, value in (durations or {}).items()},
            "groups": {name: as_name(value) for name, value in (groups or {}).items()},
            "settings": settings.model_dump(mode="json"),
        },
    )


def _group_sizes(groups: Mapping[str, object] | None, recordings: Sequence[str]) -> Counter[str]:
    """Return how many of `recordings` each group has, empty without `groups`."""
    if groups is None:
        return Counter()
    names = [as_name(groups.get(recording)) for recording in recordings]
    if None in names:
        raise ValueError(f"{names.count(None)} of {len(names)} recordings have no group in groups=")
    return Counter(name for name in names if name is not None)


@dataclass(frozen=True)
class _Truth:
    """The true events, how far apart the middles of a match may be in each recording, and the overlaps to score at.

    The last of `overlaps` is that of the interval scores.
    """

    events: Recordings
    tolerance: Mapping[str, int]
    overlaps: tuple[float, ...]


@dataclass(frozen=True)
class _Tally:
    """The average precisions of each label and the matches of one set of detections."""

    ap: tuple[tuple[float | None, ...], ...]
    true: int
    found: int
    intervals: int
    events: int

    def matches(self, suffix: str = "") -> dict[str, int]:
        return {f"interval{suffix}": self.intervals, f"event{suffix}": self.events}


def _middles(events: _Events) -> numpy.ndarray:
    return numpy.sort((events.start + events.end) // 2)


def _tally(truth: _Truth, found: Recordings, labels: Sequence[str | None]) -> _Tally:
    """Match `found` with the true events, each of `labels` by itself; None matches every label with every other."""
    having: dict[str | None, list[str]] = {None: list(truth.events)}
    for recording, events in truth.events.items():
        for name in {*events.label.tolist(), *found[recording].label.tolist()}:
            having.setdefault(name, []).append(recording)
    ap, total = [], Counter[str]()
    for label in labels:
        hits, scores, true = [numpy.zeros((len(truth.overlaps), 0), dtype=bool)], [numpy.zeros(0)], 0
        for recording in having.get(label, ()):
            ref, hyp = truth.events[recording].of(label), found[recording].of(label)
            true += len(ref.start)
            hits.append(matches(ref.start, ref.end, hyp.start, hyp.end, truth.overlaps) >= 0)
            scores.append(hyp.score)
            total["events"] += matched_pairs(_middles(ref), _middles(hyp), truth.tolerance[recording])
        hit, score = numpy.concatenate(hits, axis=1), numpy.concatenate(scores)
        order = numpy.argsort(-score, kind="stable")
        defined = true and not numpy.isnan(score).any()
        ap.append(tuple(average_precision(h[order], true, score[order]) if defined else None for h in hit[:-1]))
        total.update(true=true, found=len(score), intervals=int(hit[-1].sum()))
    return _Tally(tuple(ap), total["true"], total["found"], total["intervals"], total["events"])


def _mean(values: Iterable[float | None]) -> float | None:
    """Return the mean of the defined `values`, None when there is none."""
    defined = [value for value in values if value is not None]
    return float(numpy.mean(defined)) if defined else None


def _values(tally: _Tally, truth: _Truth) -> dict[str, float | None]:
    """Return each score of `tally` by name."""
    at = {f"map@{t}": _mean(ap[i] for ap in tally.ap) for i, t in enumerate(truth.overlaps[:-1])}
    found = {"map": _mean(at.values())}
    for kind, hits, suffix in (("interval", tally.intervals, f"@{truth.overlaps[-1]}"), ("event", tally.events, "")):
        precision, recall, f1 = per_label(numpy.array([[hits, tally.true - hits, 0], [tally.found - hits, 0, 0]]))
        found |= {
            f"{kind}_{name}{suffix}": _defined(value[0])
            for name, value in (("f1", f1), ("precision", precision), ("recall", recall))
        }
    return found | at


def _beside(
    truth: _Truth, found: Recordings, blind: Sequence[Recordings], labels: Sequence[str | None]
) -> tuple[dict[str, DetectionScore], _Tally]:
    """Return each score of `found` beside those of `blind`, the shuffled detections and last the whole recordings."""
    tally = _tally(truth, found, labels)
    beside = [_values(_tally(truth, one, labels), truth) for one in blind]
    scores = {}
    for name, value in _values(tally, truth).items():
        reason = "no true events" if not tally.true else "no detections"
        if tally.true and name.startswith("map"):
            reason = f"the detections have no {SCORE!r}"
        scores[name] = DetectionScore(
            value=value,
            chance=_mean(one[name] for one in beside[:-1]),
            reason=reason if value is None else None,
            whole_recording=beside[-1][name] if beside else None,
        )
    return scores, tally


def _blind(
    found: Recordings, true: Recordings, durations: Mapping[str, int], settings: DetectionSettings
) -> list[Recordings]:
    """Return the shuffled detections of each draw and last those of whole recordings; none without all durations."""
    labels = sorted({name for events in true.values() for name in events.label.tolist()})
    if not labels or set(durations) != set(true):
        return []
    rng = numpy.random.default_rng(settings.seed)
    whole = {
        name: _Events(
            numpy.zeros(len(labels), dtype=numpy.int64),
            numpy.full(len(labels), durations[name], dtype=numpy.int64),
            numpy.array(labels),
            numpy.ones(len(labels)),
        )
        for name in true
    }
    draws = range(settings.shuffle_draws)
    return [*({n: _shuffled(events, durations[n], rng) for n, events in found.items()} for _ in draws), whole]


def _shuffled(events: _Events, duration: int, rng: numpy.random.Generator) -> _Events:
    """Return `events` at uniform random starts in a recording of `duration`, with random scores if they have any."""
    length = numpy.minimum(events.end - events.start, duration)
    start = rng.integers(0, duration - length, endpoint=True)
    score = numpy.where(numpy.isnan(events.score), numpy.nan, rng.random(len(start)))
    order = numpy.argsort(-score, kind="stable")
    return _Events(start[order], (start + length)[order], events.label[order], score[order])


def _presence(found: Recordings, true: Recordings, labels: Sequence[str]) -> dict[str, PresenceScore]:
    """Return which recordings each of `labels`, and `ANY`, is in and how often, by the measures of a classifier."""
    counts = [[Counter(events.label.tolist()) for events in side.values()] for side in (true, found)]
    for side in counts:
        for recording in side:
            recording[ANY] = recording.total()
    return {
        label: _present(*(numpy.array([recording[label] for recording in side]) for side in counts))
        for label in (*labels, ANY)
    }


def _present(true: numpy.ndarray, found: numpy.ndarray) -> PresenceScore:
    """Return the presence of one label from its number of true events and of detections in each recording."""
    matrix = confusion((true == 0).astype(numpy.int64), (found == 0).astype(numpy.int64), 2)
    precision, recall, f1 = per_label(matrix)
    off = (found - true)[true > 0]
    errors = (numpy.abs(off), off == 0, numpy.abs(off) <= 1, off)
    mae, exact, off1, bias = (float(numpy.mean(error)) if len(off) else None for error in errors)
    reasons = ["no true events"] * (not true.any()) + ["never detected"] * (not found.any())
    reasons += ["every recording has it"] * bool(true.all())
    return PresenceScore(
        prevalence=float(numpy.mean(true > 0)),
        tp=int(matrix[0, 0]),
        fp=int(matrix[1, 0]),
        fn=int(matrix[0, 1]),
        tn=int(matrix[1, 1]),
        precision=_defined(precision[0]),
        recall=_defined(recall[0]),
        f1=_defined(f1[0]),
        balanced_accuracy=_defined(recall[:2].mean()),
        mcc=matthews(matrix),
        count_n=len(off),
        count_mae=mae,
        count_exact=exact,
        count_off1=off1,
        count_bias=bias,
        reason=" and ".join(reasons) or None,
    )


def _confused(
    found: Recordings, true: Recordings, labels: Sequence[str], overlap: float
) -> tuple[tuple[int, ...], ...]:
    """Return the counts of true against detected label over matches of any label, the last of each for no match."""
    none = len(labels)
    counts = numpy.zeros((none + 1, none + 1), dtype=numpy.int64)
    for recording, ref in true.items():
        hyp = found[recording]
        taken = matches(ref.start, ref.end, hyp.start, hyp.end, (overlap,))[0]
        rows = numpy.append(codes(ref.label.tolist(), labels), none)
        numpy.add.at(counts, (rows[taken], codes(hyp.label.tolist(), labels)), 1)
        missed = numpy.delete(rows[:-1], taken[taken >= 0])
        numpy.add.at(counts, (missed, numpy.full(len(missed), none)), 1)
    return tuple(tuple(row) for row in counts.tolist())
