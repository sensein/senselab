"""The calibration, params and arithmetic of `metrics.asr_accuracy_estimate`.

`estimated_wer` is predicted from how much two recognisers disagree and how confident the first is, through a linear
map fitted on recordings with references. It is not a measured error rate.
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any, Literal

import numpy
from pydantic import Field, field_validator
from senselab_core.kernel.absent import UNFITTED, Absent
from senselab_core.kernel.declare import DeclaredParams, TaskParams
from senselab_core.kernel.results import AccuracyBasis, AccuracyEstimate, Intervals, RecognizerMatch, Transcript
from senselab_core.kernel.time import Span
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault

from senselab.metrics.tasks._edits import edit_distance
from senselab.untimed import UNTIMED

CALIBRATION_FILE = "metrics/data/asr_accuracy.yaml"

MEASURES: tuple[tuple[str, str], ...] = (
    ("n_primary_words", "words"),
    ("n_secondary_words", "words"),
    ("inter_system_wer", "ratio"),
    ("inter_system_disagreement", "ratio"),
    ("mean_confidence", "probability"),
    ("min_confidence", "probability"),
    ("low_confidence_fraction", "ratio"),
)
"""The name and unit of each column measured on the two transcripts."""
ESTIMATES: tuple[tuple[str, str], ...] = (
    ("estimated_wer", "ratio"),
    ("estimated_wer_low", "ratio"),
    ("estimated_wer_high", "ratio"),
)
"""The name and unit of each column the calibration predicts."""

UNTIMED_STEP_NS = 1  # invariant: the smallest step, for a primary without times

_MARKER = re.compile(r"[\[<][^\]>]*[\]>]")
_PUNCTUATION = re.compile(r"[^\w\s']")


def tokens(text: str, fillers: frozenset[str] = frozenset()) -> list[str]:
    """Return the words of `text` as the calibration was fitted on them, without `fillers`.

    `[...]` and `<...>` markers go with their contents, letters are lowercased, and punctuation but the apostrophe
    separates words. Numbers and spellings stay as written.
    """
    return [w for w in _PUNCTUATION.sub(" ", _MARKER.sub(" ", text).lower()).split() if w not in fillers]


class ConfidenceFree(DeclaredParams):
    """A linear map from disagreement to error rate, and the `residual_quantile` its interval is scaled by."""

    intercept: float = Field(allow_inf_nan=False)
    disagreement: float = Field(allow_inf_nan=False)
    residual_quantile: float = Field(ge=0, allow_inf_nan=False)


class WithConfidence(ConfidenceFree):
    """The map with a term in one minus the mean word confidence."""

    one_minus_confidence: float = Field(allow_inf_nan=False)


class Recognizer(DeclaredParams):
    """What wrote a transcript: a `model`, its `revision` and the `runtime` that ran it, as far as they decide words."""

    model: str = Field(min_length=1, description="The model's hub id.")
    revision: str | None = Field(default=None, min_length=1, description="Its commit; None when it is not known.")
    runtime: str = Field(
        min_length=1, description="The backend, versions and settings it ran under: device, dtype, chunk length."
    )


class AccuracyCalibration(DeclaredParams):
    """A fitted map from two recognisers' disagreement and the first's word confidences to its word error rate.

    `primary` and `secondary` are the recognisers it was fitted on, `filler_words` the normalised words
    the fit left out of both transcripts, `interval_coverage` the nominal coverage of the interval.
    """

    name: str = Field(min_length=1)
    version: int = Field(ge=1)
    primary: Recognizer
    secondary: Recognizer
    filler_words: tuple[str, ...]
    low_confidence_threshold: float = Field(ge=0, le=1)
    with_confidence: WithConfidence
    confidence_free: ConfidenceFree
    interval_coverage: float = Field(gt=0, lt=1)

    @field_validator("filler_words")
    @classmethod
    def _are_normalised(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        bad = [w for w in value if tokens(w) != [w]]
        if bad:
            raise ValueError(f"filler words {bad} are not single normalised words, so none would ever match")
        return value

    @property
    def id(self) -> str:
        """The calibration's `name@version`."""
        return f"{self.name}@{self.version}"


@cache
def packaged_calibration() -> AccuracyCalibration:
    """Return the packaged calibration, `metrics/data/asr_accuracy.yaml`."""
    raw = load_yaml(resources.files("senselab").joinpath(CALIBRATION_FILE), "asr_accuracy.yaml")
    return AccuracyCalibration.model_validate(raw)


class AsrAccuracyParams(TaskParams):
    """Params of the estimate: its `resolution`, the `calibration`, and which recognisers wrote the transcripts."""

    resolution: Literal["recording", "spans"] = Field(
        default="recording",
        description="Estimate over the whole recording (output `recording`) or within each of `spans` (`by_span`).",
    )
    calibration: AccuracyCalibration = Field(
        default_factory=packaged_calibration,
        description="The fitted map the estimate comes from. Omitted, the packaged one, fitted on AMI meetings.",
    )
    primary_recognizer: Recognizer | None = Field(
        default=None,
        description="What wrote `primary`. The estimate is given only when it and `secondary_recognizer` equal the "
        "calibration's `primary` and `secondary` in every field; undeclared, it is withheld.",
    )
    secondary_recognizer: Recognizer | None = Field(default=None, description="What wrote `secondary`, likewise.")


@dataclass(frozen=True)
class _Word:
    """A word's normalised `tokens`, its `confidence` and twice its midpoint in ns, None without a time."""

    tokens: list[str]
    confidence: float | None
    twice_mid: int | None


def _words(transcript: Transcript, fillers: frozenset[str]) -> list[_Word]:
    """Return the words of `transcript` in order; a segment that divides into none is one untimed, unscored entry."""
    found = []
    for segment in transcript.segments:
        for node in segment.children or (segment,):
            timed = node.span if segment.children else None
            found.append(
                _Word(
                    tokens(node.text, fillers),
                    node.confidence if segment.children else None,
                    None if timed is None else timed.start_ns + timed.end_ns,
                )
            )
    return found


def predict(
    calibration: AccuracyCalibration, disagreement: float, mean_confidence: float | None, n_words: int
) -> tuple[float, float, float]:
    """Return the estimated error rate over `n_words` words and its interval's ends, none below 0."""
    fitted = calibration.confidence_free if mean_confidence is None else calibration.with_confidence
    estimate = fitted.intercept + fitted.disagreement * disagreement
    if mean_confidence is not None:
        estimate += calibration.with_confidence.one_minus_confidence * (1.0 - mean_confidence)
    half = fitted.residual_quantile / math.sqrt(n_words)
    estimate = max(0.0, estimate)
    return estimate, max(0.0, estimate - half), estimate + half


def _measured(primary: Sequence[_Word], secondary: Sequence[_Word], low_threshold: float) -> list[float]:
    """Return the value of each of `MEASURES` over these words, NaN for one that is undefined."""
    first, second = ([t for w in words for t in w.tokens] for words in (primary, secondary))
    scores = [w.confidence for w in primary if w.tokens and w.confidence is not None]
    edits = edit_distance(first, second)
    longer = max(len(first), len(second))
    return [
        len(first),
        len(second),
        edits / len(second) if second else math.nan,
        edits / longer if longer else math.nan,
        sum(scores) / len(scores) if scores else math.nan,
        min(scores, default=math.nan),
        sum(s < low_threshold for s in scores) / len(scores) if scores else math.nan,
    ]


def _predicted(measured: Sequence[float], calibration: AccuracyCalibration) -> tuple[float, float, float]:
    """Return the value of each of `ESTIMATES` from a row of `MEASURES`, NaN where the primary has no words."""
    row = dict(zip((name for name, _ in MEASURES), measured, strict=True))
    n_words, mean = int(row["n_primary_words"]), row["mean_confidence"]
    if not n_words:
        return (math.nan,) * 3
    return predict(calibration, row["inter_system_disagreement"], None if math.isnan(mean) else mean, n_words)


def _table(
    columns: tuple[tuple[str, str], ...], rows: Sequence[Sequence[float]], spans: Mapping[str, Any]
) -> Intervals:
    """Return `rows` as the value `columns` of intervals whose other fields are those of `spans`."""
    values = {
        "value_names": tuple(n for n, _ in columns),
        "value_units": tuple(u for _, u in columns),
        "values": numpy.array(rows, dtype=numpy.float64).reshape(len(rows), len(columns)),
    }
    return Intervals.model_validate({**spans, **values})


def _match(params: AsrAccuracyParams) -> RecognizerMatch:
    """Return how the declared recognisers compare, each in its role, with those of the calibration's fit."""
    fitted = params.calibration
    given = ((params.primary_recognizer, fitted.primary), (params.secondary_recognizer, fitted.secondary))
    if any(declared is not None and declared != own for declared, own in given):
        return "not-as-fitted"
    return "undeclared" if any(declared is None for declared, _ in given) else "as-fitted"


def _estimated(
    pairs: Sequence[tuple[Sequence[_Word], Sequence[_Word]]], spans: Mapping[str, Any], params: AsrAccuracyParams
) -> AccuracyEstimate:
    """Return the estimate over each pair of primary and secondary words, one per span of `spans`."""
    calibration = params.calibration
    rows = [_measured(first, second, calibration.low_confidence_threshold) for first, second in pairs]
    match = _match(params)
    predicted: Intervals | Absent = UNFITTED
    if match == "as-fitted":
        predicted = _table(ESTIMATES, [_predicted(row, calibration) for row in rows], spans)
    return AccuracyEstimate(
        measures=_table(MEASURES, rows, spans),
        estimate=predicted,
        basis=AccuracyBasis(
            calibration=calibration.id, interval_coverage=calibration.interval_coverage, recognizers=match
        ),
    )


def whole(primary: Transcript, secondary: Transcript, params: AsrAccuracyParams) -> AccuracyEstimate:
    """Return the estimate over every word, one row over the primary's extent."""
    fillers = frozenset(params.calibration.filler_words)
    extent = primary.extent or Span(start_ns=0, end_ns=0, clock_id=UNTIMED)
    spans = {
        "start_ns": [extent.start_ns],
        "end_ns": [extent.end_ns],
        "label": numpy.array(["recording"]),
        "clock_id": extent.clock_id,
        "time_step_ns": primary.time_step_ns or UNTIMED_STEP_NS,
    }
    return _estimated([(_words(primary, fillers), _words(secondary, fillers))], spans, params)


class _Timed:
    """Words by midpoint, so that a span's words are found by bisection."""

    def __init__(self, name: str, transcript: Transcript, fillers: frozenset[str]) -> None:
        self._words = [w for w in _words(transcript, fillers) if w.tokens]
        if any(w.twice_mid is None for w in self._words):
            raise ContentFault(f"the {name} transcript has a word with no time; align it before estimating by span")
        mids = numpy.array([w.twice_mid for w in self._words], dtype=numpy.int64)
        self._order = numpy.argsort(mids, kind="stable")
        self._mids = mids[self._order]

    def within(self, start_ns: int, end_ns: int) -> list[_Word]:
        """Return the words whose midpoint is in `[start_ns, end_ns)`, in the transcript's order."""
        first, stop = numpy.searchsorted(self._mids, [2 * start_ns, 2 * end_ns])
        return [self._words[i] for i in numpy.sort(self._order[first:stop])]


def by_span(
    primary: Transcript, secondary: Transcript, spans: Intervals, params: AsrAccuracyParams
) -> AccuracyEstimate:
    """Return the estimate over the words of each of `spans`, a row each.

    Raises:
        ContentFault: a transcript has a word with no time.
    """
    fillers = frozenset(params.calibration.filler_words)
    first, second = _Timed("primary", primary, fillers), _Timed("secondary", secondary, fillers)
    bounds = zip(spans.start_ns.tolist(), spans.end_ns.tolist(), strict=True)
    return _estimated([(first.within(*b), second.within(*b)) for b in bounds], dict(spans), params)
