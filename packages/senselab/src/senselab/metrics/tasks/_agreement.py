"""The params and arithmetic of `metrics.asr_agreement`."""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any, Literal

import numpy
from pydantic import Field, field_validator
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import TaskParams
from senselab_core.kernel.results import Intervals, RecognizerAgreement, Transcript
from senselab_core.kernel.time import Span
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault

from senselab.metrics.tasks._edits import edit_distance
from senselab.untimed import UNTIMED

DEFAULTS_FILE = "metrics/data/asr_agreement.yaml"

NO_VERIFIED_PRODUCER = Absent(cause_class="content", cause="no-verified-producer")
"""Why no error rate is predicted: the task cannot read which recogniser wrote a transcript."""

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

UNTIMED_STEP_NS = 1  # invariant: the smallest step, for a primary without times

_MARKER = re.compile(r"[\[<][^\]>]*[\]>]")
_PUNCTUATION = re.compile(r"[^\w\s']")


def tokens(text: str, fillers: frozenset[str] = frozenset()) -> list[str]:
    """Return the normalised words of `text`, without `fillers`.

    `[...]` and `<...>` markers go with their contents, letters are lowercased, and punctuation but the apostrophe
    separates words. Numbers and spellings stay as written.
    """
    return [w for w in _PUNCTUATION.sub(" ", _MARKER.sub(" ", text).lower()).split() if w not in fillers]


@cache
def packaged() -> dict[str, Any]:
    """Return the packaged defaults, `metrics/data/asr_agreement.yaml`."""
    return dict(load_yaml(resources.files("senselab").joinpath(DEFAULTS_FILE), "asr_agreement.yaml"))


class AsrAgreementParams(TaskParams):
    """Params of `metrics.asr_agreement`: its `resolution`, and how words are counted and scored."""

    resolution: Literal["recording", "spans"] = Field(
        default="recording",
        description="Measure over the whole recording (output `recording`) or within each of `spans` (`by_span`).",
    )
    filler_words: tuple[str, ...] = Field(
        default_factory=lambda: tuple(packaged()["filler_words"]),
        description="Normalised words left out of both transcripts. Omitted, the packaged English hesitations.",
    )
    low_confidence_threshold: float = Field(
        default_factory=lambda: float(packaged()["low_confidence_threshold"]),
        ge=0,
        le=1,
        description="The confidence below which a word of `primary` counts in `low_confidence_fraction`.",
    )

    @field_validator("filler_words")
    @classmethod
    def _are_normalised(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        bad = [w for w in value if tokens(w) != [w]]
        if bad:
            raise ValueError(f"filler words {bad} are not single normalised words, so none would ever match")
        return value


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


def _agreed(
    pairs: Sequence[tuple[Sequence[_Word], Sequence[_Word]]], spans: Mapping[str, Any], params: AsrAgreementParams
) -> RecognizerAgreement:
    """Return the measures over each pair of primary and secondary words, one row per span of `spans`."""
    rows = [_measured(first, second, params.low_confidence_threshold) for first, second in pairs]
    values = {
        "value_names": tuple(n for n, _ in MEASURES),
        "value_units": tuple(u for _, u in MEASURES),
        "values": numpy.array(rows, dtype=numpy.float64).reshape(len(rows), len(MEASURES)),
    }
    return RecognizerAgreement(measures=Intervals.model_validate({**spans, **values}), estimate=NO_VERIFIED_PRODUCER)


def whole(primary: Transcript, secondary: Transcript, params: AsrAgreementParams) -> RecognizerAgreement:
    """Return the measures over every word, one row over the primary's extent."""
    fillers = frozenset(params.filler_words)
    extent = primary.extent or Span(start_ns=0, end_ns=0, clock_id=UNTIMED)
    spans = {
        "start_ns": [extent.start_ns],
        "end_ns": [extent.end_ns],
        "label": numpy.array(["recording"]),
        "clock_id": extent.clock_id,
        "time_step_ns": primary.time_step_ns or UNTIMED_STEP_NS,
    }
    return _agreed([(_words(primary, fillers), _words(secondary, fillers))], spans, params)


class _Timed:
    """Words by midpoint, so that a span's words are found by bisection."""

    def __init__(self, name: str, transcript: Transcript, fillers: frozenset[str]) -> None:
        self._words = [w for w in _words(transcript, fillers) if w.tokens]
        if any(w.twice_mid is None for w in self._words):
            raise ContentFault(f"the {name} transcript has a word with no time; align it before measuring by span")
        mids = numpy.array([w.twice_mid for w in self._words], dtype=numpy.int64)
        self._order = numpy.argsort(mids, kind="stable")
        self._mids = mids[self._order]

    def within(self, start_ns: int, end_ns: int) -> list[_Word]:
        """Return the words whose midpoint is in `[start_ns, end_ns)`, in the transcript's order."""
        first, stop = numpy.searchsorted(self._mids, [2 * start_ns, 2 * end_ns])
        return [self._words[i] for i in numpy.sort(self._order[first:stop])]


def by_span(
    primary: Transcript, secondary: Transcript, spans: Intervals, params: AsrAgreementParams
) -> RecognizerAgreement:
    """Return the measures over the words of each of `spans`, a row each.

    Raises:
        ContentFault: a transcript has a word with no time.
    """
    fillers = frozenset(params.filler_words)
    first, second = _Timed("primary", primary, fillers), _Timed("secondary", secondary, fillers)
    bounds = zip(spans.start_ns.tolist(), spans.end_ns.tolist(), strict=True)
    return _agreed([(first.within(*b), second.within(*b)) for b in bounds], dict(spans), params)
