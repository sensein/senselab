"""Which of several recognizers read each word of a consensus transcript, and how far apart their times lie."""

import itertools
from typing import Annotated

import numpy
from pydantic import BeforeValidator, Field, model_validator

from senselab_core.kernel._base import (
    ArrayForm,
    NonEmptyStr,
    as_label_array,
    as_numeric_array,
    frozen_array,
    require_finite,
)
from senselab_core.kernel.formats import FormatTag, Formatted
from senselab_core.kernel.places import PlaceArray, check_absent_places
from senselab_core.kernel.time import Span


def _fractions(v: object) -> numpy.ndarray:
    a = require_finite(as_numeric_array(v, 1), "a column of fractions", nan_is_missing=True)
    if numpy.any((a < 0) | (a > 1)):
        raise ValueError("a fraction is from 0 to 1")
    return a


def _distances(v: object) -> numpy.ndarray:
    a = require_finite(as_numeric_array(v, 1), "a column of distances", nan_is_missing=True)
    if numpy.any(a < 0):
        raise ValueError("a distance is not negative")
    return a


def _flags(v: object) -> numpy.ndarray:
    a = as_label_array(v)
    if a.dtype.kind != "b" and a.size:
        raise ValueError(f"flags are booleans, got {a.dtype}")
    return frozen_array(a.astype(bool))


FractionArray = Annotated[
    numpy.ndarray,
    BeforeValidator(_fractions),
    ArrayForm(("number",), 1, None, "One fraction per row, from 0 to 1; a NaN is a missing one."),
]
DistanceArray = Annotated[
    numpy.ndarray,
    BeforeValidator(_distances),
    ArrayForm(("number",), 1, "s", "One distance in time per word; a NaN is a missing one."),
]
FlagArray = Annotated[
    numpy.ndarray, BeforeValidator(_flags), ArrayForm(("boolean",), 1, None, "One true or false per row.")
]


class WordAgreement(Formatted):
    """How far recognizers agree on each word of a transcript, and what each of them read there.

    A recognizer is named by the place, from 0, of its transcript in the list given. `transcripts` is how many were
    given; `absent_source` names those that were absent and `absent_cause` why: a cause of the content. The others,
    `compared` in number, were compared, those without a word included.

    One row per word of the transcript, in order: `agreement` is the share of those compared that read this word,
    `read_by` how many read any word at its place and `timed_by` how many of them gave it a time. `start_spread_s` and
    `end_spread_s` are the latest less the earliest start and end among these, NaN under two.
    `moved_s` is how far the word's time in the transcript lies from the median of these times, at its start or its end,
    whichever is farther: 0 unless the times run against the order of the words, and NaN for a word without a time.

    One row per word and recognizer that read any word there, in that order: `word` is the word's row, `text` and `span`
    the recognizer's own (None: it gave no time), `confidence` its own (NaN: none), and `agrees` whether it read the
    word that the transcript has.
    """

    format: FormatTag = "word-agreement@1.0"

    transcripts: Annotated[int, Field(ge=1)]
    absent_source: PlaceArray
    absent_cause: tuple[NonEmptyStr, ...]
    agreement: FractionArray
    read_by: PlaceArray
    timed_by: PlaceArray
    start_spread_s: DistanceArray
    end_spread_s: DistanceArray
    moved_s: DistanceArray
    word: PlaceArray
    recognizer: PlaceArray
    text: tuple[NonEmptyStr, ...]
    agrees: FlagArray
    confidence: FractionArray
    span: tuple[Span | None, ...]

    @property
    def compared(self) -> int:
        """The number of transcripts that were not absent."""
        return self.transcripts - len(self.absent_cause)

    @model_validator(mode="after")
    def _check_places(self) -> "WordAgreement":
        check_absent_places(self.absent_source, self.absent_cause, self.recognizer)
        if max([*self.absent_source.tolist(), *self.recognizer.tolist()], default=0) >= self.transcripts:
            raise ValueError(f"a recognizer is named by its place among the {self.transcripts} transcripts, from 0")
        if self.compared < 1:
            raise ValueError("every transcript is absent, so none was compared")
        if len({span.clock_id for span in self.span if span is not None}) > 1:
            raise ValueError("the spans are on more than one clock")
        return self

    @model_validator(mode="after")
    def _check_rows(self) -> "WordAgreement":
        words, rows = len(self.agreement), len(self.word)
        columns = (self.read_by, self.timed_by, self.start_spread_s, self.end_spread_s, self.moved_s)
        if {len(c) for c in columns} != {words}:
            raise ValueError("the columns of the words differ in length")
        if {len(c) for c in (self.recognizer, self.text, self.agrees, self.confidence, self.span)} != {rows}:
            raise ValueError("the columns of the readings differ in length")
        if any(a >= b for a, b in itertools.pairwise(zip(self.word.tolist(), self.recognizer.tolist(), strict=True))):
            raise ValueError("a recognizer has one row for a word, in the order of the words and then the recognizers")
        if rows and self.word[-1] >= words:
            raise ValueError(f"a reading is of word {self.word[-1]}, of {words}")
        return self

    @model_validator(mode="after")
    def _check_counts(self) -> "WordAgreement":
        words = len(self.agreement)
        agreeing = numpy.bincount(self.word[self.agrees], minlength=words)
        timed = numpy.array([span is not None for span in self.span], dtype=bool)
        if numpy.any(agreeing == 0) or not numpy.allclose(agreeing / self.compared, self.agreement):
            raise ValueError("agreement is the share of the recognizers compared with a reading that agrees, over 0")
        if not numpy.array_equal(numpy.bincount(self.word, minlength=words), self.read_by):
            raise ValueError("read_by counts the readings of each word")
        if not numpy.array_equal(numpy.bincount(self.word[timed], minlength=words), self.timed_by):
            raise ValueError("timed_by counts the readings of each word with a span")
        for spread in (self.start_spread_s, self.end_spread_s):
            if not numpy.array_equal(numpy.isnan(spread), self.timed_by < 2):  # noqa: PLR2004 - two times make a spread
                raise ValueError("a word has a spread when two or more recognizers timed it, and else a NaN")
        if not numpy.array_equal(numpy.isnan(self.moved_s), self.timed_by == 0):
            raise ValueError("moved_s is NaN for the words that no recognizer timed, and for no other")
        return self
