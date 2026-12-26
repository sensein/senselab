"""Result types: annotations, embeddings, intervals, accuracy, events, transcripts, text spans, trials and metrics."""

from collections.abc import Iterator
from typing import Annotated, ClassVar, Literal, Protocol, runtime_checkable

import numpy
from pydantic import BeforeValidator, Field, Strict, model_validator
from senselab_worker.canonical import canonical_text

from senselab_core.kernel._base import (
    ArrayForm,
    FiniteFloat,
    Frozen,
    LabelArray,
    NonEmptyStr,
    NsArray,
    as_int64_array,
    as_label_array,
    as_numeric_array,
    require_finite,
)
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.formats import FormatTag, Formatted
from senselab_core.kernel.identity import TextIdentity
from senselab_core.kernel.signals import PlainText, Text
from senselab_core.kernel.time import Span, TimeStep


def _finite_vector(v: object) -> numpy.ndarray:
    a = as_numeric_array(v, 1)
    if a.size == 0:
        raise ValueError("an embedding is a non-empty vector of finite values")
    return require_finite(a, "an embedding")


def _finite_stack(v: object) -> numpy.ndarray:
    a = as_numeric_array(v, 3)
    if 0 in a.shape:
        raise ValueError("layer embeddings hold at least one layer, one frame and one dimension")
    return require_finite(a, "layer embeddings")


def _finite_column(v: object) -> numpy.ndarray:
    return require_finite(as_numeric_array(v, 1), "a score column")


def _finite_matrix(v: object) -> numpy.ndarray:
    a = as_numeric_array(v, 2)
    if a.shape[1] == 0:
        raise ValueError("embedding rows are non-empty")
    return require_finite(a, "embeddings")


def _bool_column(v: object) -> numpy.ndarray:
    a = as_label_array(v)
    if a.dtype.kind != "b":
        raise ValueError(f"labels must be a 1-D bool array, got {a.dtype}")
    return a


def _value_matrix(v: object) -> numpy.ndarray:
    a = as_numeric_array(v, 2)
    if a.shape[1] == 0:
        raise ValueError("value columns are named, and at least one: leave `values` None for none")
    return require_finite(a, "value columns", nan_is_missing=True)


def _check_lengths(**columns: numpy.ndarray | None) -> None:
    lengths = {name: len(c) for name, c in columns.items() if c is not None}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"columns differ in length: {lengths}")


class Annotation(Formatted):
    """A `label` or a `value` over `span`, with an optional `score`, from `producer`.

    `producer` names a human, an agent or a model; `guideline` is the annotation guideline version a
    human or agent followed; `uncertainty` is a non-negative spread in the units of `value`.
    """

    format: FormatTag = "annotation@1.0"

    span: Span
    label: str | None
    value: FiniteFloat | None
    score: FiniteFloat | None
    producer: NonEmptyStr
    guideline: str | None = None
    uncertainty: Annotated[FiniteFloat, Field(ge=0)] | None = None

    @model_validator(mode="after")
    def _label_or_value(self) -> "Annotation":
        if self.label is None and self.value is None:
            raise ValueError("an annotation needs a label or a value")
        return self


class Embedding(Formatted):
    """A finite 1-D `vector` in `space`, the resolved identity of the model that produced it."""

    format: FormatTag = "embedding@1.0"

    vector: Annotated[
        numpy.ndarray,
        BeforeValidator(_finite_vector),
        ArrayForm(("number",), 1, None, "The embedding's finite components."),
    ]
    space: NonEmptyStr


class LayerEmbeddings(Formatted):
    """Finite `states` `(layers, frames, hidden)` in `space`: layer `layers[i]` of the model at frame cell `j`.

    A frame is a cell `[start_ns[j], end_ns[j])` of the model's frame grid on `clock_id`, `time_step_ns` apart;
    `layers` are the model's hidden-state indices (0 the embedding layer's output, the last the output layer). A
    pooled result is one frame spanning the item.
    """

    format: FormatTag = "layer-embeddings@1.0"
    clock_fields: ClassVar[tuple[str, ...]] = ("start_ns", "end_ns")

    states: Annotated[
        numpy.ndarray,
        BeforeValidator(_finite_stack),
        ArrayForm(("number",), 3, None, "Layers, then frames, then the embedding's components, in `space`."),
    ]
    layers: tuple[Annotated[int, Strict(), Field(ge=0)], ...]
    start_ns: NsArray
    end_ns: NsArray
    clock_id: NonEmptyStr
    time_step_ns: TimeStep
    space: NonEmptyStr

    @model_validator(mode="after")
    def _check_axes(self) -> "LayerEmbeddings":
        layers, frames, _ = self.states.shape
        if len(self.layers) != layers or any(a >= b for a, b in zip(self.layers, self.layers[1:], strict=False)):
            raise ValueError(f"{layers} layers need {layers} increasing layer indices, got {self.layers}")
        _check_lengths(start_ns=self.start_ns, end_ns=self.end_ns)
        if len(self.start_ns) != frames:
            raise ValueError(f"{frames} frames need {frames} spans, got {len(self.start_ns)}")
        if numpy.any(self.end_ns < self.start_ns) or numpy.any(numpy.diff(self.start_ns) < 0):
            raise ValueError("a frame ends before it starts, or frames are not ordered by start")
        return self


class Intervals(Formatted):
    """Columnar labelled spans `[start_ns[i], end_ns[i])` on `clock_id`, at a resolution of `time_step_ns`.

    `time_step_ns` is the frame step of the model that produced the times, or the resolution a person wrote them at;
    a time need not be a multiple of it. `values` are optional measurements of each span, one column per entry of
    `value_names`, in `value_units`; a NaN is a missing one.
    """

    format: FormatTag = "intervals@3.0"
    clock_fields: ClassVar[tuple[str, ...]] = ("start_ns", "end_ns")

    start_ns: NsArray
    end_ns: NsArray
    label: LabelArray
    clock_id: NonEmptyStr
    time_step_ns: TimeStep
    value_names: tuple[NonEmptyStr, ...] = ()
    value_units: tuple[NonEmptyStr, ...] = ()
    values: (
        Annotated[
            numpy.ndarray,
            BeforeValidator(_value_matrix),
            ArrayForm(("number",), 2, None, "One row per span, one column per value name; a NaN is a missing value."),
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def _check_columns(self) -> "Intervals":
        _check_lengths(start_ns=self.start_ns, end_ns=self.end_ns, label=self.label)
        if numpy.any(self.end_ns < self.start_ns):
            raise ValueError("an interval ends before it starts")
        names = self.value_names
        if self.values is None:
            if names or self.value_units:
                raise ValueError("value names and units are given without values")
            return self
        if len(set(names)) != len(names) or len(self.value_units) != len(names):
            raise ValueError("value names are unique, each with one unit")
        if self.values.shape != (len(self.start_ns), len(names)):
            raise ValueError(f"values are {self.values.shape}, expected {(len(self.start_ns), len(names))}")
        return self


RecognizerMatch = Literal["as-fitted", "not-as-fitted", "undeclared"]
"""How the declared recognisers compare with those a calibration was fitted on."""


class AccuracyBasis(Frozen):
    """What an accuracy estimate rests on: its `calibration`, the interval's nominal coverage, and `recognizers`."""

    calibration: NonEmptyStr
    interval_coverage: Annotated[FiniteFloat, Field(gt=0, lt=1)]
    recognizers: RecognizerMatch


class AccuracyEstimate(Formatted):
    """The accuracy of a transcript predicted without a reference, over each of some spans, with its `basis`.

    `measures` are what was measured: how two recognisers disagree, and their confidences. `estimate` is the error rate
    the calibration predicts from them and its interval, over the same spans. It is a prediction, not a measured error
    rate, and is `Absent` unless `basis.recognizers` is `as-fitted`.
    """

    format: FormatTag = "accuracy-estimate@1.0"

    measures: Intervals
    estimate: Intervals | Absent
    basis: AccuracyBasis

    @model_validator(mode="after")
    def _predicts_when_fitted(self) -> "AccuracyEstimate":
        withheld = isinstance(self.estimate, Absent)
        if withheld == (self.basis.recognizers == "as-fitted"):
            raise ValueError(
                f"an estimate is given for recognizers as fitted and only them; these are {self.basis.recognizers!r}"
            )
        if not isinstance(self.estimate, Absent) and _spans_of(self.estimate) != _spans_of(self.measures):
            raise ValueError("the estimate and the measures are over different spans")
        return self


def _spans_of(held: Intervals) -> tuple[object, ...]:
    return held.start_ns.tolist(), held.end_ns.tolist(), held.label.tolist(), held.clock_id, held.time_step_ns


class Events(Formatted):
    """Columnar labelled instants `time_ns[i]` on `clock_id`, at a resolution of `time_step_ns`, with optional `value`.

    `time_step_ns` is the frame step of the model that produced the times, or the resolution a person wrote them at;
    a time need not be a multiple of it.
    """

    format: FormatTag = "events@2.0"
    clock_fields: ClassVar[tuple[str, ...]] = ("time_ns",)

    time_ns: NsArray
    label: LabelArray
    value: (
        Annotated[
            numpy.ndarray,
            BeforeValidator(lambda v: as_numeric_array(v, 1)),
            ArrayForm(("number",), 1, None, "One numeric value per row."),
        ]
        | None
    )
    clock_id: NonEmptyStr
    time_step_ns: TimeStep

    @model_validator(mode="after")
    def _check_columns(self) -> "Events":
        _check_lengths(time_ns=self.time_ns, label=self.label, value=self.value)
        return self


Probability = Annotated[FiniteFloat, Field(ge=0, le=1)]
"""A finite float in `[0, 1]`."""

OffsetArray = Annotated[
    numpy.ndarray,
    BeforeValidator(lambda v: as_int64_array(v, "character offsets")),
    ArrayForm(("integer",), 1, "characters", "Code-point offsets into the canonical text."),
]
"""1-D frozen int64 character offsets."""


@runtime_checkable
class Timed(Protocol):
    """A result whose times sit on a grid, which `signal.place` reads: `Intervals`, `Events` and `Transcript`."""

    @property
    def time_step_ns(self) -> int | None:
        """The resolution of the result's times, in ns; None when it has no timed content."""
        ...


class TranscriptNode(Frozen):
    """A stretch of a transcript: its `text`, its `span` if timed, an optional `confidence`, and its `children`.

    `children` are the stretches it divides into (a segment into words), in order.
    """

    text: str
    span: Span | None = None
    confidence: Probability | None = None
    children: tuple["TranscriptNode", ...] = ()

    def nodes(self) -> Iterator["TranscriptNode"]:
        """Yield this node and every node below it, depth first, in order."""
        yield self
        for child in self.children:
            yield from child.nodes()


class Transcript(Formatted):
    """A tree of transcript nodes: `segments`, in order, each dividing into words, over a recorded `extent`.

    A transcript is a `Text`: its `content` is its segments' texts in canonical form, joined by `SEGMENT_SEPARATOR`.

    Every span lies inside `extent`, on its clock, at a resolution of `time_step_ns`: the frame step of the model that
    produced the times, or the resolution a person wrote them at; a time need not be a multiple of it. A transcript
    with no span may declare neither.
    """

    format: FormatTag = "transcript@3.0"

    segments: tuple[TranscriptNode, ...]
    extent: Span | None = None
    time_step_ns: TimeStep | None = None

    SEGMENT_SEPARATOR: ClassVar[str] = " "

    @property
    def content(self) -> str:
        """The segments' texts, each in canonical form, joined by `SEGMENT_SEPARATOR`."""
        return self.SEGMENT_SEPARATOR.join(canonical_text(s.text) for s in self.segments)

    @property
    def identity(self) -> str:
        """The content identity of `content` as plain text."""
        return PlainText(content=self.content).identity

    @model_validator(mode="after")
    def _spans_within_extent(self) -> "Transcript":
        spans = [n.span for s in self.segments for n in s.nodes() if n.span is not None]
        if spans and self.extent is None:
            raise ValueError("a transcript with timed spans declares its extent")
        if spans and self.time_step_ns is None:
            raise ValueError("a transcript with timed spans declares its time_step_ns")
        for span in spans:
            if self.extent is not None and span.clock_id != self.extent.clock_id:
                raise ValueError(f"a span on clock {span.clock_id!r} in a transcript on clock {self.extent.clock_id!r}")
            if (
                self.extent is not None
                and not self.extent.start_ns <= span.start_ns <= span.end_ns <= self.extent.end_ns
            ):
                raise ValueError(
                    f"a span [{span.start_ns}, {span.end_ns}) lies outside the declared extent "
                    f"[{self.extent.start_ns}, {self.extent.end_ns})"
                )
        return self


class TextSpans(Formatted):
    """Columnar labelled character spans `[start[i], end[i])` over the text whose content identity is `text`.

    Offsets count code points of the text's canonical content, of `length` code points, with
    `0 <= start <= end <= length`; `score` is an optional finite score per span.
    """

    format: FormatTag = "text-spans@1.0"

    text: TextIdentity
    length: Annotated[int, Strict(), Field(ge=0, description="Length of the text in code points.")]
    start: OffsetArray
    end: OffsetArray
    label: LabelArray
    score: (
        Annotated[
            numpy.ndarray,
            BeforeValidator(_finite_column),
            ArrayForm(("number",), 1, None, "One finite score per span."),
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def _check_columns(self) -> "TextSpans":
        _check_lengths(start=self.start, end=self.end, label=self.label, score=self.score)
        if numpy.any(self.start < 0) or numpy.any(self.end < self.start) or numpy.any(self.end > self.length):
            raise ValueError(f"a span lies outside [0, {self.length}] or ends before it starts")
        return self

    @classmethod
    def over(cls, text: Text, *, start: object, end: object, label: object, score: object = None) -> "TextSpans":
        """Return the spans over `text`, naming its identity and length."""
        return cls.model_validate(
            {"text": text.identity, "length": len(text.content), "start": start, "end": end, "label": label}
            | ({} if score is None else {"score": score})
        )


class Trials(Formatted):
    """Pairs of embeddings in `space`: row i of `first` against row i of `second`, `same[i]` true for one source."""

    format: FormatTag = "trials@1.0"

    first: Annotated[
        numpy.ndarray,
        BeforeValidator(_finite_matrix),
        ArrayForm(("number",), 2, None, "Rows are trials, columns embedding dimensions, in `space`."),
    ]
    second: Annotated[
        numpy.ndarray,
        BeforeValidator(_finite_matrix),
        ArrayForm(("number",), 2, None, "Rows are trials, columns embedding dimensions, in `space`."),
    ]
    same: Annotated[
        numpy.ndarray,
        BeforeValidator(_bool_column),
        ArrayForm(("boolean",), 1, None, "True where the pair is one source."),
    ]
    space: NonEmptyStr

    @model_validator(mode="after")
    def _check_pairs(self) -> "Trials":
        if self.first.shape != self.second.shape or self.same.shape != self.first.shape[:1]:
            raise ValueError(f"pairs of {self.first.shape} and {self.second.shape} with {self.same.shape} labels")
        return self


class Metric(Formatted):
    """The value of metric `name`, in `unit`, computed over `items` items.

    A ratio metric carries the `numerator` and `denominator` of its `value`, so that the aggregate over several
    results is the ratio of their sums; a metric that is not a ratio of sums carries neither. A zero denominator
    (with a zero numerator) is a result with nothing to score; `empty_value` is what the metric declares such a
    result, and the value of an aggregate whose summed denominator is 0 (None: undefined).
    """

    format: FormatTag = "metric@2.0"

    name: NonEmptyStr
    value: FiniteFloat
    unit: NonEmptyStr
    items: Annotated[int, Strict(), Field(ge=1)]
    numerator: FiniteFloat | None = None
    denominator: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    empty_value: FiniteFloat | None = None

    @model_validator(mode="after")
    def _ratio_parts_come_together(self) -> "Metric":
        if (self.numerator is None) != (self.denominator is None):
            raise ValueError("a metric carries both its numerator and its denominator, or neither")
        if self.denominator == 0 and self.numerator != 0:
            raise ValueError("a metric of denominator 0 has numerator 0")
        if self.empty_value is not None and self.denominator is None:
            raise ValueError("a metric declares an empty value only with its numerator and denominator")
        return self
