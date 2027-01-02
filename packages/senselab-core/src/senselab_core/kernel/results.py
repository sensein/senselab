"""Result types: annotations, embeddings, intervals, agreement, events, transcripts, text spans, trials and metrics."""

from collections import Counter
from collections.abc import Iterator, Mapping
from typing import Annotated, Any, ClassVar, Protocol, runtime_checkable

import numpy
from pydantic import (
    BeforeValidator,
    Field,
    SerializerFunctionWrapHandler,
    Strict,
    model_serializer,
    model_validator,
)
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
from senselab_core.kernel.languages import LanguageCode
from senselab_core.kernel.signals import PlainText, Text
from senselab_core.kernel.time import Span, TimeStep


def _finite_vector(v: object) -> numpy.ndarray:
    a = as_numeric_array(v, 1)
    if a.size == 0:
        raise ValueError("an embedding is a non-empty vector of finite values")
    return require_finite(a, "an embedding")


def _embedding_rows(v: object) -> numpy.ndarray:
    a = as_numeric_array(v, 2)
    if a.shape[1] == 0:
        raise ValueError("an embedding is a non-empty vector")
    return require_finite(a, "embedding rows", nan_is_missing=True)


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

    @property
    def vectors(self) -> numpy.ndarray:
        """The embedding as the one row of a matrix."""
        row: numpy.ndarray = self.vector[numpy.newaxis]
        return row

    @property
    def missing(self) -> tuple[None]:
        """The one row is not missing."""
        return (None,)


def check_missing_rows(vectors: numpy.ndarray, missing: tuple[str | None, ...]) -> None:
    """Refuse `vectors` unless the rows with a cause in `missing` are NaN throughout, and no other has a NaN."""
    nan = numpy.isnan(vectors)
    for i, (some, every, cause) in enumerate(zip(nan.any(axis=1), nan.all(axis=1), missing, strict=True)):
        if some != every:
            raise ValueError(f"row {i} has some components and lacks others")
        if every != (cause is not None):
            raise ValueError(f"row {i} {'has no' if every else 'has an'} embedding and the cause {cause!r}")


class EmbeddingRows(Formatted):
    """Embeddings in one `space`, a row of `vectors` for each thing embedded, such as each face of a video.

    A thing without an embedding keeps its row: `missing` has a cause for it, one a content `Absent` may have, and
    its vector is NaN throughout. `missing` is None for every other row, whose vector is not all zeros. There may be
    no rows. The rows of a second output of the same things, such as the faces' times and boxes, are declared the same
    (`TaskSpec.same_rows`), which compares their number: two orders of as many rows are not told apart.
    """

    format: FormatTag = "embedding-rows@1.0"

    vectors: Annotated[
        numpy.ndarray,
        BeforeValidator(_embedding_rows),
        ArrayForm(("number",), 2, None, "One embedding per row; a row of NaN is a missing one."),
    ]
    missing: tuple[NonEmptyStr | None, ...]
    space: NonEmptyStr

    @model_validator(mode="after")
    def _check_missing(self) -> "EmbeddingRows":
        if len(self.missing) != len(self.vectors):
            raise ValueError(f"missing has {len(self.missing)} entries for {len(self.vectors)} rows")
        check_missing_rows(self.vectors, self.missing)
        if len(zeros := numpy.flatnonzero(~self.vectors.any(axis=1))):
            raise ValueError(
                f"row {zeros[0]} is all zeros; one without an embedding is NaN, with its cause in `missing`"
            )
        return self

    def __str__(self) -> str:
        """Return the numbers of rows, of components and of missing rows by cause, and the space, in one line."""
        rows, size = self.vectors.shape
        causes = Counter(cause for cause in self.missing if cause is not None)
        why = f" ({', '.join(f'{cause} {n}' for cause, n in causes.items())})" if causes else ""
        without = f"{causes.total()} without an embedding{why}"
        return f"{type(self).__name__}: {rows} rows of {size} numbers, {without}, space {self.space!r}"

    __repr__ = __str__


@runtime_checkable
class Embedded(Protocol):
    """One or more embeddings of one space, as rows."""

    @property
    def vectors(self) -> numpy.ndarray:
        """One embedding per row, NaN throughout where there is none."""
        ...

    @property
    def missing(self) -> tuple[str | None, ...]:
        """Why each row has no embedding; None for one that has."""
        ...

    @property
    def space(self) -> str:
        """The space of the embeddings."""
        ...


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

    @property
    def label_scores(self) -> numpy.ndarray | None:
        """`values`: a column of scores per label in `value_names`."""
        return self.values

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


class RecognizerAgreement(Formatted):
    """How far two recognisers' transcripts of one recording agree, over each of some spans.

    `measures` are what was measured, a row per span. `estimate` says why no error rate is predicted from them.
    """

    format: FormatTag = "recognizer-agreement@1.0"

    measures: Intervals
    estimate: Absent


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


@runtime_checkable
class LabelScores(Protocol):
    """A result that can carry scores to rank its labels by."""

    @property
    def label_scores(self) -> numpy.ndarray | None:
        """The scores of the labels; None when it carries none."""
        ...


class TranscriptNode(Frozen):
    """A stretch of a transcript: its `text`, its `span` if timed, an optional `confidence`, and its `children`.

    `children` are the stretches it divides into (a segment into words), in order.

    `no_speech_prob` and `token_entropy` are the model's own scores of the stretch, when it gave them: a
    probability in `[0, 1]` that the stretch holds no speech, and the mean entropy in nats of the decoded
    tokens' distributions over the text tokens, without time or other control tokens. Both are None where the
    backend gave no such score; a node carries them only where they were measured for that stretch, not
    inherited by its children or its parent.
    """

    text: str
    span: Span | None = None
    confidence: Probability | None = None
    no_speech_prob: Probability | None = None
    token_entropy: Annotated[FiniteFloat, Field(ge=0)] | None = None
    children: tuple["TranscriptNode", ...] = ()

    @model_serializer(mode="wrap")
    def _omit_absent_scores(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Serialize `no_speech_prob` and `token_entropy` only when there is one, so unscored nodes keep their form."""
        data: dict[str, Any] = handler(self)
        for name in ("no_speech_prob", "token_entropy"):
            if data.get(name) is None:
                data.pop(name, None)
        return data

    def nodes(self) -> Iterator["TranscriptNode"]:
        """Yield this node and every node below it, depth first, in order."""
        yield self
        for child in self.children:
            yield from child.nodes()


def _node_has_scores(node: object) -> bool:
    """Whether `node`, a `TranscriptNode` or its mapping form, carries a `no_speech_prob` or `token_entropy`."""
    if isinstance(node, TranscriptNode):
        return (
            node.no_speech_prob is not None
            or node.token_entropy is not None
            or any(_node_has_scores(child) for child in node.children)
        )
    if isinstance(node, Mapping):
        return (
            node.get("no_speech_prob") is not None
            or node.get("token_entropy") is not None
            or any(_node_has_scores(child) for child in node.get("children") or ())
        )
    return False


class Transcript(Formatted):
    """A tree of transcript nodes: `segments`, in order, each dividing into words, over a recorded `extent`.

    A transcript is a `Text`: its `content` is its segments' texts in canonical form, joined by `SEGMENT_SEPARATOR`.

    Every span lies inside `extent`, on its clock, at a resolution of `time_step_ns`: the frame step of the model that
    produced the times, or the resolution a person wrote them at; a time need not be a multiple of it. A transcript
    with no span may declare neither.

    `language` is the ISO 639 code of the language it is in, given or detected, `und` (`UNDETERMINED`) when it is in
    more than one or could not be told, and None when nobody said. One without a language is written as
    `transcript@3.0`, without the field. One with a node carrying `no_speech_prob` or `token_entropy` is written as
    `transcript@3.2`; a transcript with neither new score keeps its earlier format.
    """

    format: FormatTag = "transcript@3.1"

    segments: tuple[TranscriptNode, ...]
    extent: Span | None = None
    time_step_ns: TimeStep | None = None
    language: LanguageCode | None = None

    SEGMENT_SEPARATOR: ClassVar[str] = " "

    @model_validator(mode="before")
    @classmethod
    def _format_of_its_fields(cls, data: object) -> object:
        """Give a transcript that names no format the earliest one that holds its fields."""
        if not isinstance(data, Mapping) or "format" in data:
            return data
        if any(_node_has_scores(segment) for segment in data.get("segments") or ()):
            return {**data, "format": "transcript@3.2"}
        if data.get("language") is None:
            return {**data, "format": "transcript@3.0"}
        return data

    @model_serializer(mode="wrap")
    def _omit_no_language(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Serialize `language` only when there is one, so any other transcript keeps its content identity."""
        data: dict[str, Any] = handler(self)
        if data.get("language") is None:
            data.pop("language", None)
        return data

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
    `0 <= start <= end <= length`; `score` is an optional finite score per span. No spans is a valid answer: none
    was found, or the text had nothing to read.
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

    @property
    def label_scores(self) -> numpy.ndarray | None:
        """`score`: the score of each row's `label`."""
        return self.score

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
