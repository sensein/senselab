"""Annotations, embeddings, intervals and events."""

from typing import Any, cast

import numpy
import pytest
from pydantic import ValidationError
from senselab_core.kernel._base import digest_of
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import (
    Annotation,
    Embedded,
    Embedding,
    EmbeddingRows,
    Events,
    Intervals,
    LayerEmbeddings,
    Metric,
    RecognizerAgreement,
    TextSpans,
    Transcript,
    TranscriptNode,
    Trials,
)
from senselab_core.kernel.signals import PlainText, Text
from senselab_core.kernel.time import Span, clocks_in
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import RunConfigFile, compare, holds_content

SPAN = Span(start_ns=0, end_ns=1_000, clock_id="c")
STEP = 1  # invariant: a nanosecond grid holds every time these tests write


@pytest.mark.logic
def test_annotation_carries_producer_and_guideline() -> None:
    """An annotation names who produced it, under which guideline, with optional uncertainty."""
    a = Annotation(span=SPAN, label="speech", value=None, score=0.9, producer="human:rater", guideline="vad@1.2")
    assert (a.producer, a.guideline, a.uncertainty, a.format) == ("human:rater", "vad@1.2", None, "annotation@1.0")
    b = Annotation(span=SPAN, label=None, value=120.0, score=None, producer="model:x", uncertainty=3.5)
    assert b.uncertainty == 3.5 and b.guideline is None


@pytest.mark.logic
def test_annotation_refuses_bad_values() -> None:
    """A label or a value is required, the producer is named, and numbers are finite."""
    with pytest.raises(ValidationError):
        Annotation(span=SPAN, label=None, value=None, score=None, producer="m")
    with pytest.raises(ValidationError):
        Annotation(span=SPAN, label="x", value=None, score=None, producer="")
    for field in ("value", "score", "uncertainty"):
        with pytest.raises(ValidationError):
            Annotation.model_validate(
                {"span": SPAN, "label": "x", "score": None, "value": None, "producer": "m"} | {field: float("nan")}
            )
    with pytest.raises(ValidationError):
        Annotation(span=SPAN, label="x", value=None, score=None, producer="m", uncertainty=-1.0)


@pytest.mark.logic
def test_annotation_round_trips_through_json() -> None:
    """The JSON form reads back to an equal annotation."""
    a = Annotation(span=SPAN, label="speech", value=None, score=0.5, producer="agent:y", guideline="g@1.0")
    assert Annotation.model_validate_json(a.model_dump_json()) == a


@pytest.mark.logic
def test_embedding_is_a_finite_vector_in_a_named_space() -> None:
    """An embedding is a non-empty 1-D finite vector with its space."""
    e = Embedding(vector=numpy.ones(4, dtype=numpy.float32), space="model@abc")
    assert e.format == "embedding@1.0" and not e.vector.flags.writeable
    for bad in (numpy.ones((2, 2)), numpy.array([]), numpy.array([1.0, numpy.nan]), numpy.array(["a"])):
        with pytest.raises(ValidationError):
            Embedding(vector=bad, space="s")
    with pytest.raises(ValidationError):
        Embedding(vector=numpy.ones(2), space="")


def _rows(**changes: object) -> EmbeddingRows:
    """Three rows of size 2, the second without an embedding."""
    gone = [numpy.nan, numpy.nan]
    fields: dict[str, object] = {
        "vectors": numpy.array([[1, 0], gone, [0, 1]], dtype=numpy.float32),
        "missing": (None, "too-small", None),
        "space": "model@abc",
    }
    return EmbeddingRows.model_validate(fields | changes)


@pytest.mark.logic
def test_embedding_rows_keep_the_place_of_a_row_without_an_embedding() -> None:
    """The rows stay float32 and in order, a missing one says why, and there may be no row at all."""
    held = _rows()
    assert held.format == "embedding-rows@1.0" and held.vectors.dtype == numpy.float32
    assert not held.vectors.flags.writeable
    assert cast(EmbeddingRows, from_wire_form(wire_form(held))) == held
    assert digest_of(held) != digest_of(_rows(missing=(None, "too-short", None)))
    none = _rows(vectors=numpy.zeros((0, 2), dtype=numpy.float32), missing=())
    assert cast(EmbeddingRows, from_wire_form(wire_form(none))).vectors.shape == (0, 2)


@pytest.mark.logic
@pytest.mark.parametrize(
    "changes",
    [
        {"missing": (None, None, None)},
        {"missing": (None, "too-small", "too-small")},
        {"missing": (None, "too-small")},
        {"missing": (None, "", None)},
        {"vectors": [[1.0, 0.0], [numpy.nan, 1.0], [0.0, 1.0]]},
        {"vectors": [[1.0, 0.0], [numpy.nan, numpy.nan], [numpy.inf, 1.0]]},
        {"vectors": [1.0, numpy.nan, 1.0]},
        {"vectors": numpy.zeros((0, 0)), "missing": ()},
        {"vectors": [[1.0, 0.0], [numpy.nan, numpy.nan], [0.0, 0.0]]},
        {"space": ""},
    ],
)
def test_embedding_rows_refuse_a_row_that_is_not_whole_or_not_explained(changes: dict[str, object]) -> None:
    """A row is an embedding, or it is NaN throughout and `missing` names the cause: never both, and never neither."""
    with pytest.raises(ValidationError):
        _rows(**changes)


@pytest.mark.logic
def test_embedding_rows_print_as_one_line() -> None:
    """The line has the rows, the size, the missing rows by cause and the space, and grows with no row."""
    assert str(_rows()) == repr(_rows())
    assert str(_rows()) == "EmbeddingRows: 3 rows of 2 numbers, 1 without an embedding (too-small 1), space 'model@abc'"
    many = _rows(vectors=numpy.ones((5000, 2)), missing=(None,) * 5000)
    assert str(many) == "EmbeddingRows: 5000 rows of 2 numbers, 0 without an embedding, space 'model@abc'"


@pytest.mark.logic
def test_one_embedding_reads_as_one_row() -> None:
    """What takes `Embedded` reads both types alike, and nothing else is one."""
    one = Embedding(vector=[1.0, 2.0], space="s")
    assert one.vectors.tolist() == [[1.0, 2.0]] and one.missing == (None,)
    assert isinstance(one, Embedded) and isinstance(_rows(), Embedded) and not isinstance(_layers(), Embedded)
    assert not {"vectors", "missing"} & set(wire_form(one))


@pytest.mark.logic
def test_intervals_are_columnar_spans() -> None:
    """Columns have equal length, integer times and no negative durations."""
    iv = Intervals(
        start_ns=numpy.array([0, 10]),
        end_ns=numpy.array([5, 10]),
        label=numpy.array(["a", "b"]),
        clock_id="c",
        time_step_ns=STEP,
    )
    assert (
        iv.format == "intervals@3.0" and iv.values is None and iv.value_names == () and iv.start_ns.dtype == numpy.int64
    )
    for start, end, label in (
        ([0, 10], [5, 9], ["a", "b"]),
        ([0, 10], [5], ["a", "b"]),
        ([0, 10], [5, 11], ["a"]),
        ([0.0, 1.0], [5, 11], ["a", "b"]),
    ):
        with pytest.raises(ValidationError):
            Intervals(
                start_ns=numpy.array(start),
                end_ns=numpy.array(end),
                label=numpy.array(label),
                clock_id="c",
                time_step_ns=STEP,
            )


def _spans(**fields: object) -> Intervals:
    base: dict[str, object] = {
        "start_ns": numpy.array([0, 10]),
        "end_ns": numpy.array([5, 20]),
        "label": numpy.array(["a", "b"]),
        "clock_id": "c",
        "time_step_ns": STEP,
    }
    return Intervals(**{**base, **fields})


@pytest.mark.logic
def test_intervals_carry_named_finite_value_columns_with_units() -> None:
    """One row per span, one column per name, a unit each; round trips on the wire and is read-only."""
    iv = _spans(
        values=numpy.array([[1.0, 2.0], [3.0, 4.5]]), value_names=("power", "rolloff"), value_units=("dB", "Hz")
    )
    assert iv.values is not None and iv.values.shape == (2, 2) and not iv.values.flags.writeable
    again = cast(Intervals, from_wire_form(wire_form(iv)))
    assert again == iv and again.value_names == ("power", "rolloff") and again.value_units == ("dB", "Hz")


@pytest.mark.logic
@pytest.mark.parametrize(
    "fields",
    [
        {"values": numpy.ones((3, 1)), "value_names": ("a",), "value_units": ("1",)},
        {"values": numpy.ones((2, 2)), "value_names": ("a",), "value_units": ("1",)},
        {"values": numpy.ones((2, 1)), "value_names": ("a",), "value_units": ()},
        {"values": numpy.ones((2, 2)), "value_names": ("a", "a"), "value_units": ("1", "1")},
        {"values": numpy.array([[1.0], [numpy.inf]]), "value_names": ("a",), "value_units": ("1",)},
        {"values": numpy.ones((2, 0)), "value_names": (), "value_units": ()},
        {"values": numpy.ones(2), "value_names": ("a",), "value_units": ("1",)},
        {"value_names": ("a",), "value_units": ("1",)},
        {"value_names": ("",), "values": numpy.ones((2, 1)), "value_units": ("1",)},
    ],
)
def test_value_columns_that_do_not_match_their_names_rows_or_finiteness_are_refused(fields: dict[str, object]) -> None:
    """A wrong row count, a missing name or unit, a repeated name, a NaN, no column or names alone are refused."""
    with pytest.raises(ValidationError):
        _spans(**fields)


@pytest.mark.logic
def test_events_are_columnar_instants() -> None:
    """Events have one time and label per row and an optional value column of the same length."""
    ev = Events(time_ns=numpy.array([3, 1]), label=numpy.array(["x", "y"]), value=None, clock_id="c", time_step_ns=STEP)
    assert ev.format == "events@2.0" and ev.value is None
    assert (
        Events(
            time_ns=numpy.array([1]),
            label=numpy.array(["x"]),
            value=numpy.array([2.0]),
            clock_id="c",
            time_step_ns=STEP,
        ).value
        is not None
    )
    for value in (numpy.array([1.0]), numpy.array([[1.0, 2.0]])):
        with pytest.raises(ValidationError):
            Events(
                time_ns=numpy.array([1, 2]), label=numpy.array(["x", "y"]), value=value, clock_id="c", time_step_ns=STEP
            )
    with pytest.raises(ValidationError):
        Events(time_ns=numpy.array([1, 2]), label=numpy.array(["x"]), value=None, clock_id="c", time_step_ns=STEP)


def _word(text: str, start: object, end: object, clock: str = "c", confidence: float | None = None) -> TranscriptNode:
    return TranscriptNode.model_validate(
        {"text": text, "span": {"start_ns": start, "end_ns": end, "clock_id": clock}, "confidence": confidence}
    )


@pytest.mark.logic
def test_transcript_word_spans_are_ns() -> None:
    """Word spans are integer nanoseconds on one clock; confidence is optional and lies in [0, 1]."""
    words = (_word("hello", 0, 400_000_000, confidence=0.9), _word("there", numpy.int64(500_000_000), 900_000_000))
    t = Transcript(
        segments=(TranscriptNode(text="hello there", children=words),),
        extent=Span(start_ns=0, end_ns=900_000_000, clock_id="c"),
        time_step_ns=STEP,
    )
    leaf = t.segments[0].children[1]
    assert leaf.span is not None and type(leaf.span.start_ns) is int and leaf.confidence is None
    assert t.format == "transcript@3.0"
    for start in (0.5, "0", True):
        with pytest.raises(ValidationError):
            _word("x", start, 10)
    with pytest.raises(ValidationError):
        _word("x", 0, 10, confidence=1.5)
    with pytest.raises(ValidationError, match="clock"):
        Transcript(
            segments=(TranscriptNode(text="a b", children=(_word("a", 0, 1), _word("b", 1, 2, "d"))),),
            extent=Span(start_ns=0, end_ns=2, clock_id="c"),
            time_step_ns=STEP,
        )
    assert Transcript(segments=(TranscriptNode(text="untimed"),)).segments[0].span is None


@pytest.mark.logic
def test_transcript_span_past_extent_refused() -> None:
    """A span outside the declared extent, either bound, is refused, as is a timed transcript with no extent."""
    words = (_word("hello", 100, 400_000_000), _word("there", 500_000_000, 900_000_000))
    node = TranscriptNode(text="hello there", children=words)

    def over(start: int, end: int) -> Transcript:
        return Transcript(segments=(node,), extent=Span(start_ns=start, end_ns=end, clock_id="c"), time_step_ns=STEP)

    assert over(100, 900_000_000).extent is not None
    with pytest.raises(ValidationError, match="outside the declared extent"):
        over(100, 899_999_999)
    with pytest.raises(ValidationError, match="outside the declared extent"):
        over(101, 900_000_000)
    with pytest.raises(ValidationError, match="declares its extent"):
        Transcript(segments=(node,), time_step_ns=STEP)
    assert Transcript(segments=()).extent is None


@pytest.mark.logic
def test_times_on_a_model_grid_declare_a_positive_integer_step() -> None:
    """A timed transcript, intervals and events declare `time_step_ns`, a positive integer; an untimed one may not."""
    node = TranscriptNode(text="a", children=(_word("a", 0, 10),))
    extent = Span(start_ns=0, end_ns=10, clock_id="c")
    with pytest.raises(ValidationError, match="declares its time_step_ns"):
        Transcript(segments=(node,), extent=extent)
    assert Transcript(segments=(TranscriptNode(text="untimed"),)).time_step_ns is None
    columns = {"label": numpy.array(["a"]), "clock_id": "c"}
    for step in (0, -20_000_000, 0.02, True, None):
        with pytest.raises(ValidationError):
            Transcript(segments=(node,), extent=extent, time_step_ns=step)
        with pytest.raises(ValidationError):
            Intervals(start_ns=[0], end_ns=[10], time_step_ns=step, **columns)
        with pytest.raises(ValidationError):
            Events(time_ns=[0], value=None, time_step_ns=step, **columns)


@pytest.mark.logic
def test_text_spans_within_text_bounds() -> None:
    """Character spans lie in `[0, length]` of the text they name, and their columns agree in length."""
    text = PlainText(content="call 555 0100")
    spans = TextSpans.over(text, start=[5], end=[13], label=["phone"], score=[0.8])
    assert (spans.text, spans.length, spans.format) == (text.identity, 13, "text-spans@1.0")
    assert text.content[spans.start[0] : spans.end[0]] == "555 0100"
    for start, end in (([5], [14]), ([-1], [3]), ([4], [3])):
        with pytest.raises(ValidationError):
            TextSpans.over(text, start=start, end=end, label=["phone"])
    with pytest.raises(ValidationError, match="length"):
        TextSpans.over(text, start=[0, 1], end=[1], label=["a"])
    none = numpy.array([], int)
    assert TextSpans.over(text, start=none, end=none, label=numpy.array([], str)).score is None


@pytest.mark.logic
def test_trials_pair_embeddings_with_a_label() -> None:
    """Trials pair row i of `first` with row i of `second`, labelled same or different, in one space."""
    a = numpy.array([[1.0, 0.0], [0.0, 1.0]])
    trials = Trials(first=a, second=a[::-1], same=[True, False], space="m")
    assert trials.same.dtype == numpy.bool_ and trials.format == "trials@1.0"
    for bad in ({"second": a[:1]}, {"same": [1, 0]}, {"same": [True]}, {"first": numpy.full((2, 2), numpy.nan)}):
        with pytest.raises(ValidationError):
            Trials.model_validate({"first": a, "second": a, "same": [True, False], "space": "m", **bad})


@pytest.mark.logic
def test_metric_names_value_unit_and_items() -> None:
    """A metric is a finite value with its unit over at least one item."""
    m = Metric(name="wer", value=0.125, unit="1", items=8)
    assert (m.name, m.value, m.unit, m.items, m.format) == ("wer", 0.125, "1", 8, "metric@2.0")
    for bad in ({"value": float("inf")}, {"items": 0}, {"items": 1.0}, {"unit": ""}):
        with pytest.raises(ValidationError):
            Metric.model_validate({"name": "wer", "value": 0.1, "unit": "1", "items": 1, **bad})


@pytest.mark.logic
def test_metric_ratio_parts_come_together() -> None:
    """A metric carries its numerator and denominator both or neither; a zero denominator has a zero numerator."""
    m = Metric(name="wer", value=0.5, unit="1", items=2, numerator=1, denominator=2)
    assert (m.numerator, m.denominator) == (1.0, 2.0)
    assert Metric(name="f", value=1.0, unit="1", items=1, numerator=0, denominator=0).denominator == 0.0
    for bad in (
        {"numerator": 1.0},
        {"denominator": 2.0},
        {"numerator": 1.0, "denominator": 0.0},
        {"numerator": 0.0, "denominator": -1.0},
    ):
        with pytest.raises(ValidationError):
            Metric.model_validate({"name": "wer", "value": 0.5, "unit": "1", "items": 2, **bad})


NAN_VALUES = {"value_names": ("a", "b"), "value_units": ("1", "Hz")}
ONE_ROW = {"start_ns": numpy.array([0]), "end_ns": numpy.array([5]), "label": numpy.array(["a"])}


@pytest.mark.logic
def test_a_nan_value_is_a_missing_reading_held_as_the_one_quiet_nan() -> None:
    """A NaN in a value column is kept, whatever its payload, and an infinity is still refused."""
    payload = numpy.array([[1.0, numpy.nan]])
    payload.view("<u8")[0, 1] = 0x7FF8_0000_0000_00FF
    held = _spans(values=payload, **ONE_ROW, **NAN_VALUES)
    plain = _spans(values=numpy.array([[1.0, numpy.nan]]), **ONE_ROW, **NAN_VALUES)
    assert held.values is not None and plain.values is not None
    assert numpy.isnan(held.values[0, 1]) and held.values[0, 0] == 1.0
    assert held.values.view("<u8")[0, 1] == plain.values.view("<u8")[0, 1]
    assert digest_of(held) == digest_of(plain)
    assert cast(Intervals, from_wire_form(wire_form(held))) == held
    with pytest.raises(ValidationError):
        _spans(values=numpy.array([[1.0, numpy.inf]]), **ONE_ROW, **NAN_VALUES)


@pytest.mark.logic
def test_a_missing_value_agrees_with_a_missing_value_and_not_with_a_number() -> None:
    """Two outputs agree where both are missing at the same cell, and differ where only one is."""

    def out(second: float) -> dict[str, object]:
        return {"features": wire_form(_spans(values=numpy.array([[1.0, second]]), **ONE_ROW, **NAN_VALUES))}

    thresholds = RunConfigFile.load().thresholds
    assert compare(out(numpy.nan), out(numpy.nan), thresholds).agree
    assert not compare(out(numpy.nan), out(2.0), thresholds).agree
    assert not compare(out(2.0), out(numpy.nan), thresholds).agree


def _layers(**changes: object) -> LayerEmbeddings:
    """Two layers of three frames of a four-dimensional embedding, one frame every 10 ns."""
    fields: dict[str, object] = {
        "states": numpy.arange(24, dtype=numpy.float32).reshape(2, 3, 4),
        "layers": (0, 12),
        "start_ns": [0, 10, 20],
        "end_ns": [10, 20, 25],
        "clock_id": "c",
        "time_step_ns": 10,
        "space": "model@abc",
    }
    return LayerEmbeddings.model_validate(fields | changes)


@pytest.mark.logic
def test_layer_embeddings_are_float32_frames_of_named_layers_on_a_clock() -> None:
    """The states keep their float32 dtype, are read-only, and round-trip on the wire as `layer-embeddings@1.0`."""
    held = _layers()
    assert held.format == "layer-embeddings@1.0" and held.states.dtype == numpy.float32
    assert not held.states.flags.writeable and held.layers == (0, 12)
    assert cast(LayerEmbeddings, from_wire_form(wire_form(held))) == held
    assert digest_of(held) != digest_of(_layers(layers=(0, 11)))


@pytest.mark.logic
@pytest.mark.parametrize(
    "changes",
    [
        {"states": numpy.ones((3, 4), dtype=numpy.float32)},
        {"states": numpy.ones((2, 3, 0), dtype=numpy.float32)},
        {"states": numpy.ones((2, 0, 4), dtype=numpy.float32), "start_ns": [], "end_ns": []},
        {"states": numpy.full((2, 3, 4), numpy.nan, dtype=numpy.float32)},
        {"states": numpy.full((2, 3, 4), numpy.inf, dtype=numpy.float32)},
        {"layers": (0,)},
        {"layers": (12, 0)},
        {"layers": (3, 3)},
        {"layers": (-1, 3)},
        {"start_ns": [0, 10], "end_ns": [10, 20]},
        {"end_ns": [10, 20]},
        {"end_ns": [10, 5, 25]},
        {"start_ns": [0, 20, 10], "end_ns": [10, 25, 25]},
        {"time_step_ns": 0},
        {"space": ""},
    ],
    ids=[
        "two-dimensional",
        "no-hidden",
        "no-frames",
        "nan",
        "inf",
        "fewer-layers",
        "descending",
        "repeated",
        "negative",
        "frames-differ-from-times",
        "ends-differ-from-starts",
        "end-before-start",
        "starts-unordered",
        "zero-step",
        "no-space",
    ],
)
def test_layer_embeddings_refuse_what_is_not_a_finite_stack_of_timed_frames(changes: dict[str, object]) -> None:
    """A stack must be 3-D and finite, with a layer index per layer, a span per frame, and ordered spans."""
    with pytest.raises(ValidationError):
        _layers(**changes)


@pytest.mark.logic
def test_layer_embeddings_compare_by_states_within_the_embedding_bound_and_by_layers_exactly() -> None:
    """States agree within the embedding threshold, layer indices and the space exactly, frames within one step."""
    thresholds = RunConfigFile.load().thresholds
    bound = thresholds.by_name["embedding"].atol

    def out(held: LayerEmbeddings) -> dict[str, object]:
        return {"layer_embeddings": wire_form(held)}

    base = _layers()
    nudged = base.states + numpy.float32(bound / 2)
    assert compare(out(base), out(_layers(states=nudged)), thresholds).agree
    assert not compare(out(base), out(_layers(states=base.states + numpy.float32(2 * bound))), thresholds).agree
    assert not compare(out(base), out(_layers(layers=(0, 11))), thresholds).agree
    assert not compare(out(base), out(_layers(space="other")), thresholds).agree
    assert compare(out(base), out(_layers(start_ns=[0, 10, 21])), thresholds).agree
    assert not compare(out(base), out(_layers(start_ns=[0, 10, 40], end_ns=[10, 20, 50])), thresholds).agree


@pytest.mark.logic
def test_layer_embeddings_hold_content_in_their_states() -> None:
    """The type's `holds` rule is its states: a stack of filled frames holds content, a form with none does not."""
    wire = wire_form(_layers())
    assert holds_content({"l": wire})
    assert not holds_content({"l": {**wire, "states": []}})


def _agreement(**changes: object) -> RecognizerAgreement:
    """One value measured over two spans, with why no error rate is predicted."""
    measures = Intervals(
        start_ns=numpy.array([0, 10]),
        end_ns=numpy.array([10, 30]),
        label=numpy.array(["a", "b"]),
        clock_id="c",
        time_step_ns=10,
        value_names=("disagreement",),
        value_units=("ratio",),
        values=numpy.array([[0.25], [numpy.nan]]),
    )
    fields = {"measures": measures, "estimate": Absent(cause_class="content", cause="no-verified-producer")}
    return RecognizerAgreement.model_validate(fields | changes)


@pytest.mark.logic
def test_a_recognizer_agreement_round_trips() -> None:
    """The measures and the reason are one value on the wire, on the spans' clock, and hold content."""
    held = _agreement()
    wire = wire_form(held)
    assert wire["format"] == "recognizer-agreement@1.0"
    assert cast(RecognizerAgreement, from_wire_form(wire)) == held
    assert holds_content({"e": wire}) and clocks_in(held) == {"c"}


@pytest.mark.logic
def test_a_recognizer_agreement_holds_no_predicted_error_rate() -> None:
    """Intervals, a number or nothing in place of the reason are refused."""
    for estimate in (_agreement().measures, 0.3, None):
        with pytest.raises(ValidationError):
            _agreement(estimate=estimate)


@pytest.mark.logic
def test_recognizer_agreements_compare_by_their_parts() -> None:
    """The measures and the reason are both compared."""
    thresholds = RunConfigFile.load().thresholds

    def agree(other: RecognizerAgreement) -> bool:
        return compare({"recording": wire_form(_agreement())}, {"recording": wire_form(other)}, thresholds).agree

    measures = _agreement().measures
    assert agree(_agreement())
    assert not agree(_agreement(estimate=Absent(cause_class="content", cause="unfitted")))
    assert not agree(_agreement(measures=measures.model_copy(update={"values": numpy.array([[0.5], [numpy.nan]])})))


@pytest.mark.logic
def test_a_transcript_is_the_text_its_segments_make() -> None:
    """A transcript is a `Text`: its segments in canonical form joined by one space, identified as that text."""
    transcript = Transcript(segments=(TranscriptNode(text="Hello there"), TranscriptNode(text="I am Sam")))
    assert isinstance(transcript, Text)
    assert transcript.content == "Hello there I am Sam"
    assert transcript.identity == PlainText(content="Hello there I am Sam").identity
    accented = Transcript(segments=(TranscriptNode(text="café"), TranscriptNode(text="ok")))
    assert accented.content == "café ok"
    assert Transcript(segments=()).content == ""
    assert "content" not in wire_form(transcript) and "identity" not in wire_form(transcript)


@pytest.mark.logic
def test_a_transcript_without_a_language_keeps_its_format_and_its_identity() -> None:
    """The field is written only when there is one, so every transcript stored before it keeps its key."""
    plain = Transcript(segments=(TranscriptNode(text="bonjour"),))
    wire = plain.model_dump(mode="json")
    assert wire["format"] == "transcript@3.0" and "language" not in wire
    named = Transcript(segments=(TranscriptNode(text="bonjour"),), language="fr")
    wire = named.model_dump(mode="json")
    assert (wire["format"], wire["language"]) == ("transcript@3.1", "fr")
    assert Transcript.model_validate(wire) == named and named != plain


@pytest.mark.logic
def test_transcript_node_scores_are_optional_and_bump_the_format_only_when_present() -> None:
    """The new scores default to None and are not written out; a scored node is `transcript@3.2`."""
    plain = Transcript(segments=(TranscriptNode(text="bonjour"),))
    wire = plain.model_dump(mode="json")
    assert wire["format"] == "transcript@3.0"
    assert "no_speech_prob" not in wire["segments"][0] and "token_entropy" not in wire["segments"][0]
    assert plain.segments[0].no_speech_prob is None and plain.segments[0].token_entropy is None

    scored = Transcript(
        segments=(TranscriptNode(text="bonjour", no_speech_prob=0.02, token_entropy=0.8),), language="fr"
    )
    wire = scored.model_dump(mode="json")
    assert wire["format"] == "transcript@3.2"
    assert wire["segments"][0]["no_speech_prob"] == 0.02 and wire["segments"][0]["token_entropy"] == 0.8
    assert from_wire_form(wire_form(scored)) == scored
    assert scored != plain

    nested = Transcript(segments=(TranscriptNode(text="a b", children=(TranscriptNode(text="a", token_entropy=1.5),)),))
    assert nested.format == "transcript@3.2"

    old: dict[str, Any] = {
        "format": "transcript@3.0",
        "segments": [{"text": "hi", "span": None, "confidence": None, "children": []}],
        "extent": None,
        "time_step_ns": None,
    }
    read = cast(Transcript, from_wire_form(old))
    assert read.segments[0].no_speech_prob is None and read.segments[0].token_entropy is None
    assert from_wire_form(wire_form(read)) == read
    assert "no_speech_prob" not in read.model_dump(mode="json")["segments"][0]

    for bad in (
        {"no_speech_prob": 1.5},
        {"no_speech_prob": -0.1},
        {"token_entropy": -0.1},
        {"token_entropy": float("nan")},
    ):
        with pytest.raises(ValidationError):
            TranscriptNode(text="x", **bad)


@pytest.mark.logic
@pytest.mark.parametrize("language", ["", "f", "klingon", "fr1"])
def test_a_transcripts_language_is_an_iso_639_code(language: str) -> None:
    """Two or three letters; `und` is one of them. Another word is refused with what to give."""
    with pytest.raises(ValueError, match="give its ISO 639 code, such as 'en'"):
        Transcript(segments=(), language=language)
    assert Transcript(segments=(), language="und").language == "und"


@pytest.mark.logic
@pytest.mark.parametrize(
    ("given", "held"),
    [("FR", "fr"), ("French", "fr"), ("fr-CA", "fr"), ("fr_CA", "fr"), ("FRA-ca", "fr"), ("zh-Hant-TW", "zh")]
    + [
        (" yue ", "yue"),
        ("Haitian Creole", "ht"),
        ("M\u0101ori", "mi"),
        ("jw", "jv"),
        ("zh-yue", "yue"),
        ("zh_yue_HK", "yue"),
        ("cmn-Hans-CN", "zh"),
        ("Filipino", "fil"),
    ],
)
def test_a_language_is_held_by_one_code_however_it_is_given(given: str, held: str) -> None:
    """Case, a region, a name in English, and a former code make no other language, and no other key."""
    named, plain = (Transcript(segments=(), language=code) for code in (given, held))
    assert named.language == held and named == plain
