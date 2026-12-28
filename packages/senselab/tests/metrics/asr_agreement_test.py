"""`metrics.asr_agreement`: the 1.x values, words, spans, and that no error rate is ever predicted."""

import json
import math
from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.metrics.tasks import _agreement, asr_agreement
from senselab.metrics.tasks._edits import edit_distance
from senselab.untimed import UNTIMED
from senselab.words import tokens
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals, RecognizerAgreement, Transcript, TranscriptNode
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
GOLDEN = json.loads((Path(__file__).parent / "data" / "asr_agreement_1x.json").read_text("utf-8"))
NO_VERIFIED_PRODUCER = Absent(cause_class="content", cause="no-verified-producer")
NOT_REQUESTED = Absent(cause_class="content", cause="not-requested")
CLOCK = "clock"
STEP_NS = 1  # invariant: times written in seconds and rounded to whole ns lie on a 1 ns grid

PRIMARY = [
    ("So", 0.0, 0.3, 0.9),
    ("[UM]", 0.4, 0.6, 0.6),
    ("I", 0.7, 0.8, 0.95),
    ("think,", 0.8, 1.1, 0.9),
    ("uh,", 1.2, 1.4, 0.7),
    ("we", 1.5, 1.6, 0.9),
    ("should", 1.6, 1.9, 0.8),
    ("go.", 1.9, 2.2, 0.3),
    ("Yes", 3.0, 3.3, 0.9),
    ("please", 3.3, 3.8, 0.9),
]
SECONDARY = [
    ("so", 0.0, 0.3, None),
    ("I", 0.7, 0.8, None),
    ("think", 0.8, 1.1, None),
    ("we", 1.5, 1.6, None),
    ("should", 1.6, 1.9, None),
    ("gone", 1.9, 2.2, None),
    ("yes", 3.0, 3.3, None),
    ("please", 3.3, 3.8, None),
]


def _ns(seconds: float) -> int:
    return round(seconds * 1e9)


def _span(start: float, end: float) -> Span:
    return Span(start_ns=_ns(start), end_ns=_ns(end), clock_id=CLOCK)


def timed(rows: list[Any], extent_s: float = 1000.0) -> Transcript:
    """Return a one-segment transcript of the words `(text, start_s, end_s[, confidence])`."""
    children = tuple(
        TranscriptNode(text=r[0], span=_span(r[1], r[2]), confidence=r[3] if len(r) > 3 else None) for r in rows
    )
    segment = TranscriptNode(text=" ".join(r[0] for r in rows), children=children)
    return Transcript(segments=(segment,), extent=_span(0.0, extent_s), time_step_ns=STEP_NS)


def untimed(*texts: str) -> Transcript:
    """Return a transcript of one untimed segment, with no words, per text."""
    return Transcript(segments=tuple(TranscriptNode(text=t) for t in texts))


def turns(*rows: tuple[float, float], labels: list[str] | None = None, clock: str = CLOCK) -> Intervals:
    """Return the spans `(start_s, end_s)`."""
    return Intervals(
        start_ns=numpy.array([_ns(s) for s, _ in rows], dtype=numpy.int64),
        end_ns=numpy.array([_ns(e) for _, e in rows], dtype=numpy.int64),
        label=numpy.array(labels or ["a"] * len(rows), dtype=str),
        clock_id=clock,
        time_step_ns=STEP_NS,
    )


def _run(inputs: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
    given = {"resolution": "spans" if "spans" in inputs else "recording"} | (params or {})
    wired = {port: wire_form(value) for port, value in ({"spans": NOT_REQUESTED} | inputs).items()}
    [result] = asr_agreement.handle(asr_agreement.load({}), [{"id": "a", "inputs": wired}], given)
    assert isinstance(result, dict)
    return result


def _output(inputs: dict[str, Any], params: dict[str, Any] | None = None) -> RecognizerAgreement:
    """Return the requested output; whatever the inputs and params, it predicts no error rate."""
    result = _run(inputs, params)
    assert "outputs" in result, result
    asked, other = ("by_span", "recording") if "spans" in inputs else ("recording", "by_span")
    outputs = {port: from_wire_form(form) for port, form in result["outputs"].items()}
    assert outputs.keys() == {asked, other} and outputs[other] == NOT_REQUESTED
    found = outputs[asked]
    assert isinstance(found, RecognizerAgreement)
    assert found.estimate == NO_VERIFIED_PRODUCER
    return found


def _rows(found: RecognizerAgreement) -> list[dict[str, float]]:
    """Return each span's measures by name."""
    assert found.measures.values is not None
    return [dict(zip(found.measures.value_names, row, strict=True)) for row in found.measures.values.tolist()]


@pytest.mark.logic
@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: f"{len(c['primary'])}-words-{GOLDEN['cases'].index(c)}")
def test_measures_equal_1x(case: dict[str, Any]) -> None:
    """Every measure, whole and by span, is what 1.x computed on the same words."""
    inputs = {"primary": timed(case["primary"]), "secondary": timed(case["secondary"])}
    whole = _output(inputs)
    by_span = _output(inputs | {"spans": turns(*map(tuple, case["spans"]))})
    for found, expected in ((whole, [case["overall"]]), (by_span, case["by_span"])):
        rows = _rows(found)
        assert all(list(row) == GOLDEN["columns"] for row in rows)
        values = numpy.array([list(row.values()) for row in rows], dtype=numpy.float64)
        assert values == pytest.approx(numpy.array(expected, dtype=numpy.float64), abs=1e-12, nan_ok=True)


@pytest.mark.logic
def test_the_packaged_defaults_are_1x_s() -> None:
    """The fillers and the threshold a call without them uses are those 1.x shipped."""
    assert _agreement.AsrAgreementParams().model_dump(mode="json") == {
        "resolution": "recording",
        "filler_words": ["uh", "um", "uhm", "umm", "er", "erm", "ah", "eh", "ehm", "hm", "hmm", "mm", "mhm"],
        "low_confidence_threshold": 0.45,
    }


@pytest.mark.logic
@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("Go.", ["go"]),
        ("[cough]", []),
        ("<unk> yes", ["yes"]),
        ("(maybe)", ["maybe"]),
        ("don't", ["don't"]),
        ("well-known", ["well", "known"]),
        ("20 twenty colour", ["20", "twenty", "colour"]),
        ("[loud noise] so, uh, yes", ["so", "yes"]),
        ("", []),
    ],
)
def test_normalisation_is_1x_s(text: str, words: list[str]) -> None:
    """Brackets go with their contents, case and punctuation are dropped; numbers and spellings stay as written."""
    assert tokens(text, frozenset(_agreement.packaged()["filler_words"])) == words


@pytest.mark.logic
@pytest.mark.parametrize(
    ("primary", "secondary", "words", "edits"),
    [("它 很好。", "它很坏", 3, 1), ("don’t go", "don't go", 2, 0), ("हिन्दी में", "हिन्दी में", 2, 0)],
)
def test_words_differ_from_1x_s_where_1x_cut_or_joined_them(
    primary: str, secondary: str, words: int, edits: int
) -> None:
    """A letter of a script without spaces is a word, a curly apostrophe is an apostrophe, a vowel sign cuts nothing."""
    [row] = _rows(_output({"primary": untimed(primary), "secondary": untimed(secondary)}))
    assert (row["n_primary_words"], row["n_secondary_words"]) == (words, words)
    assert row["inter_system_disagreement"] == edits / words


@pytest.mark.logic
def test_fillers_are_no_disagreement() -> None:
    """Bracketed and plain fillers leave both sides; the one substitution remains."""
    found = _output({"primary": timed(PRIMARY), "secondary": timed(SECONDARY)})
    [row] = _rows(found)
    assert (row["n_primary_words"], row["n_secondary_words"]) == (8, 8)
    assert row["inter_system_disagreement"] == pytest.approx(1 / 8)
    assert row["min_confidence"] == pytest.approx(0.3)
    assert row["low_confidence_fraction"] == pytest.approx(1 / 8)


@pytest.mark.logic
def test_fillers_are_kept_when_none_are_named() -> None:
    """With no `filler_words` the primary's plain `uh` counts as a word."""
    [row] = _rows(_output({"primary": timed(PRIMARY), "secondary": timed(SECONDARY)}, {"filler_words": []}))
    assert row["n_primary_words"] == 9
    assert row["inter_system_disagreement"] == pytest.approx(2 / 9)


@pytest.mark.logic
def test_the_threshold_decides_which_confidences_are_low() -> None:
    """A word counts as low below the threshold and not at it."""
    inputs = {"primary": timed(PRIMARY), "secondary": timed(SECONDARY)}
    for threshold, low in ((0.3, 0), (0.31, 1), (0.9, 2)):
        [row] = _rows(_output(inputs, {"low_confidence_threshold": threshold}))
        assert row["low_confidence_fraction"] == pytest.approx(low / 8)


@pytest.mark.logic
def test_spans_keep_their_rows_and_labels() -> None:
    """Each span is one row in the order given, with its label and times; the empty one has counts and no ratios."""
    spans = turns((2.5, 4.0), (0.0, 2.5), (10.0, 20.0), labels=["b", "a", "b"])
    found = _output({"primary": timed(PRIMARY), "secondary": timed(SECONDARY), "spans": spans})
    second, first, empty = _rows(found)
    assert found.measures.label.tolist() == ["b", "a", "b"]
    assert found.measures.start_ns.tolist() == spans.start_ns.tolist() and found.measures.clock_id == CLOCK
    assert first["inter_system_disagreement"] == pytest.approx(1 / 6)
    assert second["inter_system_disagreement"] == 0.0
    assert empty["n_primary_words"] == empty["n_secondary_words"] == 0
    assert all(math.isnan(v) for k, v in empty.items() if not k.startswith("n_"))


@pytest.mark.logic
def test_a_word_is_in_the_span_holding_its_midpoint() -> None:
    """Spans are half open: a midpoint on a boundary belongs to the later span, and overlapping spans share words."""
    words = timed([("one", 0.0, 1.0), ("two", 0.5, 1.5)])
    found = _output({"primary": words, "secondary": words, "spans": turns((0, 1), (1, 2), (0, 2))})
    assert [r["n_primary_words"] for r in _rows(found)] == [1, 1, 2]


@pytest.mark.logic
def test_no_spans_give_no_rows() -> None:
    """An empty set of spans gives measures without rows, their columns named."""
    found = _output({"primary": timed(PRIMARY), "secondary": timed(SECONDARY), "spans": turns()})
    assert _rows(found) == []
    assert list(found.measures.value_names) == GOLDEN["columns"]


@pytest.mark.logic
def test_absent_spans_leave_the_output_by_span_absent() -> None:
    """Spans upstream could not give are why nothing is measured over them: their `Absent` is the output."""
    silent = Absent(cause_class="content", cause="no-speech", source="vad")
    result = _run({"primary": timed(PRIMARY), "secondary": timed(SECONDARY), "spans": silent})
    assert from_wire_form(result["outputs"]["by_span"]) == silent
    assert from_wire_form(result["outputs"]["recording"]) == NOT_REQUESTED


@pytest.mark.logic
@pytest.mark.parametrize("source", [None, "upstream"])
def test_spans_that_were_not_requested_are_refused_when_asked_for(source: str | None) -> None:
    """The `spans` a call for the whole recording gives are no spans to measure over: a content fault says the fix."""
    inputs = {
        "primary": timed(PRIMARY),
        "secondary": timed(SECONDARY),
        "spans": NOT_REQUESTED.model_copy(update={"source": source}),
    }
    error = _run(inputs)["error"]
    assert isinstance(error, ContentFault)
    assert "give spans or use resolution=recording" in str(error)


@pytest.mark.logic
def test_given_spans_are_not_read_for_the_whole_recording() -> None:
    """The resolution decides the output, not whether spans were wired."""
    inputs = {"primary": timed(PRIMARY), "secondary": timed(SECONDARY), "spans": turns((0, 1))}
    outputs = _run(inputs, {"resolution": "recording"})["outputs"]
    assert from_wire_form(outputs["by_span"]) == NOT_REQUESTED
    assert from_wire_form(outputs["recording"]) == _output({k: v for k, v in inputs.items() if k != "spans"})


@pytest.mark.logic
@pytest.mark.parametrize("missing", ["primary", "secondary"])
def test_spans_need_word_times(missing: str) -> None:
    """A transcript with text and no word times cannot be split over spans: a content fault naming the transcript."""
    inputs = {"primary": timed(PRIMARY), "secondary": timed(SECONDARY)} | {missing: untimed("so I think")}
    error = _run(inputs | {"spans": turns((0, 1))})["error"]
    assert isinstance(error, ContentFault)
    assert missing in str(error) and "think" not in str(error)


@pytest.mark.logic
def test_the_whole_recording_needs_no_times() -> None:
    """Untimed transcripts are compared over all their words, on the untimed clock, without a confidence."""
    found = _output({"primary": untimed("So I", "think."), "secondary": untimed("so I think")})
    [row] = _rows(found)
    assert row["inter_system_disagreement"] == 0.0 and row["n_primary_words"] == 3
    assert math.isnan(row["mean_confidence"])
    assert found.measures.clock_id == UNTIMED


@pytest.mark.logic
def test_no_words_give_no_ratios() -> None:
    """Two transcripts without words, or a primary without any, have counts and no disagreement over nothing."""
    nothing = Transcript(segments=())
    for secondary, words in ((nothing, 0), (untimed("yes"), 1)):
        [row] = _rows(_output({"primary": nothing, "secondary": secondary}))
        assert row["n_secondary_words"] == words
        assert math.isnan(row["mean_confidence"])
        assert math.isnan(row["inter_system_wer"]) == (words == 0)


_WORDS = st.lists(
    st.tuples(
        st.sampled_from(["yes", "no", "uh", "[cough]", "", "twenty"]),
        st.integers(0, 9).map(float),
        st.just(10.0),
        st.none() | st.floats(0, 1),
    ),
    max_size=6,
)


@pytest.mark.logic
@given(
    primary=_WORDS,
    secondary=_WORDS,
    spans=st.none() | st.lists(st.integers(0, 5).map(lambda s: (float(s), s + 5.0)), max_size=3),
    fillers=st.lists(st.sampled_from(["uh", "yes"]), unique=True),
    threshold=st.floats(0, 1),
)
def test_no_input_gives_an_estimate(
    primary: list[Any],
    secondary: list[Any],
    spans: list[tuple[float, float]] | None,
    fillers: list[str],
    threshold: float,
) -> None:
    """Whatever is given, at either resolution, the measures come with the reason and no predicted column."""
    inputs: dict[str, Any] = {"primary": timed(primary), "secondary": timed(secondary)}
    inputs |= {} if spans is None else {"spans": turns(*spans)}
    found = _output(inputs, {"filler_words": fillers, "low_confidence_threshold": threshold})
    assert found.estimate == NO_VERIFIED_PRODUCER
    assert list(found.measures.value_names) == GOLDEN["columns"]


@pytest.mark.logic
def test_no_param_or_output_type_admits_an_estimate() -> None:
    """Every param is one the property above varies, and the type of both outputs holds only an `Absent` estimate."""
    assert set(_agreement.AsrAgreementParams.model_fields) == {
        "resolution",
        "filler_words",
        "low_confidence_threshold",
    }
    assert set(asr_agreement.AsrAgreement.outputs.values()) == {RecognizerAgreement}
    assert RecognizerAgreement.model_fields["estimate"].annotation is Absent


@pytest.mark.logic
@pytest.mark.parametrize(
    "params",
    [
        {"filler_words": ["Uh"]},
        {"filler_words": ["you know"]},
        {"low_confidence_threshold": 1.5},
        {"primary_recognizer": {"model": "org/model"}},
    ],
)
def test_malformed_params_are_refused(params: dict[str, Any]) -> None:
    """A filler that normalisation never gives, a value out of range or an unknown param is refused."""
    with pytest.raises(ValidationError):
        _agreement.AsrAgreementParams.model_validate(params)


def _brute(first: list[str], second: list[str]) -> int:
    row = list(range(len(second) + 1))
    for i, a in enumerate(first, start=1):
        above, row = row, [i]
        for j, b in enumerate(second, start=1):
            row.append(min(above[j] + 1, row[-1] + 1, above[j - 1] + (a != b)))
    return row[-1]


@pytest.mark.logic
@given(first=st.lists(st.sampled_from("abcd"), max_size=80), second=st.lists(st.sampled_from("abcd"), max_size=80))
def test_edit_distance_is_levenshtein(first: list[str], second: list[str]) -> None:
    """The bit-parallel distance is the textbook one, in both directions, past a machine word."""
    assert edit_distance(first, second) == edit_distance(second, first) == _brute(first, second)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if "asr-agreement" in name or "asr_agreement" in name
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()
