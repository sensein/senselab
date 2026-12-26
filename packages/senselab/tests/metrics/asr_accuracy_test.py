"""`metrics.asr_accuracy_estimate` and `metrics.asr_accuracy_estimate_spans`: 1.x values, words, spans, the basis."""

import json
import math
from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.metrics.tasks import asr_accuracy, asr_accuracy_estimate, asr_accuracy_estimate_spans
from senselab.metrics.tasks._edits import edit_distance
from senselab.untimed import UNTIMED
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Annotation, Intervals, Transcript, TranscriptNode
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
GOLDEN = json.loads((Path(__file__).parent / "data" / "asr_accuracy_1x.json").read_text("utf-8"))
PACKAGED = asr_accuracy.packaged_calibration()
FITTED = {"primary_recognizer": PACKAGED.primary, "secondary_recognizer": PACKAGED.secondary}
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
    module = asr_accuracy_estimate_spans if "spans" in inputs else asr_accuracy_estimate
    wired = {port: wire_form(value) for port, value in inputs.items()}
    [result] = module.handle(module.load({}), [{"id": "a", "inputs": wired}], params or {})
    assert isinstance(result, dict)
    return result


def _outputs(inputs: dict[str, Any], params: dict[str, Any] | None = None) -> tuple[Intervals, Annotation]:
    result = _run(inputs, params)
    assert "outputs" in result, result
    estimate, basis = (from_wire_form(result["outputs"][port]) for port in ("estimate", "basis"))
    assert isinstance(estimate, Intervals)
    assert isinstance(basis, Annotation)
    return estimate, basis


def _rows(estimate: Intervals) -> list[dict[str, float]]:
    assert estimate.values is not None
    return [dict(zip(estimate.value_names, row, strict=True)) for row in estimate.values.tolist()]


@pytest.mark.logic
@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: f"{len(c['primary'])}-words-{GOLDEN['cases'].index(c)}")
def test_estimates_equal_1x(case: dict[str, Any]) -> None:
    """Every measure and estimate, whole and by span, is what 1.x computed on the same words."""
    inputs = {"primary": timed(case["primary"]), "secondary": timed(case["secondary"])}
    whole, _ = _outputs(inputs)
    by_span, _ = _outputs(inputs | {"spans": turns(*map(tuple, case["spans"]))})
    for estimate, expected in ((whole, [case["overall"]]), (by_span, case["by_span"])):
        assert list(estimate.value_names) == GOLDEN["columns"]
        wanted = numpy.array(expected, dtype=numpy.float64)
        assert estimate.values == pytest.approx(wanted, abs=1e-12, nan_ok=True)


@pytest.mark.logic
def test_packaged_calibration_holds_the_fitted_values() -> None:
    """The packaged values are those 1.x shipped, so the normalisation and fillers they were fitted with hold too."""
    assert PACKAGED.id == "crisperwhisper2-turbo_vs_qwen3-asr-1.7b_ami@1"
    assert PACKAGED.model_dump(mode="json", exclude={"name", "version", "primary", "secondary"}) == {
        "filler_words": ["uh", "um", "uhm", "umm", "er", "erm", "ah", "eh", "ehm", "hm", "hmm", "mm", "mhm"],
        "low_confidence_threshold": 0.45,
        "with_confidence": {
            "intercept": 0.0776,
            "disagreement": 0.8791,
            "one_minus_confidence": 0.1335,
            "residual_quantile": 0.831,
        },
        "confidence_free": {"intercept": 0.0833, "disagreement": 0.9267, "residual_quantile": 0.857},
        "interval_coverage": 0.8,
    }


@pytest.mark.logic
@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("Go.", ["go"]),
        ("[cough]", []),
        ("<unk> yes", ["yes"]),
        ("(maybe)", ["maybe"]),
        ("don't", ["don't"]),
        ("it’s", ["it", "s"]),
        ("well-known", ["well", "known"]),
        ("20 twenty colour", ["20", "twenty", "colour"]),
        ("[loud noise] so, uh, yes", ["so", "yes"]),
        ("", []),
    ],
)
def test_normalisation_is_the_fit_s(text: str, tokens: list[str]) -> None:
    """Brackets go with their contents, case and punctuation are dropped; numbers and spellings stay as written."""
    assert asr_accuracy.tokens(text, frozenset(PACKAGED.filler_words)) == tokens


@pytest.mark.logic
def test_fillers_are_no_disagreement() -> None:
    """Bracketed and plain fillers leave both sides; the one substitution remains."""
    estimate, _ = _outputs({"primary": timed(PRIMARY), "secondary": timed(SECONDARY)})
    [row] = _rows(estimate)
    assert (row["n_primary_words"], row["n_secondary_words"]) == (8, 8)
    assert row["inter_system_disagreement"] == pytest.approx(1 / 8)
    assert row["min_confidence"] == pytest.approx(0.3)
    assert row["low_confidence_fraction"] == pytest.approx(1 / 8)


@pytest.mark.logic
def test_a_calibration_without_fillers_keeps_them() -> None:
    """A calibration fitted with fillers kept, `filler_words` empty, counts the primary's plain `uh`."""
    calibration = PACKAGED.model_copy(update={"filler_words": ()}).model_dump(mode="json")
    estimate, _ = _outputs({"primary": timed(PRIMARY), "secondary": timed(SECONDARY)}, {"calibration": calibration})
    [row] = _rows(estimate)
    assert row["n_primary_words"] == 9
    assert row["inter_system_disagreement"] == pytest.approx(2 / 9)


@pytest.mark.logic
def test_spans_keep_their_rows_and_labels() -> None:
    """Each span is one row in the order given, with its label and times; the empty one has counts and no estimate."""
    spans = turns((2.5, 4.0), (0.0, 2.5), (10.0, 20.0), labels=["b", "a", "b"])
    estimate, _ = _outputs({"primary": timed(PRIMARY), "secondary": timed(SECONDARY), "spans": spans})
    second, first, empty = _rows(estimate)
    assert estimate.label.tolist() == ["b", "a", "b"]
    assert estimate.start_ns.tolist() == spans.start_ns.tolist() and estimate.clock_id == CLOCK
    assert first["inter_system_disagreement"] == pytest.approx(1 / 6)
    assert second["inter_system_disagreement"] == 0.0
    assert first["estimated_wer"] > second["estimated_wer"]
    assert empty["n_primary_words"] == empty["n_secondary_words"] == 0
    assert all(math.isnan(v) for k, v in empty.items() if not k.startswith("n_"))


@pytest.mark.logic
def test_a_word_is_in_the_span_holding_its_midpoint() -> None:
    """Spans are half open: a midpoint on a boundary belongs to the later span, and overlapping spans share words."""
    words = timed([("one", 0.0, 1.0), ("two", 0.5, 1.5)])
    estimate, _ = _outputs({"primary": words, "secondary": words, "spans": turns((0, 1), (1, 2), (0, 2))})
    assert [r["n_primary_words"] for r in _rows(estimate)] == [1, 1, 2]


@pytest.mark.logic
def test_no_spans_give_no_rows() -> None:
    """An empty set of spans has an estimate without rows, its columns named, and a basis."""
    estimate, basis = _outputs({"primary": timed(PRIMARY), "secondary": timed(SECONDARY), "spans": turns()})
    assert _rows(estimate) == [] and len(estimate.value_names) == len(GOLDEN["columns"])
    assert basis.producer == PACKAGED.id


@pytest.mark.logic
@pytest.mark.parametrize("missing", ["primary", "secondary"])
def test_spans_need_word_times(missing: str) -> None:
    """A transcript with text and no word times cannot be split over spans: a content fault naming the transcript."""
    inputs = {"primary": timed(PRIMARY), "secondary": timed(SECONDARY)} | {missing: untimed("so I think")}
    error = _run(inputs | {"spans": turns((0, 1))})["error"]
    assert isinstance(error, ContentFault)
    assert missing in str(error) and "think" not in str(error)


@pytest.mark.logic
def test_the_whole_estimate_needs_no_times() -> None:
    """Untimed transcripts are compared over all their words, on the untimed clock, without a confidence."""
    estimate, basis = _outputs({"primary": untimed("So I", "think."), "secondary": untimed("so I think")})
    [row] = _rows(estimate)
    assert row["inter_system_disagreement"] == 0.0 and row["n_primary_words"] == 3
    assert math.isnan(row["mean_confidence"])
    assert row["estimated_wer"] == pytest.approx(PACKAGED.confidence_free.intercept)
    assert estimate.clock_id == basis.span.clock_id == UNTIMED


@pytest.mark.logic
def test_no_words_give_no_estimate() -> None:
    """Two transcripts without words, or a primary without any, have counts and no estimated error rate."""
    nothing = Transcript(segments=())
    for secondary, words in ((nothing, 0), (untimed("yes"), 1)):
        [row] = _rows(_outputs({"primary": nothing, "secondary": secondary})[0])
        assert row["n_secondary_words"] == words
        assert math.isnan(row["estimated_wer"]) and math.isnan(row["estimated_wer_high"])


@pytest.mark.logic
@pytest.mark.parametrize(
    ("params", "label"),
    [
        ({}, "recognizers_undeclared"),
        ({"primary_recognizer": PACKAGED.primary}, "recognizers_undeclared"),
        (FITTED, "recognizers_as_fitted"),
        ({k: f"{v}@{'0' * 40}" for k, v in FITTED.items()}, "recognizers_as_fitted"),
        (FITTED | {"secondary_recognizer": "openai/whisper-tiny"}, "recognizers_not_as_fitted"),
        ({"secondary_recognizer": "openai/whisper-tiny"}, "recognizers_not_as_fitted"),
        (
            {"primary_recognizer": PACKAGED.secondary, "secondary_recognizer": PACKAGED.primary},
            "recognizers_not_as_fitted",
        ),
    ],
)
@pytest.mark.parametrize("by_span", [False, True])
def test_basis_names_the_calibration_and_whether_the_recognizers_match(
    params: dict[str, Any], label: str, by_span: bool
) -> None:
    """The basis carries the calibration's id and coverage and compares the declared recognisers to the fitted pair."""
    inputs: dict[str, Any] = {"primary": timed(PRIMARY), "secondary": timed(SECONDARY)}
    _, basis = _outputs(inputs | ({"spans": turns((0, 1))} if by_span else {}), params)
    assert (basis.producer, basis.label, basis.value) == (PACKAGED.id, label, PACKAGED.interval_coverage)


@pytest.mark.logic
def test_a_callers_calibration_is_used_and_named() -> None:
    """A calibration given as a param replaces the packaged one in the estimate and in the basis."""
    own = PACKAGED.model_dump(mode="json") | {"name": "interviews", "version": 3, "primary": "org/a", "secondary": "b"}
    own["confidence_free"] = {"intercept": 0.5, "disagreement": 0.0, "residual_quantile": 1.0}
    inputs = {"primary": untimed("a b c d"), "secondary": untimed("a b c d")}
    params = {"calibration": own, "primary_recognizer": "org/a", "secondary_recognizer": "b"}
    estimate, basis = _outputs(inputs, params)
    [row] = _rows(estimate)
    assert (row["estimated_wer"], row["estimated_wer_low"], row["estimated_wer_high"]) == (0.5, 0.0, 1.0)
    assert (basis.producer, basis.label) == ("interviews@3", "recognizers_as_fitted")


@pytest.mark.logic
@pytest.mark.parametrize(
    "change",
    [
        {"filler_words": ["Uh"]},
        {"filler_words": ["you know"]},
        {"low_confidence_threshold": 1.5},
        {"interval_coverage": 1.0},
        {"confidence_free": {"intercept": 0.1, "disagreement": 0.9, "residual_quantile": -1.0}},
        {"confidence_free": {"intercept": float("nan"), "disagreement": 0.9, "residual_quantile": 1.0}},
        {"derivation": "text"},
    ],
)
def test_a_malformed_calibration_is_refused(change: dict[str, Any]) -> None:
    """A filler that normalisation never gives, a value out of range or an unknown key is refused as params."""
    with pytest.raises(ValidationError):
        asr_accuracy.AsrAccuracyParams.model_validate({"calibration": PACKAGED.model_dump(mode="json") | change})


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
        if "asr-accuracy" in name or "asr_accuracy" in name
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """Both tasks and their backends satisfy the generated contract."""
    case()
