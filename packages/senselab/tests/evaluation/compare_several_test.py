"""`compare` with several metrics, the counts behind a score, and what a failed recording counts for."""

from typing import Any

import numpy
import pytest
from senselab.evaluation import CompareSettings, Comparisons, Resampling, compare
from senselab.metrics.tasks import span_f1
from senselab_core.kernel.results import Metric, TextSpans
from senselab_core.kernel.signals import PlainText
from senselab_core.runtime.execution.executor import FaultRecord

import senselab as sl

pytestmark = pytest.mark.logic

TEXTS = {"r0": "a b c d", "r1": "e f", "r2": "g h"}
RECORDINGS = sl.Dataset.from_records(
    {"id": i, "entities": {"speaker": i}, "inputs": {"text": t}} for i, t in TEXTS.items()
)
FEW = CompareSettings(intervals=Resampling(min_groups=2, min_differing=0, draws=50))


def _found(reference: str, output: str) -> Metric:
    wanted = reference.split()
    hits = sum(word in output.split() for word in wanted)
    return Metric(
        name="found", value=hits / len(wanted), unit="ratio", items=1, numerator=hits, denominator=len(wanted)
    )


def _length(reference: str, output: str) -> float:
    return float(len(output) - len(reference))


def _breaks(text: str) -> str:
    if text == TEXTS["r1"]:
        raise ValueError("broke")
    return text


def test_several_metrics_run_each_tool_once_and_each_is_the_comparison_by_itself() -> None:
    """The result of a metric in a mapping is what the same call with that metric alone gives."""
    calls: list[str] = []

    def echo(text: str) -> str:
        calls.append(text)
        return text

    both = compare({"echo": echo}, RECORDINGS, {"found": _found, "length": _length}, TEXTS, "speaker", FEW)
    assert isinstance(both, Comparisons) and len(calls) == len(TEXTS)
    alone = compare({"echo": echo}, RECORDINGS, _found, TEXTS, "speaker", FEW)
    assert (both.by_metric["found"].digest, str(both.by_metric["found"]).split("\n")[0]) == (
        alone.digest,
        str(alone).split("\n")[0],
    )
    assert "not adjusted" in str(both) and "not adjusted" in both.to_dict()["notes"][0]
    assert list(both.to_dict()["by_metric"]) == ["found", "length"]
    frame = both.to_frame("scores")
    assert list(frame.columns)[0] == "metric" and list(frame["metric"]) == ["found", "length"]


def test_no_metric_is_refused() -> None:
    """An empty mapping compares nothing."""
    with pytest.raises(ValueError, match="at least one metric"):
        compare({"a": TEXTS}, RECORDINGS, {}, TEXTS)


def test_a_score_gives_the_counts_it_is_the_ratio_of() -> None:
    """A metric of ratio parts has them summed in the score; a plain number has none."""
    both = compare({"a": TEXTS}, RECORDINGS, {"found": _found, "length": _length}, TEXTS, "speaker", FEW)
    [found], [length] = both.by_metric["found"].scores, both.by_metric["length"].scores
    assert (found.own_numerator, found.own_denominator, found.shared_numerator) == (8, 8, 8)
    assert (length.own_numerator, length.own_denominator) == (None, None)


def test_a_failed_recording_is_left_out_and_said_so_or_counted_as_nothing_found() -> None:
    """Only the tool's own fault counts as nothing found, never a fault of the machine."""
    down = FaultRecord(fault="infrastructure", type="NodeFailed", message="down", gap=False, charged=False)
    tools: dict[str, Any] = {"breaks": _breaks, "machine": {**TEXTS, "r1": down}}
    out = compare(tools, RECORDINGS, _found, TEXTS, "speaker", FEW)
    assert [(s.tool, s.own.items, s.own.value) for s in out.scores] == [("breaks", 2, 1.0), ("machine", 2, 1.0)]
    assert "left out" in str(out).split("Differences")[0]
    counted = FEW.model_copy(update={"failed": "nothing_found"})
    held = compare(tools, RECORDINGS, _found, TEXTS, "speaker", counted)
    breaks, machine = held.scores
    assert (breaks.own.items, breaks.own_numerator, breaks.own_denominator, breaks.failed) == (3, 6, 8, 1)
    assert machine.own.items == 2
    assert "counted as nothing found: breaks 1" in str(held) and held.digest != out.digest


def test_nothing_found_in_a_text_is_no_span_of_that_text() -> None:
    """Spans of a failed recording are empty over the reference's text."""
    text = "Dana met Lee"
    spans = TextSpans.over(
        PlainText(content=text),
        start=numpy.array([0, 9]),
        end=numpy.array([4, 12]),
        label=numpy.array(["PERSON", "PERSON"]),
    )
    rows = sl.Dataset.from_records([{"id": "d", "inputs": {"text": text}}])
    failed = FaultRecord(fault="content", type="Broke", message="broke", gap=False, charged=True)
    recall = sl.metrics.SpanF1(measure="recall", label="PERSON")
    counted = CompareSettings(failed="nothing_found")
    [score] = compare({"a": {"d": failed}}, rows, recall, {"d": spans}, settings=counted).scores
    assert (score.own.value, score.own_numerator, score.own_denominator) == (0.0, 0, 2)


def test_nothing_found_is_refused_where_there_is_no_empty_output() -> None:
    """A reference of numbers has no empty form, and it is said before a tool runs."""
    with pytest.raises(ValueError, match="nothing_found"):
        compare(
            {"a": {}}, RECORDINGS, _length, {i: 1.0 for i in TEXTS}, settings=CompareSettings(failed="nothing_found")
        )


@pytest.mark.parametrize(
    ("measure", "label", "parts"),
    [("f1", None, (4, 5)), ("recall", None, (2, 3)), ("precision", None, (2, 2)), ("recall", "loc", (1, 1))],
)
def test_span_f1_gives_each_measure_for_one_label_or_all(
    measure: str, label: str | None, parts: tuple[int, int]
) -> None:
    """Two of three reference spans are found, and both found spans are right."""
    text = "x" * 50
    reference = TextSpans.over(
        PlainText(content=text),
        start=numpy.array([0, 17, 36]),
        end=numpy.array([12, 32, 42]),
        label=numpy.array(["n", "n", "loc"]),
    )
    found = TextSpans.over(
        PlainText(content=text), start=numpy.array([0, 36]), end=numpy.array([12, 42]), label=numpy.array(["n", "loc"])
    )
    params = span_f1.SpanF1Params(measure=measure, label=label)
    metric = span_f1.score({"reference": reference, "hypothesis": found}, params)
    assert (metric.numerator, metric.denominator) == parts


def test_a_score_of_nothing_says_so_and_is_not_a_perfect_one() -> None:
    """A label nobody has, and the precision of a tool that finds nothing, have no value."""
    text = "Dana met Lee"
    spans = TextSpans.over(PlainText(content=text), start=numpy.array([0]), end=numpy.array([4]), label=["PERSON"])
    none = TextSpans.over(
        PlainText(content=text), start=numpy.array([], dtype=int), end=numpy.array([], dtype=int), label=[]
    )
    rows = sl.Dataset.from_records([{"id": "d", "inputs": {"text": text}}])
    for metric, given in (
        (sl.metrics.SpanF1(measure="recall", label="PERSO"), spans),
        (sl.metrics.SpanF1(measure="precision"), none),
    ):
        result = compare({"a": {"d": given}}, rows, metric, {"d": spans})
        assert result.scores[0].own.value is None and "nothing to count" in str(result).split("No interval")[0]


def test_tools_with_different_faults_counted_as_nothing_found_print() -> None:
    """One tool has only its own faults, another has a fault of the machine too."""
    down = FaultRecord(fault="infrastructure", type="NodeFailed", message="down", gap=False, charged=False)
    broke = FaultRecord(fault="content", type="Broke", message="broke", gap=False, charged=True)
    tools: dict[str, Any] = {"all": dict.fromkeys(TEXTS, broke), "some": {**TEXTS, "r0": broke, "r1": down}}
    counted = FEW.model_copy(update={"failed": "nothing_found"})
    printed = str(compare(tools, RECORDINGS, _found, TEXTS, "speaker", counted))
    assert "All tools together scored 2 of 3 recordings" in printed


def test_each_metric_reads_the_values_as_it_does_by_itself() -> None:
    """A function beside a task gets the text, not the transcript the task takes."""
    tools: dict[str, Any] = {"short": {i: t[:1] for i, t in TEXTS.items()}}
    both = compare(tools, RECORDINGS, {"wer": sl.metrics.Wer(), "length": _length}, TEXTS, "speaker", FEW)
    for name, metric in (("wer", sl.metrics.Wer()), ("length", _length)):
        assert both.by_metric[name].digest == compare(tools, RECORDINGS, metric, TEXTS, "speaker", FEW).digest


def test_a_measure_other_than_f1_and_a_label_are_printed() -> None:
    """The title says which share of which label it is."""
    text = "Dana met Lee"
    spans = TextSpans.over(PlainText(content=text), start=numpy.array([0]), end=numpy.array([4]), label=["PERSON"])
    rows = sl.Dataset.from_records([{"id": "d", "inputs": {"text": text}}])
    result = compare({"a": {"d": spans}}, rows, sl.metrics.SpanF1(measure="recall", label="PERSON"), {"d": spans})
    assert str(result).startswith("metrics.span_f1@1, recall of PERSON")
