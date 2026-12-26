"""`compare` with functions, given outputs and a metric function: what is counted, pooled, paired and ordered."""

import math
from collections.abc import Mapping
from typing import Any

import pytest
from senselab.evaluation import CompareSettings, Comparison, Tool, compare
from senselab.evaluation.resampling import Resampling
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import Metric
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.results import NotRun

import senselab as sl

pytestmark = pytest.mark.logic

TEXTS = {"r0": "a b c d", "r1": "e f", "r2": "g h", "r3": "i j"}
SPEAKERS = {"r0": "ann", "r1": "ann", "r2": "bob", "r3": "bob"}
FEW = CompareSettings(intervals=Resampling(min_groups=2, draws=200))
RECORDINGS = sl.Dataset.from_records(
    {"id": i, "entities": {"speaker": SPEAKERS[i]}, "inputs": {"text": t}, "sidecar": {"site": i[-1]}}
    for i, t in TEXTS.items()
)


def _errors(reference: str, output: str) -> Metric:
    wrong = sum(r != o for r, o in zip(reference.split(), output.split(), strict=True))
    words = len(reference.split())
    return Metric(name="errors", value=wrong / words, unit="ratio", items=words, numerator=wrong, denominator=words)


def _says(**changed: object) -> dict[str, object]:
    return {**TEXTS, **changed}


def _compare(tools: Mapping[str, Any], **given: Any) -> Comparison:  # noqa: ANN401 - arguments of `compare`
    return compare(
        tools, RECORDINGS, metric=_errors, **{"references": TEXTS, "group": "speaker", "settings": FEW, **given}
    )


def test_scores_pool_as_the_ratio_of_sums_with_an_interval_over_groups() -> None:
    """One wrong word of ten is .1 though its recording's rate is .25; the bounds are the two speakers' own rates."""
    result = _compare({"given": _says(r0="x b c d"), "echo": lambda text: text})
    given, echo = result.scores
    assert (given.tool, given.scored, given.groups) == ("given", 4, 2) and given.value == pytest.approx(0.1)
    assert (given.low, given.high) == pytest.approx((0.0, 1 / 6)) and (echo.value, echo.high) == (0.0, 0.0)
    assert [(i.item, i.group, i.value, i.numerator, i.denominator) for i in result.items if i.tool == "given"] == [
        ("r0", "ann", 0.25, 1, 4),
        ("r1", "ann", 0, 0, 2),
        ("r2", "bob", 0, 0, 2),
        ("r3", "bob", 0, 0, 2),
    ]


def test_every_way_to_give_no_value_is_counted_beside_the_score() -> None:
    """An exception, `None`, an absence, a fault, a job not run and an output without a reference each keep a row."""

    def fragile(text: str) -> str:
        if text == TEXTS["r1"]:
            raise RuntimeError("cannot read this one")
        return text

    given = {
        "r0": Absent(cause_class="content", cause="unfitted"),
        "r1": FaultRecord.gap_of("Lost", "gone"),
        "r2": NotRun("cancelled"),
        "vanished": "x",
    }
    references = {i: t for i, t in TEXTS.items() if i != "r3"}
    result = _compare({"fragile": fragile, "given": given}, references=references)
    fragile_row, given_row = result.scores
    assert (fragile_row.scored, fragile_row.failed, fragile_row.unscored) == (2, 1, 1)
    assert (given_row.absent, given_row.failed, given_row.not_run, given_row.missing) == (1, 1, 1, 1)
    assert given_row.value is None and given_row.faults == {"infrastructure": 1}
    [failed] = [i for i in result.items if i.tool == "fragile" and i.outcome == "failed"]
    assert (failed.item, failed.stage, failed.fault_type) == ("r1", "tool", "RuntimeError")
    assert "cannot read this one" in failed.message and "cannot read this one" in str(result)
    assert {t.tool: t.unused for t in result.tools} == {"fragile": 0, "given": 1}
    assert len(result.items) == 8


def test_a_value_the_metric_cannot_score_is_a_failure_of_that_item() -> None:
    """The metric's own error is kept with its stage, and the other items are scored."""
    [row] = (result := _compare({"given": _says(r2="too many words")})).scores
    [failed] = [i for i in result.items if i.outcome == "failed"]
    assert (row.scored, row.failed, failed.item, failed.stage) == (3, 1, "r2", "metric")


def test_a_failure_value_is_given_only_when_stated_and_weighs_as_the_recording() -> None:
    """A failed four-word recording at 1.0 adds four errors of ten words; without the setting it adds nothing."""
    tools = {"given": _says(r0=FaultRecord.gap_of("Lost", "gone"))}
    [left_out], [counted] = (
        _compare(tools, settings=FEW.model_copy(update={"failure_value": value})).scores for value in (None, 1.0)
    )
    assert (left_out.value, left_out.failed, left_out.valued) == (0.0, 1, 3)
    assert (counted.failed, counted.valued, counted.scored) == (1, 4, 3) and counted.value == pytest.approx(0.4)
    with pytest.raises(ValueError, match="failure_value"):
        _compare({**tools, "b": TEXTS}, references=None, settings=FEW.model_copy(update={"failure_value": 1.0}))


def test_a_difference_is_over_the_items_both_scored_with_the_same_draws() -> None:
    """Items one tool lacks are left out and counted; two tools with equal errors differ by exactly 0 in every draw."""
    half = _says(r0="x b c d", r2="x h")
    result = _compare({"a": half, "b": dict(half), "c": _says(r0=None)})
    ab, ac, bc = result.differences
    assert (ab.first, ab.second, ab.value, ab.low, ab.high, ab.items, ab.left_out) == ("a", "b", 0.0, 0.0, 0.0, 4, 0)
    assert (ac.items, ac.left_out) == (3, 1) and ac.value == pytest.approx(1 / 6) and bc.left_out == 1


def test_disagreements_come_first_and_need_no_reference() -> None:
    """Items are ordered by how far the tools' outputs are apart; one only one tool answered comes last, kept."""
    tools = {"a": TEXTS, "b": _says(r1="e x", r2="x x", r3=None)}
    result = _compare(tools, references=None)
    assert [(d.item, d.value) for d in result.disagreements] == [("r2", 1.0), ("r1", 0.5), ("r0", 0.0), ("r3", None)]
    assert [(d.compared, d.expected) for d in result.disagreements] == [(2, 2), (2, 2), (2, 2), (0, 2)]
    [pair] = result.agreement
    assert (pair.items, pair.left_out) == (3, 1) and pair.value == pytest.approx(3 / 8)
    assert not result.scores and not result.differences
    assert "Agreement is not accuracy" in str(result) and "score" not in str(result).lower()


def test_disagreements_of_a_metric_where_more_is_better_start_at_the_lowest() -> None:
    """The metric of an output against itself is full agreement, whichever way the metric points."""

    def correct(reference: str, output: str) -> float:
        return 1.0 - _errors(reference, output).value

    result = compare({"a": TEXTS, "b": _says(r1="e x", r2="x x")}, RECORDINGS, metric=correct, settings=FEW)
    assert [d.item for d in result.disagreements][:2] == ["r2", "r1"]


def test_too_few_groups_have_no_interval_and_the_result_says_why() -> None:
    """Two speakers are below the packaged minimum; a lowered minimum gives bounds and is named in the notes."""
    [withheld] = (default := _compare({"a": TEXTS}, settings=CompareSettings())).scores
    assert math.isnan(withheld.low) and "2 groups, below the minimum" in (withheld.withheld or "")
    assert "2 groups, below the minimum" in str(default)
    [given] = (lowered := _compare({"a": TEXTS})).scores
    assert given.withheld is None and any("lowered" in note for note in lowered.notes)
    assert not any("lowered" in note for note in default.notes)


@pytest.mark.parametrize(("group", "groups"), [("speaker", 2), ("site", 4), (None, 4)])
def test_groups_are_an_entity_a_sidecar_field_or_each_recording(group: str | None, groups: int) -> None:
    """With no group each recording is its own, and the notes say so."""
    result = _compare({"a": TEXTS}, group=group)
    assert result.scores[0].groups == groups
    assert any("its own group" in note for note in result.notes) == (group is None)


def test_the_digest_is_of_the_values_and_not_of_the_time() -> None:
    """Two runs of one comparison have one digest, another output another."""
    first, again, other = (
        _compare({"a": lambda text, end=end: text[:-1] + end if end else text}) for end in ("", "", "x")
    )
    assert first.digest == again.digest != other.digest
    assert all(i.seconds is not None for i in first.items)


def test_a_function_reads_several_inputs_by_name_and_bind_renames_them() -> None:
    """One input is given in place, several by keyword; `bind` picks and names them."""
    rows = sl.Dataset.from_records({"id": i, "inputs": {"near": t, "far": "?"}} for i, t in TEXTS.items())
    settings = FEW.model_copy(update={"bind": {"text": "near"}})

    def both(near: str, far: str) -> str:
        assert far == "?"
        return near

    for tool, how in ((both, FEW), (lambda text: text, settings)):
        assert compare({"a": tool}, rows, metric=_errors, references=TEXTS, settings=how).scores[0].value == 0


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"tools": {}}, "at least one tool"),
        ({"references": None}, "two tools"),
        ({"references": {"other": "x"}}, "none of the references"),
        ({"tools": {"a": {"other": "x"}}}, "none of the outputs of 'a'"),
        ({"tools": {"a": 3}}, "a configured task, a function or a mapping"),
        ({"group": "age"}, "'age'"),
        ({"metric": sl.metrics.Eer()}, "sl.metrics.eer"),
        ({"metric": sl.metrics.ResampleError()}, "give a function"),
        ({"metric": sl.audio.SpeechToText()}, "reference"),
        ({"metric": sl.metrics.Wer(), "references": {"r0": 3}}, "Transcript"),
        ({"settings": FEW.model_copy(update={"bind": {"text": "wav"}})}, "'wav'"),
    ],
    ids=[
        "no_tools",
        "one_alone",
        "references",
        "outputs",
        "kind",
        "group",
        "eer",
        "signal",
        "not_a_metric",
        "type",
        "bind",
    ],
)
def test_a_comparison_that_cannot_be_made_is_refused_first(given: Mapping[str, Any], message: str) -> None:
    """The message names what to change, and no tool has run."""

    def never(text: str) -> str:
        raise AssertionError(text)

    arguments = {"tools": {"a": never}, "metric": _errors, "references": TEXTS, "group": "speaker", **given}
    with pytest.raises((ValueError, TypeError), match=message):
        compare(arguments.pop("tools"), RECORDINGS, **arguments)


def test_a_tool_names_a_stack_of_its_task() -> None:
    """An unknown stack is refused with those the task has."""
    assert Tool(sl.audio.VoiceFeatures(), stack="opensmile").stack == "opensmile"
    with pytest.raises(ValueError, match="opensmile"):
        Tool(sl.audio.VoiceFeatures(), stack="opensmil")


def test_rows_become_a_data_frame() -> None:
    """Each table of the result is one data frame, a row per row."""
    pytest.importorskip("pandas")
    result = _compare({"a": TEXTS, "b": TEXTS})
    assert len(result.to_frame("items")) == 8 and list(result.to_frame("scores")["tool"]) == ["a", "b"]
    with pytest.raises(ValueError, match="scores"):
        result.to_frame("score")
