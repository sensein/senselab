"""`compare` with functions, given outputs and a metric function: what is counted, pooled, paired and ordered."""

import functools
import json
import wave
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, get_args

import pytest
from senselab._api.call import ApiError
from senselab.evaluation import ONE_RECORDING_EACH, CompareSettings, Comparison, Resampling, Tool, compare
from senselab.evaluation.resampling import DEFAULTS
from senselab.evaluation.scoring import Better, better
from senselab.evaluation.tools import plan_readable, request_time
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Dataset, Record
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Metric
from senselab_core.runtime.call import InputMismatch, InputUnreadable
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.results import NotRun
from senselab_worker.faults import ContentFault

import senselab as sl

pytestmark = pytest.mark.logic

TEXTS = {"r0": "a b c d", "r1": "e f", "r2": "g h", "r3": "i j"}
SPEAKERS = {"r0": "ann", "r1": "ann", "r2": "bob", "r3": "bob"}
FEW = CompareSettings(intervals=Resampling(min_groups=2, min_differing=0, draws=200))
NO_PAIRS = FEW.model_copy(update={"between_tools": False})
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
    held = {"metric": _errors, "references": TEXTS, "group": "speaker", "settings": FEW, **given}
    made: Comparison = compare(tools, RECORDINGS, **held)
    return made


def test_scores_pool_as_the_ratio_of_sums_with_an_interval_over_groups() -> None:
    """One wrong word of ten is .1 though its recording's rate is .25; the bounds are the two speakers' own rates."""
    result = _compare({"given": _says(r0="x b c d"), "echo": lambda text: text})
    given, echo = result.scores
    assert (given.tool, given.scored, given.own.groups) == ("given", 4, 2) and given.own.value == pytest.approx(0.1)
    assert (given.own.low, given.own.high) == pytest.approx((0.0, 1 / 6)) and given.shared == given.own
    assert (echo.own.value, echo.own.high) == (0.0, 0.0)
    assert [(i.item, i.group, i.value, i.numerator, i.denominator) for i in result.items if i.tool == "given"] == [
        ("r0", "ann", 0.25, 1, 4),
        ("r1", "ann", 0, 0, 2),
        ("r2", "bob", 0, 0, 2),
        ("r3", "bob", 0, 0, 2),
    ]


def test_a_tool_that_says_no_is_not_counted_as_one_that_broke() -> None:
    """A refusal of one recording is told apart in the scores, the items and the print; its message stays in `items`."""

    def picky(text: str) -> str:
        if text == TEXTS["r1"]:
            raise ContentFault("not my language")
        return text

    result = _compare({"picky": picky})
    [row] = result.scores
    assert (row.scored, row.refused, row.failed) == (len(TEXTS) - 1, 1, 0)
    [refused] = [i for i in result.items if i.outcome == "refused"]
    assert (refused.item, refused.fault_type, refused.message) == ("r1", "ContentFault", "not my language")
    assert "picky refused 1: ContentFault" in str(result) and "not my language" not in str(result)
    assert "refused" in str(result).splitlines()[2]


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
    assert given_row.own.value is None and given_row.own.items == 0
    [failed] = [i for i in result.items if i.tool == "fragile" and i.outcome == "failed"]
    assert (failed.item, failed.fault_type, failed.message) == ("r1", "RuntimeError", "cannot read this one")
    assert "fragile failed on 1: RuntimeError" in str(result) and "cannot read this one" not in str(result)
    assert {t.tool: t.unused for t in result.tools} == {"fragile": 0, "given": 1}
    assert len(result.items) == 8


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


def test_the_digest_is_of_the_values_and_not_of_the_time() -> None:
    """Two runs of one comparison have one digest, another output another."""
    first, again, other = (
        _compare({"a": lambda text, end=end: text[:-1] + end if end else text}) for end in ("", "", "x")
    )
    assert first.digest == again.digest != other.digest


def test_a_function_reads_several_inputs_by_name_and_bind_renames_them() -> None:
    """One input is given in place, several by keyword; `bind` picks and names them."""
    rows = sl.Dataset.from_records({"id": i, "inputs": {"near": t, "far": "?"}} for i, t in TEXTS.items())
    settings = FEW.model_copy(update={"bind": {"text": "near"}})

    def both(near: str, far: str) -> str:
        assert far == "?"
        return near

    for tool, how in ((both, FEW), (lambda text: text, settings)):
        assert compare({"a": tool}, rows, metric=_errors, references=TEXTS, settings=how).scores[0].own.value == 0


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"tools": {}}, "at least one tool"),
        ({"references": None}, "two tools"),
        ({"references": None, "tools": {"a": TEXTS, "b": TEXTS}, "settings": NO_PAIRS}, "between_tools"),
        ({"metric": lambda reference: 0.0}, "called with"),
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
        "nothing_asked",
        "metric_arguments",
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
    with pytest.raises((ValueError, TypeError), match=message) as raised:
        compare(arguments.pop("tools"), RECORDINGS, **arguments)
    assert not any(i in str(raised.value) for i in TEXTS)


def test_a_tool_names_a_stack_or_a_backend_of_its_task() -> None:
    """An unknown one is refused with those the task has."""
    assert Tool(sl.video.Standardize(profile="transient"), stack="nvenc").stack == "nvenc"
    assert Tool(sl.audio.VoiceFeatures(), stack="opensmile").stack == "opensmile"
    with pytest.raises(ValueError, match="opensmile"):
        Tool(sl.audio.VoiceFeatures(), stack="opensmil")


def test_rows_become_a_data_frame() -> None:
    """Each table of the result is one data frame, a row per row."""
    pytest.importorskip("pandas")
    result = _compare({"a": TEXTS, "b": TEXTS})
    scores = result.to_frame("scores")
    assert len(result.to_frame("items")) == 8 and list(scores["tool"]) == ["a", "b"]
    assert list(scores["own_value"]) == [0.0, 0.0] and {"shared_low", "own_reason"} <= set(scores.columns)
    with pytest.raises(ValueError, match="scores"):
        result.to_frame("score")


def test_tools_that_scored_different_recordings_are_compared_on_those_all_scored() -> None:
    """A tool that fails on the hard recording looks best on its own ones; the shared value, printed first, is not."""
    hard = {i: "x x x x" if i == "r0" else t for i, t in TEXTS.items()}
    result = _compare({"steady": hard, "picky": _says(r0=FaultRecord.gap_of("Lost", "gone"), r3="x x"), "none": {}})
    steady, picky, none = result.scores
    assert (steady.own.value, picky.own.value) == pytest.approx((0.4, 1 / 3))
    assert (steady.shared.value, picky.shared.value) == pytest.approx((0.0, 1 / 3))
    assert (steady.shared.items, picky.shared.items, none.shared.items) == (3, 3, 0)
    text = " ".join(str(result).split())
    assert "tool on the 3 all scored interval" in text and "on its own" in text
    assert "without picky it would be 4" in text


def _exit(value: object) -> object:
    raise SystemExit(value)


def _endless(value: object) -> object:
    return _endless(value)


@pytest.mark.parametrize("breaks", [_exit, _endless], ids=["exit", "recursion"])
@pytest.mark.parametrize("where", ["tool", "metric"])
def test_nothing_one_recording_raises_stops_another(breaks: Callable[[object], object], where: str) -> None:
    """Leaving the program and endless recursion are one recording's failure, in a tool as in a metric function."""

    def tool(text: str) -> object:
        return breaks(text) if where == "tool" and text == TEXTS["r1"] else text

    def metric(reference: str, output: str) -> object:
        return breaks(output) if where == "metric" and output == TEXTS["r1"] else _errors(reference, output)

    broken, given = _compare({"broken": tool, "given": _says(r1="x y")}, metric=metric).scores
    assert (broken.scored, broken.failed, broken.not_scorable) == (3, where == "tool", where == "metric")
    assert given.scored == 4


def test_ctrl_c_stops_the_comparison() -> None:
    """It is the person's own wish, not a tool's failure."""

    def stopped(text: str) -> str:
        raise KeyboardInterrupt(text)

    with pytest.raises(KeyboardInterrupt):
        _compare({"a": stopped})


def test_an_output_that_holds_itself_fails_alone() -> None:
    """It cannot be read; the tool's other outputs and the other tools are scored."""
    knot: list[object] = []
    knot.append(knot)
    result = compare({"a": _says(r0=knot), "b": TEXTS}, RECORDINGS, metric=lambda r, o: 0.0, references=TEXTS)
    assert [(s.scored, s.failed) for s in result.scores] == [(3, 1), (4, 0)]


def test_an_output_the_metric_cannot_score_is_not_the_tools_failure() -> None:
    """It has an outcome of its own, with the metric's error, and the output is kept."""
    result = _compare({"given": _says(r2="too many words")})
    [row], [refused] = result.scores, [i for i in result.items if i.outcome == "not_scorable"]
    assert (row.scored, row.not_scorable, row.failed) == (3, 1, 0)
    assert (refused.item, refused.fault_type) == ("r2", "ValueError")
    assert "the metric has no value for 1 recording of given: ValueError" in str(result)
    assert result.outputs["given"]["r2"] == "too many words"


def test_rows_that_do_not_pool_lose_only_their_value() -> None:
    """A metric that gives ratio parts for some recordings only has a stated reason instead of a value."""

    def mixed(reference: str, output: str) -> Metric | float:
        return 0.0 if output == TEXTS["r1"] else _errors(reference, output)

    result = _compare({"a": TEXTS, "b": _says(r1=None)}, metric=mixed)
    a, b = result.scores
    assert a.own.value is None and "numerator" in (a.own.reason or "") and b.own.value == 0.0
    assert len(result.items) == 8 and result.outputs["a"] == TEXTS


def test_every_call_gets_its_own_copy() -> None:
    """A tool or metric that changes what it is given changes nothing for the next one, nor the dataset."""
    rows = sl.Dataset.from_records({"id": i, "inputs": {"words": t.split()}} for i, t in TEXTS.items())
    kept: list[str] = []

    def greedy(words: list[str]) -> list[str]:
        kept[:] = words
        words.clear()
        return kept

    def metric(reference: list[str], output: list[str]) -> float:
        wrong = float(reference != output)
        reference.clear()
        output.clear()
        return wrong

    tools = {"greedy": greedy, "after": lambda words: words, "again": lambda words: words}
    references = {i: t.split() for i, t in TEXTS.items()}
    result = compare(tools, rows, metric=metric, references=references)
    assert [s.own.value for s in result.scores] == [0.0, 0.0, 0.0]
    assert references == {i: t.split() for i, t in TEXTS.items()} == dict(result.outputs["greedy"])


def test_a_mean_metric_weighs_every_recording_alike() -> None:
    """A metric without ratio parts is averaged over recordings, whatever number of items it reports."""

    def share(reference: str, output: str) -> Metric:
        return Metric(name="share", value=float(reference != output), unit="1", items=len(reference.split()))

    [row] = _compare({"a": _says(r0="x")}, metric=share).scores
    assert row.own.value == 0.25


def test_a_file_that_is_missing_reaches_the_function_as_a_path(tmp_path: Path) -> None:
    """A function opens its own files, so one that is missing is that recording's failure."""
    (tmp_path / "r0.txt").write_text(TEXTS["r0"])
    rows = sl.Dataset.from_mapping({i: {"text": str(tmp_path / f"{i}.txt")} for i in ("r0", "r1")})
    result = compare({"a": lambda text: Path(text).read_text()}, rows, metric=_errors, references=TEXTS)
    assert (result.scores[0].scored, result.scores[0].failed) == (1, 1)
    assert str(tmp_path) not in str(result) and "FileNotFoundError" in str(result)


def test_agreement_is_asked_for_when_there_are_references() -> None:
    """With references it is left out unless asked for; asked for, it is printed beside the scores."""
    tools = {"a": TEXTS, "b": _says(r1="e x")}
    alone, both = (_compare(tools, settings=FEW.model_copy(update={"between_tools": how})) for how in (None, True))
    assert not alone.agreement and not alone.disagreements and "Agreement" not in str(alone)
    assert len(both.agreement) == 1 and both.disagreements[0].item == "r1" and "Agreement" in str(both)
    assert both.scores == alone.scores


def test_the_order_of_disagreements_does_not_hang_on_the_first_output() -> None:
    """Full agreement is read from the first output with a value against itself; with none, record order is kept."""

    def picky(reference: str, output: str) -> float:
        if "a" in reference + output:
            raise ValueError("no a")
        return 1.0 - _errors(reference, output).value

    def never(reference: str, output: str) -> float:
        if reference == output:
            raise ValueError("alike")
        return 1.0

    tools = {"a": TEXTS, "b": _says(r1="x x", r2="g x")}
    ordered, plain = (_compare(tools, references=None, metric=m) for m in (picky, never))
    assert [d.item for d in ordered.disagreements] == ["r1", "r2", "r3", "r0"]
    assert [d.item for d in plain.disagreements] == list(TEXTS)
    assert any("not ordered" in n for n in plain.notes) and not any("not ordered" in n for n in ordered.notes)


def _people(values: Mapping[str, Mapping[str, str]]) -> Dataset:
    return sl.Dataset.from_records(
        {"id": i, "entities": {"speaker": who}, "inputs": {"text": text}}
        for who, texts in values.items()
        for i, text in texts.items()
    )


def test_a_difference_and_an_agreement_resample_people_not_recordings() -> None:
    """Of two people, one is wrong in all three recordings: a draw of people has 0, 3 of 4 or all words wrong.

    Person one has three one-word recordings, person two one. A 90 % interval of 200 draws of two people reaches both
    0 (two drawn twice, one draw in four) and 1. Of four recordings, all right has a chance of 1 in 256.
    """
    texts = {"p1": "a", "p2": "b", "p3": "c", "q1": "d"}
    rows = _people({"one": {i: t for i, t in texts.items() if i[0] == "p"}, "two": {"q1": "d"}})
    how = Resampling(min_groups=2, min_differing=1, draws=200, confidence=0.9)
    settings = CompareSettings(intervals=how, between_tools=True)
    wrong = {i: "x" if i[0] == "p" else t for i, t in texts.items()}
    result = compare({"wrong": wrong, "right": texts}, rows, _errors, texts, "speaker", settings)
    for row in (*result.differences, *result.agreement):
        assert (row.value, row.low, row.high, row.groups, row.items) == (0.75, 0.0, 1.0, 2, 4)


def test_without_a_group_there_is_no_interval() -> None:
    """The result asks for the group by the names the recordings have; one person per recording can be stated."""
    how = CompareSettings(intervals=Resampling(min_groups=4, min_differing=1, draws=50))
    tools = {"a": _says(r0="x b c d")}
    unnamed, stated = (_compare(tools, group=group, settings=how) for group in (None, ONE_RECORDING_EACH))
    [asked], [given] = unnamed.scores, stated.scores
    assert (asked.own.low, asked.own.high) == (None, None)
    assert "speaker" in (asked.own.reason or "") and "ONE_RECORDING_EACH" in str(unnamed)
    assert given.own.reason is None and given.own.groups == 4


@pytest.mark.parametrize(("group", "groups"), [("speaker", 2), ("site", 4)])
def test_groups_are_an_entity_or_a_sidecar_field(group: str, groups: int) -> None:
    """Either names the person of a recording."""
    assert _compare({"a": TEXTS}, group=group).scores[0].own.groups == groups


def test_too_few_people_or_too_few_who_differ_have_no_interval() -> None:
    """The reason is printed; a lowered minimum gives bounds, and the notes say how such intervals did."""
    default = _compare({"a": TEXTS}, settings=CompareSettings())
    assert default.scores[0].own.reason == "2 groups, below the minimum of 60" and "minimum of 60" in str(default)
    one_wrong = _compare(
        {"a": _says(r0="x b c d")}, settings=CompareSettings(intervals=Resampling(min_groups=2, min_differing=2))
    )
    assert "only 1 of 2 groups differ" in (one_wrong.scores[0].own.reason or "")
    lowered = _compare({"a": TEXTS})
    assert lowered.scores[0].own.reason is None
    assert any("with 5 groups" in note and "57%" in note for note in lowered.notes) and not default.notes


def test_an_interval_comes_with_the_limit_that_was_measured() -> None:
    """The note is there with any interval, and only then."""
    said = (
        "A 95 % interval can be too narrow: if a tool fails badly on about 1 person in 50, it held the true value only "
        "7 times in 10 with 60 people and 9 in 10 with 200."
    )
    assert said in _eighty().notes and said in _compare({"a": TEXTS}).notes
    assert said in _compare({"a": TEXTS, "b": TEXTS}, references=None, group="speaker").notes
    for given in ({"settings": CompareSettings()}, {"group": None}):
        assert said not in _compare({"a": TEXTS}, **given).notes


def test_the_time_is_with_the_tools_and_not_in_the_print() -> None:
    """A function's calls are counted with their time, once each."""
    result = _compare({"a": lambda text: text, "b": TEXTS})
    function, given = result.tools
    assert function.computed == 4 and function.compute_s is not None
    assert (given.computed, given.compute_s) == (0, None)
    assert str(result).splitlines()[2].split() == ["tool", "value", "interval", "scored"]


def test_the_digest_leaves_out_what_an_error_says() -> None:
    """A message may hold a path or a time; two runs that fail alike have one digest."""
    first, second = (_compare({"a": _says(r0=FaultRecord.gap_of("Lost", said))}) for said in ("one", "two"))
    assert first.digest == second.digest


def test_a_model_that_is_not_found_is_the_callers_mistake(tmp_path: Path) -> None:
    """It is raised before any tool runs, not counted as a tool this host cannot run."""
    with wave.open(str(tmp_path / "r0.wav"), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", ""))
        file.writeframes(bytes(3200))
    rows = sl.Dataset.from_mapping({"r0": {"series": str(tmp_path / "r0.wav")}})
    with pytest.raises(ApiError, match="does not exist"):
        compare({"a": sl.audio.SpeechToText("local:/nowhere/at/all")}, rows, metric=sl.metrics.Wer(), references=TEXTS)


def test_one_person_under_two_names_is_noted() -> None:
    """The note gives how many, and no name; other people are not taken for one."""
    names = {"r0": "Ann B", "r1": "ann b ", "r2": "07", "r3": "7.0"}
    rows = sl.Dataset.from_records(
        {"id": i, "entities": {"speaker": names[i]}, "inputs": {"text": t}} for i, t in TEXTS.items()
    )
    [note] = compare({"a": TEXTS}, rows, _errors, TEXTS, "speaker").notes
    assert "idle zeros: 2;" in note and "ann" not in note.lower()
    versions = sl.Dataset.from_records(
        {"id": i, "entities": {"speaker": who}, "inputs": {"text": "a"}} for i, who in (("r0", "1.1"), ("r1", "1.10"))
    )
    same = {"r0": "a", "r1": "a"}
    assert not compare({"a": same}, versions, _errors, same, "speaker").notes


def test_a_comparison_is_plain_json_with_a_reason_for_every_missing_value() -> None:
    """No NaN and no object is in it, and a tool without a value says why."""
    result = _compare({"a": TEXTS, "none": {}}, group=None)
    held = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert held["digest"] == result.digest and held["scores"][0]["own"]["value"] == 0.0
    assert (
        held["scores"][1]["own"]["value"] is None and held["scores"][1]["own"]["reason"] == "no recording has a value"
    )


def test_the_recordings_of_one_batch_are_timed_once() -> None:
    """Two outputs of one request take the time to the last of their ends; another request adds its own."""
    start = datetime(2026, 1, 1, tzinfo=UTC)
    ends = [(start, 2), (start, 3), (start + timedelta(seconds=10), 11)]
    assert request_time((began, start + timedelta(seconds=end)) for began, end in ends) == 4.0


def test_the_share_of_the_errors_one_group_makes_stands_beside_the_interval() -> None:
    """Three of four errors are one person's, whether or not there is an interval; without a group nobody is named."""
    tools = {"a": _says(r0="x x c d", r1="e x", r2="x h"), "right": TEXTS}
    a, right = (few := _compare(tools, settings=CompareSettings())).scores
    assert a.own.largest_share == a.shared.largest_share == pytest.approx(0.75) and a.own.low is None
    assert right.own.largest_share is None and few.differences[0].largest_share == pytest.approx(0.75)
    assert "75%" in str(few) and "without their signs" in " ".join(str(few).split())
    parts: dict[Better | None, str] = {
        "lower": "a tool's errors (the metric's numerator)",
        "higher": "a tool's correct finds (the metric's numerator)",
        None: "the metric's numerator",
    }
    for direction, part in parts.items():
        assert f"largest group: the part of {part} that one group makes." in str(replace(few, better=direction))
    unnamed = _compare(tools, group=None)
    assert unnamed.scores[0].own.largest_share is None and "largest group" not in str(unnamed)
    plain = _compare(tools, metric=lambda reference, output: float(reference != output))
    assert plain.scores[0].own.largest_share is None and "largest group" not in str(plain)


def _eighty() -> Comparison:
    """Return three tools on 80 people: `weak` fails on 77, and `good` is at its worst on the 3 it does not."""
    ids = [f"r{n:02d}" for n in range(80)]
    texts = dict.fromkeys(ids, "a b c d e f g h i j")
    rows = sl.Dataset.from_records(
        {"id": i, "entities": {"speaker": f"p{i}"}, "inputs": {"text": t}} for i, t in texts.items()
    )

    def wrong(words: list[int]) -> dict[str, str]:
        return {i: " ".join(["x"] * n + texts[i].split()[n:]) for i, n in zip(ids, words, strict=True)}

    good, bad = wrong([9] * 3 + [1] * 39 + [0] * 38), wrong([0] * 3 + [6] * 39 + [5] * 38)
    weak = {i: texts[i] if i in ids[:3] else FaultRecord.gap_of("Lost", "gone") for i in ids}
    return compare({"weak": weak, "good": good, "bad": bad}, rows, _errors, texts, "speaker")


def test_a_tool_that_fails_often_does_not_decide_between_the_others() -> None:
    """The differences come first, and the text sends the reader there and names the tool that leaves so few."""
    text = " ".join(str(result := _eighty()).split())
    assert result.differences[2].value == pytest.approx(-0.4475)
    assert text.index("Differences, first minus second") < text.index("on the 3 all scored")
    assert "use their row in Differences" in text and "Compare them on" not in text
    assert "All tools together scored 3 of 80 recordings; without weak it would be 80." in text


def test_every_weak_tool_is_named() -> None:
    """Both tools that scored few are named, though leaving out one of them would change nothing."""
    weak = {"r3": "i j"}
    result = _compare({"low": weak, "good": TEXTS, "lower": weak, "near": _says(r0=None)})
    text = " ".join(str(result).split())
    assert "All tools together scored 1 of 4 recordings; without low and lower it would be 3." in text


def test_tools_with_no_recording_in_common_have_no_shared_column() -> None:
    """There is nothing to show in it."""
    halves = {"a": _says(r0=None, r1=None), "b": _says(r2=None, r3=None)}
    text = " ".join(str(_compare(halves)).split())
    assert "all scored" not in text and "on its own" in text and "together scored 0 of 4 recordings" in text


def test_tools_that_scored_the_same_recordings_are_printed_scores_first() -> None:
    """One value per tool, above the differences, and no text about other recordings."""
    text = str(_compare({"a": TEXTS, "b": _says(r0="x b c d")}))
    assert text.splitlines()[2].split() == ["tool", "value", "interval", "largest", "group", "scored"]
    assert text.index("tool") < text.index("Differences") and "different recordings" not in text


def test_the_largest_group_of_a_difference_is_its_part_of_all_the_differences() -> None:
    """One person's four-word recording has one error more, the other person's one less: each makes half."""
    [row] = (result := _compare({"a": _says(r0="x b c d"), "b": _says(r2="x h")})).differences
    assert (row.value, row.largest_share) == (0.0, 0.5)
    [alone] = _compare({"a": _says(r0="x b c d"), "b": TEXTS}).differences
    assert alone.largest_share == 1.0 and "without their signs" in " ".join(str(result).split())


def test_a_reason_for_no_interval_names_whose_it_is() -> None:
    """A tool that differs on nobody is told from one that does; a reason all share is given once, without names."""
    how = CompareSettings(intervals=Resampling(min_groups=2, min_differing=1, draws=50))
    text = str(_compare({"right": TEXTS, "wrong": _says(r0="x b c d")}, settings=how))
    assert "- right: only 0 of 2 groups differ" in text and "wrong:" not in text
    assert "- 2 groups, below the minimum of 60" in str(_compare({"a": TEXTS}, settings=CompareSettings()))


def test_a_constant_difference_that_is_rounded_has_no_interval() -> None:
    """Every person has the value 0.1, which their one, two or three recordings add up to with other last digits."""
    ids = [(who, n) for who in range(60) for n in range(1 + who % 3)]
    texts = {f"r{who:02d}{n}": str(n) for who, n in ids}
    rows = sl.Dataset.from_records(
        {"id": i, "entities": {"speaker": i[:3]}, "inputs": {"text": t}} for i, t in texts.items()
    )
    [row] = compare({"a": texts}, rows, lambda r, o: 0.1, texts, "speaker").scores
    assert "only 0 of 60 groups differ" in (row.own.reason or "")


def test_the_metric_is_named_with_its_direction() -> None:
    """A packaged metric says whether lower or higher is better; a function does not know."""
    assert better(sl.metrics.Wer()) == "lower" and better(sl.metrics.SpanF1()) == "higher"
    judging = {
        s.name
        for s in REGISTRY.tasks()
        if set(s.inputs) == {"reference", "hypothesis"} and s.outputs == {"metric": "Metric"}
    }
    assert judging - {"metrics.resample_error"} == set(DEFAULTS["better"])
    assert "is better" not in str(_compare({"a": TEXTS})) and _compare({"a": TEXTS}).better is None


def test_every_measure_of_a_metric_has_a_direction() -> None:
    """Where a metric's measures go both ways, each has its own; the others have one."""
    ways = {name: way for name, way in DEFAULTS["better"].items() if not isinstance(way, str)}
    measures = {name: REGISTRY.spec(name).params.model_fields["measure"].annotation for name in ways}
    assert {name: set(get_args(held)) for name, held in measures.items()} == {
        name: set(way) for name, way in ways.items()
    }
    assert better(sl.metrics.BoxDetection(measure="recall")) == "higher"
    assert better(sl.metrics.BoxDetection(measure="false_per_frame")) == "lower"


def test_a_function_that_does_not_take_the_inputs_is_refused_before_any_tool_runs() -> None:
    """The message says how it would be called and how to bind it; its own binding goes before the shared one."""
    rows = sl.Dataset.from_records({"id": i, "inputs": {"near": t, "note": "?"}} for i, t in TEXTS.items())

    def mine(audio: str) -> str:
        return audio

    def never(**given: object) -> str:
        raise AssertionError(given)

    for settings in (None, FEW.model_copy(update={"bind": {"audio": "near", "series": "near"}})):
        with pytest.raises(TypeError, match=r"'mine' takes \(audio.*bind=\{'audio'") as raised:
            compare({"never": never, "mine": mine}, rows, _errors, TEXTS, settings=settings)
        assert "note" in str(raised.value) or "series" in str(raised.value)
        own = {"mine": Tool(mine, bind={"audio": "near"})}
        assert compare(own, rows, _errors, TEXTS, settings=settings).scores[0].own.value == 0


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"tools": {"a": sl.audio.SpeechToText}}, r"add `\(\)`"),
        ({"metric": sl.metrics.Wer}, r"add `\(\)`"),
        ({"recordings": {"r0": {"text": "a"}}}, "Dataset.from_mapping"),
        ({"recordings": [{"id": "r0"}]}, "Dataset.from_records"),
        ({"references": ["a"]}, "by record id"),
        ({"tools": ["a"]}, "by name"),
        ({"settings": CompareSettings(port="transcrit")}, "'transcrit'.*CompareSettings"),
        ({"group": {"a": "p"}}, "ONE_RECORDING_EACH"),
        ({"tools": {"a": Tool(len, bind={"text": "wav"})}}, "'wav'"),
    ],
    ids=[
        "task_class",
        "metric_class",
        "dict",
        "list",
        "references_list",
        "tools_list",
        "port",
        "group",
        "own_bind",
    ],
)
def test_a_wrong_argument_is_refused_with_its_cause_and_fix(given: Mapping[str, Any], message: str) -> None:
    """The message says what to write instead."""
    held = {"tools": {"a": TEXTS}, "recordings": RECORDINGS, "metric": _errors, "references": TEXTS, **given}
    with pytest.raises((TypeError, ValueError), match=message):
        compare(**held)


def test_a_tool_that_cannot_be_run_as_asked_is_refused() -> None:
    """A stack is one of a task, a bound port is one the task has, and a task is configured."""
    with pytest.raises(ValueError, match="stack"):
        Tool(len, stack="one")
    with pytest.raises(ValueError, match="'truth'"):
        Tool(sl.metrics.Wer(), bind={"truth": "text"})
    with pytest.raises(TypeError, match=r"add `\(\)`"):
        Tool(sl.audio.SpeechToText)


@pytest.mark.parametrize("bad", [{7}, {0, 63}, set(), set(range(64))], ids=["one", "two", "none", "all"])
def test_unreadable_records_are_found_by_halves(bad: set[int]) -> None:
    """The rest is planned together, and one bad record of 64 takes a dozen plans, not 64."""
    records = tuple(Record(id=f"r{n:02d}", inputs={}) for n in range(64))
    planned: list[int] = []

    def plan(dataset: Dataset) -> tuple[str, ...]:
        ids = tuple(r.id for r in dataset.records())
        planned.append(len(ids))
        if any(int(i[1:]) in bad for i in ids):
            raise InputUnreadable("no such file")
        return ids

    kept, unread = plan_readable(plan, RecordSet(records), records)
    assert set(unread) == {f"r{n:02d}" for n in bad}
    assert (kept or ()) == tuple(r.id for r in records if r.id not in unread)
    assert len(bad) > 1 or len(planned) <= 14


@pytest.mark.parametrize(("clashing", "most"), [(1, 42), (63, 5 * 64)], ids=["one", "all"])
def test_records_a_run_cannot_keep_apart_are_found_by_halves(clashing: int, most: int) -> None:
    """One of 64 takes some dozens of plans, not two for each record; 63 equal to the first take small plans."""
    records = tuple(Record(id=f"r{n:02d}", inputs={}) for n in range(64))
    same = {records[0].id, *(r.id for r in records[-clashing:])}
    planned: list[int] = []

    def plan(dataset: Dataset) -> int:
        ids = {r.id for r in dataset.records()}
        planned.append(len(ids))
        if len(ids & same) > 1:
            raise InputMismatch("the same content")
        return len(ids)

    kept, left = plan_readable(plan, RecordSet(records), records)
    assert kept == 64 - clashing and set(left) == same - {records[0].id}
    assert len(planned) <= most and sum(planned) <= 64 * 30


def test_a_record_one_run_cannot_keep_apart_from_another_is_left_out() -> None:
    """The later of the two, with what the plan said of both; a mismatch of a record alone is the task's."""
    records = tuple(Record(id=i, inputs={}) for i in "abcfe")

    def plan(dataset: Dataset, alone: str = "") -> str:
        ids = "".join(r.id for r in dataset.records())
        if "e" in ids:
            raise InputUnreadable("no such file")
        for one, other in ("ac", "cf"):
            if one in ids and other in ids:
                raise InputMismatch(f"{one} and {other} hold the same content")
        if alone and alone in ids:
            raise InputMismatch(f"{alone} is no audio")
        return ids

    kept, left = plan_readable(plan, RecordSet(records), records)
    assert kept == "abf"
    assert {i: a.fault.message for i, a in left.items() if a.fault} == {
        "c": "a and c hold the same content",
        "e": "no such file",
    }
    with pytest.raises(InputMismatch, match="b is no audio"):
        plan_readable(functools.partial(plan, alone="b"), RecordSet(records[:4]), records[:4])


def test_a_difference_has_a_p_value_and_agreement_has_none() -> None:
    """It comes from the draws of the interval: over half of the draws of two people reach 0 or cross it."""
    settings = CompareSettings(intervals=FEW.intervals, between_tools=True)
    result = _compare({"a": _says(r0="x b c d"), "b": TEXTS}, settings=settings)
    [row], [alike] = result.differences, result.agreement
    assert row.p_value is not None and 0 < row.p_value <= 1 and alike.p_value is None
    assert " p  recordings" in str(result)
    few = _compare({"a": _says(r0="x b c d"), "b": TEXTS}, settings=CompareSettings()).differences[0]
    assert few.p_value is None and few.reason
