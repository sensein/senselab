"""`ResultSet.table`: an output of every record as rows, by one rule from its type."""

import csv
import logging
from pathlib import Path

import numpy
import pytest
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Record
from senselab_core.kernel.option_probabilities import OptionProbabilities
from senselab_core.kernel.results import Embedding, Events, Intervals, Metric, TextSpans, Transcript, TranscriptNode
from senselab_core.kernel.signals import PlainText
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.results import Group, Output, ResultSet

pytestmark = pytest.mark.logic

NONE = numpy.zeros(0, numpy.int64)
FAULT = FaultRecord(fault="content", type="X", message="m", gap=False, charged=True)
TURNS = Intervals(
    start_ns=numpy.array([0, 1_500_000_000]),
    end_ns=numpy.array([1_500_000_000, 2_250_000_000]),
    label=numpy.array(["A", "B"]),
    clock_id="c",
    time_step_ns=1,
)


def _results(*values: object) -> ResultSet:
    """Return a record `r0`, `r1`, ... for each value, held as a run holds it, or a fault as it is."""
    held = [v if isinstance(v, FaultRecord) else Output({"out": wire_form(v)}) for v in values]  # type: ignore[arg-type]
    return ResultSet([(Record(id=f"r{i}"), v) for i, v in enumerate(held)])


def test_a_table_has_a_row_for_each_interval() -> None:
    """The record is first, times are in seconds, then the label and each named value; a missing value is None."""
    measured = TURNS.model_copy(
        update={
            "value_names": ("f0", "label"),
            "value_units": ("Hz", "1"),
            "values": numpy.array([[110.0, 1.0], [numpy.nan, 2.0]]),
        }
    )
    assert _results(TURNS, measured).table("out") == [
        {"record": "r0", "start_s": 0.0, "end_s": 1.5, "label": "A", "f0": None, "value_label": None},
        {"record": "r0", "start_s": 1.5, "end_s": 2.25, "label": "B", "f0": None, "value_label": None},
        {"record": "r1", "start_s": 0.0, "end_s": 1.5, "label": "A", "f0": 110.0, "value_label": 1.0},
        {"record": "r1", "start_s": 1.5, "end_s": 2.25, "label": "B", "f0": None, "value_label": 2.0},
    ]


def test_a_table_of_an_output_made_once_is_of_all_records() -> None:
    """The first column says so in every row."""
    table = ResultSet([], {"out": Output({"out": wire_form(TURNS)})}).table("out")
    assert [(row["record"], row["label"]) for row in table] == [("all records", "A"), ("all records", "B")]


@pytest.mark.parametrize(
    ("value", "rows"),
    [
        (
            Events(time_ns=[500_000_000], label=["blink"], value=[0.5], clock_id="c", time_step_ns=1),
            [{"time_s": 0.5, "label": "blink", "value": 0.5}],
        ),
        (
            TextSpans.over(PlainText(content="call Ann"), start=[5], end=[8], label=["name"]),
            [{"start": 5, "end": 8, "label": "name"}],
        ),
        (
            Transcript(
                segments=(
                    TranscriptNode(text="hello", span=Span(start_ns=0, end_ns=10**9, clock_id="c"), confidence=0.9),
                    TranscriptNode(text="you"),
                ),
                extent=Span(start_ns=0, end_ns=10**9, clock_id="c"),
                time_step_ns=1,
            ),
            [
                {"text": "hello", "start_s": 0.0, "end_s": 1.0, "confidence": 0.9},
                {"text": "you", "start_s": None, "end_s": None, "confidence": None},
            ],
        ),
        (
            OptionProbabilities(question=["down", "down"], option=["true", "false"], probability=[0.75, 0.25]),
            [
                {"question": "down", "option": "true", "probability": 0.75},
                {"question": "down", "option": "false", "probability": 0.25},
            ],
        ),
        (Metric(name="wer", value=0.25, unit="1", items=4), [{"name": "wer", "value": 0.25, "unit": "1", "items": 4}]),
        (PlainText(content="a room"), [{"content": "a room"}]),
    ],
    ids=["events", "text-spans", "transcript", "option-probabilities", "metric", "text"],
)
def test_the_rule_holds_for_each_type_with_rows(value: object, rows: list[dict[str, object]]) -> None:
    """An array gives a row for each element, a transcript for each segment, and a single value one row."""
    found = _results(value).table("out")
    assert [{k: v for k, v in row.items() if k in rows[0]} for row in found] == rows
    assert all(row["record"] == "r0" and "format" not in row and "identity" not in row for row in found)


def test_a_record_without_the_output_is_said_and_has_no_row(caplog: pytest.LogCaptureFixture) -> None:
    """A failed record and an absent output are counted in one line; a recording without a turn is not among them."""
    caplog.set_level(logging.WARNING, "senselab")
    silent = TURNS.model_copy(update={"start_ns": NONE, "end_ns": NONE, "label": []})
    table = _results(TURNS, FAULT, Absent(cause_class="content", cause="unreadable"), silent).table("out")
    assert {row["record"] for row in table} == {"r0"}
    [said] = [r.getMessage() for r in caplog.records]
    assert said.startswith("2 of 4 records have no 'out'") and "results.failures" in said


def test_a_group_and_a_plain_value_have_rows() -> None:
    """A grouped output has the group's key as its first column; a number and a list of values are rows too."""
    grouped = ResultSet([], groups={"subject": (["out"], [(Group("subject", "01", ("a",)), Output({"out": 0.5}))])})
    assert grouped.table("out") == [{"subject": "01", "value": 0.5}]
    listed = ResultSet([(Record(id="a"), Output({"out": [wire_form(TURNS), wire_form(TURNS)]}))])
    assert [(row["item"], row["label"]) for row in listed.table("out")] == [(0, "A"), (0, "B"), (1, "A"), (1, "B")]


def test_probabilities_are_held_in_a_data_frame_with_a_row_for_each_record() -> None:
    """A cell is the output as the run holds it."""
    pytest.importorskip("pandas")
    held = OptionProbabilities(question=["down", "down"], option=["true", "false"], probability=[0.75, 0.25])
    frame = _results(held, FAULT).to_frame()
    assert list(frame["id"]) == ["r0", "r1"]
    assert from_wire_form(frame["out"].iloc[0]) == held


def test_a_type_without_rows_is_refused() -> None:
    """An embedding is no table; the error names the type and where the value is."""
    with pytest.raises(TypeError, match=r"Embedding.*outputs\('out'\)"):
        _results(Embedding(vector=[1.0, 2.0], space="m")).table("out")


def test_a_table_is_written_as_csv(tmp_path: Path) -> None:
    """The header is there without a row too, when some record gave the output."""
    _results(TURNS).table("out").to_csv(tmp_path / "turns.csv")
    with (tmp_path / "turns.csv").open(newline="") as file:
        assert list(csv.reader(file)) == [
            ["record", "start_s", "end_s", "label"],
            ["r0", "0.0", "1.5", "A"],
            ["r0", "1.5", "2.25", "B"],
        ]


def test_every_row_has_every_column() -> None:
    """Records whose values are named otherwise share one set of columns, with None where one has no such value."""
    named = {"value_units": ("1",), "values": numpy.array([[0.5], [0.6]])}
    table = _results(*(TURNS.model_copy(update={**named, "value_names": (n,)}) for n in ("p", "q"))).table("out")
    assert {tuple(row) for row in table} == {("record", "start_s", "end_s", "label", "p", "q")} == {table.columns}
    assert [(row["p"], row["q"]) for row in table] == [(0.5, None), (0.6, None), (None, 0.5), (None, 0.6)]
