"""`labels.floor_transfers` and `labels.overlaps`: when speakers change and when they speak at once."""

import math
from types import ModuleType
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from senselab._api.packaged import register
from senselab.labels.tasks import floor_transfers, overlaps
from senselab_core.kernel.declare import Registry
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.units import NS_PER_S

DECLARED = Registry()
register(DECLARED)
Rows = list[tuple[str, float, float]]


def _rows(spans: Rows, **columns: list[float]) -> Intervals:
    return Intervals(
        start_ns=numpy.array([round(a * NS_PER_S) for _, a, _ in spans], dtype=numpy.int64),
        end_ns=numpy.array([round(b * NS_PER_S) for *_, b in spans], dtype=numpy.int64),
        label=numpy.array([s for s, *_ in spans], dtype=str),
        clock_id="clock:a",
        time_step_ns=1,
        value_names=tuple(columns),
        value_units=("1",) * len(columns),
        values=numpy.array(list(columns.values()), dtype=float).T if columns else None,
    )


def _run(worker: ModuleType, port: str, rows: Intervals, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    [out] = worker.handle(None, [{"id": "a", "inputs": {port: wire_form(rows, READER)}}], params)
    return {name: from_wire_form(value) for name, value in out["outputs"].items()}


def _column(table: Intervals, name: str) -> list[float]:
    assert table.values is not None
    values: list[float] = table.values[:, table.value_names.index(name)].tolist()
    return values


def _of(table: Intervals, speaker: str) -> dict[str, float]:
    assert table.values is not None
    return dict(zip(table.value_names, table.values[table.label.tolist().index(speaker)].tolist(), strict=True))


TURNS: Rows = [("A", 0.0, 2.0), ("B", 2.5, 4.0), ("A", 3.8, 5.0), ("B", 5.02, 6.0)]


@pytest.mark.logic
def test_a_transfer_is_a_gap_an_overlap_or_neither_by_its_offset() -> None:
    """The next start less the last end, over the time between them, and each speaker's share of each."""
    out = _run(floor_transfers, "turns", _rows(TURNS))
    transfers = out["transfers"]
    assert transfers.label.tolist() == ["gap", "overlap", "no_gap_no_overlap"]
    assert _column(transfers, "offset_s") == pytest.approx([0.5, -0.2, 0.02])
    assert transfers.start_ns.tolist() == [2_000_000_000, 3_800_000_000, 5_000_000_000]
    assert (_column(transfers, "from_turn"), _column(transfers, "to_turn")) == ([0, 1, 2], [1, 2, 3])
    b = _of(out["by_speaker"], "B")
    assert [b[name] for name in ("floor_takings", "offset_mean_s", "gap_share")] == pytest.approx([2, 0.26, 0.5])
    assert math.isnan(b["answers"]) and all(map(math.isnan, _column(transfers, "after_question")))


@pytest.mark.logic
def test_a_transfer_after_a_question_is_an_answer() -> None:
    """The column `ends_in_question` of the turn left tells which offsets are answers."""
    out = _run(floor_transfers, "turns", _rows(TURNS, ends_in_question=[1, 0, 0, 0]))
    assert _column(out["transfers"], "after_question") == [1, 0, 0]
    a, b = _of(out["by_speaker"], "A"), _of(out["by_speaker"], "B")
    assert (b["answers"], b["answer_offset_mean_s"], a["answers"]) == (1, 0.5, 0)
    assert math.isnan(a["answer_offset_median_s"])


@pytest.mark.logic
def test_answers_are_not_counted_for_a_speaker_when_a_turn_before_them_is_unknown() -> None:
    """A turn whose `ends_in_question` is missing may have been a question; the other speakers' counts stand."""
    out = _run(floor_transfers, "turns", _rows(TURNS, ends_in_question=[1, math.nan, 0, 0]))["by_speaker"]
    assert math.isnan(_of(out, "A")["answers"]) and _of(out, "B")["answers"] == 1


@pytest.mark.logic
def test_embedded_turns_backchannels_and_a_speaker_going_on_transfer_no_floor() -> None:
    """Only a change of speaker between turns that hold the floor counts."""
    rows: Rows = [("A", 0.0, 4.0), ("B", 1.0, 2.0), ("B", 3.0, 3.2), ("A", 4.5, 5.0), ("B", 5.5, 6.0)]
    out = _run(floor_transfers, "turns", _rows(rows, embedded=[0, 1, 0, 0, 0], backchannel=[0, 0, 1, 0, 0]))
    assert _column(out["transfers"], "from_turn") == [3] and _column(out["transfers"], "to_turn") == [4]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("spans", "label", "yielded"),
    [
        ([("A", 0.0, 3.5), ("B", 2.0, 6.0)], "competitive", 1.0),
        ([("A", 0.0, 6.0), ("B", 2.0, 3.0)], "competitive", 0.0),
        ([("A", 0.0, 6.0), ("B", 2.0, 7.0)], "competitive", 0.0),
        ([("A", 0.0, 4.0), ("B", 3.8, 5.0)], "non_competitive", math.nan),
    ],
)
def test_an_overlap_competes_unless_the_first_speaker_is_ending(spans: Rows, label: str, yielded: float) -> None:
    """The overlapper takes the floor when the holder stops soon and they go on."""
    out = _run(overlaps, "spans", _rows(spans))
    assert out["overlaps"].label.tolist() == [label]
    assert _column(out["overlaps"], "yielded") == pytest.approx([yielded], nan_ok=True)
    made, received = _of(out["by_speaker"], "B"), _of(out["by_speaker"], "A")
    competed = label == "competitive"
    assert made["interruptions_made"] == received["interruptions_received"] == competed
    assert (made["overlaps"], received["interruptions_made"]) == (1, 0)
    assert made["floor_holding_index"] == pytest.approx(yielded, nan_ok=True)
    assert received["floor_holding_index"] == pytest.approx(1 - yielded, nan_ok=True)


@pytest.mark.logic
def test_an_overlap_with_a_backchannel_does_not_compete() -> None:
    """Either span holding 1 in the column `backchannel` makes the overlap one."""
    out = _run(overlaps, "spans", _rows([("A", 0.0, 6.0), ("B", 2.0, 2.3)], backchannel=[0, 1]))
    assert out["overlaps"].label.tolist() == ["backchannel"]
    assert _of(out["by_speaker"], "B")["interruptions_made"] == 0


@pytest.mark.logic
@settings(max_examples=100, deadline=None)
@given(st.lists(st.tuples(st.sampled_from("ABC"), st.integers(0, 30), st.integers(0, 10)), max_size=12))
def test_every_overlap_of_two_speakers_is_found_once(drawn: list[tuple[str, int, int]]) -> None:
    """The sweep finds the pairs that comparing every span with every other finds."""
    rows = [(s, float(a), float(a + n)) for s, a, n in drawn]
    out = _run(overlaps, "spans", _rows(rows))["overlaps"]
    found = [frozenset(map(int, pair)) for pair in zip(_column(out, "holder"), _column(out, "overlapper"), strict=True)]
    expected = {
        frozenset((i, j))
        for i, (s, a, b) in enumerate(rows)
        for j, (t, c, d) in enumerate(rows[:i])
        if s != t and max(a, c) < min(b, d)
    }
    assert len(found) == len(expected) and set(found) == expected and (out.end_ns > out.start_ns).all()


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, id=name)
        for name, case in contract_cases(DECLARED, lock_records=packaged_lock_records("senselab"))
        if name.startswith(("labels.floor_transfers", "labels.overlaps", "labels.entrainment"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The tasks and their backends satisfy the generated contract."""
    case()
