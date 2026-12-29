"""`audio.unwritten_speech`: where someone speaks and the transcript has no word, and where several people speak."""

from typing import Any

import numpy
import pytest
import redact_fixture as fx
from hypothesis import given
from hypothesis import strategies as st
from senselab.audio.tasks import unwritten_speech as task
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals, Transcript
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases

LOCK_RECORDS = packaged_lock_records("senselab")
MS = fx.MS
GAP, OVERLAP = "UNRECOGNIZED_SPEECH", "OVERLAPPED_SPEECH"


def _turns(*rows: tuple[int, int, str]) -> Intervals:
    return Intervals(
        start_ns=numpy.array([a * MS for a, _, _ in rows], dtype=numpy.int64),
        end_ns=numpy.array([b * MS for _, b, _ in rows], dtype=numpy.int64),
        label=numpy.array([who for _, _, who in rows], dtype=str),
        clock_id=fx.CLOCK,
        time_step_ns=1,
    )


def _result(turns: Intervals, transcript: Transcript, margin_s: float) -> dict[str, Any]:
    item = {"id": "a", "inputs": {"turns": turns, "transcript": transcript}}
    [result] = task.handle(None, [item], {"margin_s": margin_s})
    if "error" in result:
        raise result["error"]
    return result


def _found(turns: Intervals, transcript: Transcript, margin_s: float = 0.0) -> list[tuple[float, float, str]]:
    """Return each row as its start and end in ms and its label, in time; its length stands in `duration_s`."""
    rows = []
    for port, label in (("gaps", GAP), ("overlaps", OVERLAP)):
        out = from_wire_form(_result(turns, transcript, margin_s)["outputs"][port])
        assert isinstance(out, Intervals) and out.values is not None and set(out.label) <= {label}
        assert (out.value_names, out.value_units) == (("duration_s",), ("s",))
        assert out.values[:, 0] == pytest.approx((out.end_ns - out.start_ns) / 1e9)
        rows += [(a / MS, b / MS, str(w)) for a, b, w in zip(out.start_ns, out.end_ns, out.label, strict=True)]
    return sorted(rows)


@pytest.mark.logic
def test_speech_without_a_word_and_speech_of_two_people_are_listed() -> None:
    """Words from 0 to 300 ms; one speaks from 0 to 600 and another from 200 to 250, so only 300 to 600 has no word."""
    found = _found(_turns((0, 600, "A"), (200, 250, "B")), fx.words("one two three"))
    assert found == [(200, 250, OVERLAP), (300, 600, GAP)]


@pytest.mark.logic
def test_a_margin_counts_as_written_on_both_sides_of_a_word() -> None:
    """The word from 100 to 200 ms covers 50 to 250."""
    transcript = fx.words("one", times={"one": (100 * MS, 200 * MS)})
    assert _found(_turns((0, 400, "A")), transcript, 0.05) == [(0, 50, GAP), (250, 400, GAP)]


@pytest.mark.logic
def test_a_word_without_a_time_covers_the_time_between_the_timed_words_beside_it() -> None:
    """Of three words the middle one has no time: nothing between the others is without a word."""
    transcript = fx.words("one two three", times={"two": None})
    assert _found(_turns((0, 400, "A")), transcript) == [(300, 400, GAP)]


@pytest.mark.logic
def test_a_word_whose_time_is_not_known_covers_nothing() -> None:
    """Neither the word nor its segment has a time, so no speech counts as written."""
    transcript = fx.words("one two", times={"one": None, "two": None})
    assert _found(_turns((0, 400, "A")), transcript) == [(0, 400, GAP)]


@pytest.mark.logic
def test_a_segment_without_words_covers_its_time() -> None:
    """Before alignment the segments say where the text is."""
    assert _found(_turns((0, 400, "A")), fx.segments(("one two", 100, 300))) == [(0, 100, GAP), (300, 400, GAP)]


@pytest.mark.logic
def test_an_empty_transcript_leaves_all_speech_without_a_word() -> None:
    """Turns of one person that touch are one stretch, and one person never overlaps."""
    found = _found(_turns((0, 200, "A"), (100, 300, "A"), (300, 400, "B")), Transcript(segments=()))
    assert found == [(0, 400, GAP)]


@pytest.mark.logic
def test_a_recording_without_speech_has_no_rows() -> None:
    """No turn, no row; words where nobody was heard are noted, as the speech was then not compared."""
    assert _found(_turns(), fx.words("one two")) == []
    [note] = _result(_turns(), fx.words("one two"), 0.0)["notes"]
    assert note["counts"] == {"words_without_speech": 2}
    assert "notes" not in _result(_turns(), Transcript(segments=()), 0.0)
    assert "notes" not in _result(_turns((0, 400, "A")), fx.words("one two"), 0.0)


@pytest.mark.logic
@given(
    st.lists(st.tuples(st.integers(0, 30), st.integers(0, 8), st.sampled_from("ABC")), max_size=6),
    st.lists(st.tuples(st.integers(0, 30), st.integers(1, 8)), max_size=5),
    st.integers(0, 3),
)
def test_every_moment_is_told_as_counting_says(
    said: list[tuple[int, int, str]], written: list[tuple[int, int]], margin: int
) -> None:
    """Each ms is in a gap iff someone speaks and no segment is within the margin; in an overlap iff two speak."""
    turns = _turns(*sorted((a, a + n, who) for a, n, who in said))
    found = _found(turns, fx.segments(*((f"w{a}", a, a + n) for a, n in written)), margin / 1000)
    for t in range(40):
        speaking = {who for a, n, who in said if a <= t < a + n}
        word = any(a - margin <= t < a + n + margin for a, n in written)
        here = {label for a, b, label in found if a <= t < b}
        assert (GAP in here, OVERLAP in here) == (bool(speaking) and not word, len(speaking) > 1)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.unwritten_speech::", "audio.unwritten_speech/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
