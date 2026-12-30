"""What two outputs differ by, whatever their type, and the numbers and times one holds."""

import math
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.packaged import packaged_registry
from senselab.audio.tasks.word_consensus.consensus import WordConsensusParams, consensus
from senselab.evaluation import check_robustness
from senselab.evaluation.outputs import (
    ABOUT_INPUT,
    Apart,
    Column,
    Times,
    columns,
    difference,
    has_times,
    is_empty,
    times,
)
from senselab.evaluation.plausibility import implausible, never_measured, same_answer, unmeasured
from senselab.evaluation.robustness import CheckRow
from senselab.signal.tasks import summarize
from senselab_core.kernel.declare import kernel_types, member_type
from senselab_core.kernel.option_probabilities import OptionProbabilities
from senselab_core.kernel.results import Embedding, EmbeddingRows, Intervals, TextSpans, Transcript, TranscriptNode
from senselab_core.kernel.signals import ChannelInfo, IrregularGroup, PlainText, Recording, RegularGroup
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.kernel.word_comparison import WordComparison
from senselab_core.runtime.audio_io import open_audio
from senselab_core.testing.synth import tone, write_wav
from senselab_core.testing.synth_video import synth_video
from senselab_core.testing.values import registered_types, samples_of

import senselab as sl

pytestmark = pytest.mark.logic


def _turns(value: float = 1.0, clock: str = "one", label: str = "a") -> Intervals:
    return Intervals.model_validate(
        {
            "start_ns": [0, 5],
            "end_ns": [5, 9],
            "label": [label, "b"],
            "clock_id": clock,
            "time_step_ns": 1,
            "value_names": ["level"],
            "value_units": ["dB"],
            "values": [[value], [float("nan")]],
        }
    )


@pytest.mark.parametrize(
    ("first", "second", "apart"),
    [
        (_turns(), _turns(), 0),
        (_turns(), _turns(clock="two"), 0),
        (_turns(), _turns(1.5), 0.5),
        (_turns(), _turns(label="c"), None),
        (_turns(), _turns(float("nan")), None),
        (Embedding(vector=[1, 2], space="s"), Embedding(vector=[1, 4], space="s"), 2),
        (Embedding(vector=[1, 2], space="s"), Embedding(vector=[1, 2, 3], space="s"), None),
        ({"a": [1, 2]}, {"a": [1, 2]}, 0),
        ({"a": [1, 2]}, {"b": [1, 2]}, None),
        ([1, "x"], [3, "x"], 2),
        ([], [1.0], None),
        (1, 1.0, None),
        (numpy.array([True]), numpy.array([False]), None),
        (float("inf"), float("inf"), 0),
        (None, None, 0),
    ],
)
def test_the_difference_of_two_outputs(first: Any, second: Any, apart: float | None) -> None:  # noqa: ANN401
    """Numbers give the largest difference; anything else that differs gives None, a clock's name nothing."""
    found = difference(first, second)
    assert (found and found.largest) == apart


@pytest.mark.parametrize(
    ("first", "second", "part"),
    [(1000.0, 1000.5, 0.0005), ([4.0, 0.0], [4.0, 1.0], 0.25), (3, 4, float("inf")), (float("inf"), 1.0, float("inf"))],
)
def test_the_part_of_a_difference_is_of_the_largest_number(first: Any, second: Any, part: float) -> None:  # noqa: ANN401
    """Whole numbers, such as counts and times in ns, are never a little apart."""
    found = difference(first, second)
    assert found is not None and found.part == pytest.approx(part, rel=1e-3)


def _samples(port: str) -> list[Any]:
    """The kernel's own samples of each type that an output port `port` can hold, and both answers of a `bool`."""
    if port == "bool":
        return [True, False]
    types = sorted(registered_types(), key=lambda t: f"{t.__module__}.{t.__qualname__}")
    return [v for t in types for v in samples_of(t) if isinstance(v, kernel_types()[port])]


OUTPUT_TYPES = pytest.mark.parametrize(
    "port", sorted({member_type(p) for t in packaged_registry().tasks() for p in t.outputs.values()})
)


@OUTPUT_TYPES
def test_an_output_of_every_type_a_task_gives_is_read(port: str) -> None:
    """With a clock or without one, and the same as itself."""
    held = _samples(port)
    assert not all(map(is_empty, held))
    for value in held:
        assert difference(value, value) == Apart()
        assert has_times(value) or not list(times(value))
        assert all(isinstance(column, Column) for column in columns(value))


def _checked(values: list[Any]) -> Sequence[CheckRow]:
    """The rows of a check of one tool for each of `values`, which it gives for every recording."""
    recordings = sl.Dataset.from_mapping({"one": {"payload": 1}})
    tools = {f"tool {i}": lambda payload, value=value: value for i, value in enumerate(values)}
    return check_robustness(tools, recordings).items


@OUTPUT_TYPES
def test_a_check_ends_with_a_result_for_an_output_of_every_type(port: str) -> None:
    """Whatever else is said of the kernel's samples: each tool ran, and only an empty output is called empty."""
    held = _samples(port)
    rows = _checked(held)
    assert [row.status for row in rows] == ["ran"] * len(held)
    assert ["its output is empty" in row.reason for row in rows] == [is_empty(v) for v in held]


def test_a_check_says_that_a_recording_without_a_sample_is_empty(tmp_path: Path) -> None:
    """A valid file of 0 s."""
    path = tmp_path / "none.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16_000, 0, "NONE", ""))
    [row] = _checked([open_audio(str(path))])
    assert (row.status, row.reason) == ("ran", "its output is empty")


NO_ROW, NO_SAMPLE = numpy.zeros(0, int), numpy.zeros((1, 0))
HR = (ChannelInfo(name="hr", type="hr", units="bpm"),)
NO_GROUP = RegularGroup(channels=HR, sampling_rate=1.0, data=NO_SAMPLE)
NO_WORD = consensus([Transcript(segments=())], WordConsensusParams())[1]
NOTHING = [
    NO_WORD,
    OptionProbabilities(question=(), option=(), probability=[]),
    WordComparison(status=(), expected=(), said=(), span=()),
    Transcript(segments=()),
    PlainText(content=""),
    TextSpans(text=PlainText(content="a").identity, length=1, start=NO_ROW, end=NO_ROW, label=[]),
    Recording(
        groups={"a": NO_GROUP, "b": IrregularGroup(channels=HR, timestamps_ns=NO_ROW, data=NO_SAMPLE)},
        anchor=tone(100, duration_s=0.1).anchor,
    ),
]


@pytest.mark.parametrize("value", ["", " ", [], {}, {"a": []}, numpy.zeros(0), *NOTHING])
def test_an_empty_output_holds_nothing(value: object) -> None:
    """No text, row or item."""
    assert is_empty(value)


@pytest.mark.parametrize("value", [0, False, "a", {"a": 0}, numpy.zeros(1), _turns()])
def test_zero_and_no_are_an_output(value: object) -> None:
    """A count of none is an answer."""
    assert not is_empty(value)


@pytest.mark.parametrize("value", [{"persons": 0}, [], "en", {"language": "en"}, False, ""])
def test_one_answer_that_can_be_right_for_a_whole_set_is_not_flagged(value: object) -> None:
    """Nothing found, or one label."""
    assert not same_answer([value] * 5, 3)


def _table(**columns: list[float]) -> Intervals:
    """Return one row per number of `columns`, a second each."""
    rows = len(next(iter(columns.values())))
    return Intervals(
        start_ns=numpy.arange(rows) * 10**9,
        end_ns=numpy.arange(1, rows + 1) * 10**9,
        label=numpy.array(["a"] * rows),
        clock_id="c",
        time_step_ns=1,
        values=numpy.array(list(columns.values())).T,
        value_names=tuple(columns),
        value_units=("1",) * len(columns),
    )


def test_a_table_of_zero_counts_is_nothing_found() -> None:
    """The faults counted in a clean recording; a score of 0 and other counts are an answer."""
    zeros = _table(clipped=[0.0, 0.0], late=[0.0, math.nan])
    assert not same_answer([zeros.model_copy(update={"value_units": ("count",) * 2})] * 5, 3)
    assert same_answer([zeros] * 5, 3) and same_answer([_table(late=[0.0, 0.1])] * 5, 3) and same_answer([0.0] * 5, 3)


def test_a_tool_that_measured_nothing_at_all_is_told_from_one_that_did_once() -> None:
    """Every value of every column is missing; outputs without a row count for neither."""
    nothing, one = _table(f0=[math.nan] * 2, hnr=[math.nan] * 2), _table(f0=[math.nan] * 2, hnr=[math.nan, 1.0])
    assert never_measured([{"track": nothing}, *[nothing] * 2, []], 3)
    assert not never_measured([nothing, nothing, one], 3) and not never_measured([nothing, nothing, []], 3)
    assert not never_measured(["a"] * 3, 3) and not never_measured([{"n": 3, "f0": nothing}] * 3, 3)


def test_a_count_of_zero_beside_missing_statistics_measures_nothing() -> None:
    """The two outputs of `signal.summarize`, over as many rows as there are groups and with nothing measured."""

    def summarized(hz: float) -> dict[str, object]:
        rows = _turns().model_copy(update={"values": numpy.full((2, 1), hz), "value_units": ("Hz",)})
        params = {"stats": ["mean", "std"], "over": "label", "backend_params": {}}
        [result] = summarize.handle(None, [{"id": "a", "inputs": {"measures": wire_form(rows)}}], params)
        return {port: from_wire_form(form) for port, form in result["outputs"].items()}

    nothing = [summarized(math.nan)] * 3
    assert never_measured(nothing, 3) and not same_answer(nothing, 3)
    assert not never_measured([*nothing[1:], summarized(100.0)], 3)
    assert not never_measured([_table(n=[0.0])] * 3, 3)


def test_a_column_given_as_missing_is_named_and_no_sign() -> None:
    """A measure the input does not allow, such as one of confidences that were not given."""
    given = _table(wer=[0.5, math.nan], confidence=[math.nan] * 2)
    assert (implausible(given, 5.0, {}, 0), unmeasured(given)) == ({}, ("confidence",))
    assert set(implausible({"level": math.nan}, 5.0, {}, 0)) == {"no_value"}


def test_a_nan_that_a_type_declares_as_missing_is_no_sign() -> None:
    """A row without an embedding, whose cause the type holds beside it."""
    rows = EmbeddingRows(vectors=numpy.array([[1.0, 0.0], [math.nan] * 2]), missing=(None, "too-small"), space="s")
    assert implausible({"faces": rows}, 5.0, {}, 0) == {} and unmeasured(rows) == ()
    word = Transcript(segments=(TranscriptNode(text="a", children=(TranscriptNode(text="a"),)),))
    agreement = consensus([word], WordConsensusParams())[1]
    assert implausible({"agreement": agreement}, 5.0, {}, 0) == {}


@pytest.mark.parametrize("value", ["thank you", 0.7, {"language": "en", "sure": 0.7}, _turns()])
def test_one_answer_that_can_hardly_be_is_flagged(value: object) -> None:
    """A text of several words, or a number."""
    assert same_answer([value] * 5, 3)


def test_a_file_is_compared_by_its_content_and_not_its_place(tmp_path: Path) -> None:
    """Two files of one sound or video are the same; samples a little apart give how far."""
    low, high = tone(100, duration_s=0.1, amplitude=0.25), tone(100, duration_s=0.1, amplitude=0.5)
    one, two = (open_audio(write_wav(low, tmp_path / f"{n}.wav")) for n in "ab")
    louder = difference(low, high)
    assert difference(one, two) == Apart() and louder is not None and louder.largest == pytest.approx(0.25, abs=1e-3)
    films = [synth_video(tmp_path / f"{i}.avi", frames=1 + i // 2) for i in range(3)]
    assert (difference(films[0], films[1]), difference(films[0], films[2])) == (Apart(), None)


def test_the_same_answer_to_two_recordings_differs_only_in_what_it_says_of_them() -> None:
    """A transcript's answer is its text and that of spans over a text their offsets, not the text they are over."""

    def said(text: str, end: int) -> Transcript:
        span = Span(start_ns=0, end_ns=end, clock_id=f"clock {end}")
        return Transcript(segments=(TranscriptNode(text=text, span=span),), extent=span, time_step_ns=end)

    assert (
        difference(said("oak", 5), said("oak", 7), ABOUT_INPUT) == Apart() != difference(said("oak", 5), said("oak", 7))
    )
    assert difference(said("oak", 5), said("elm", 5), ABOUT_INPUT) is None
    first, second = (
        TextSpans.over(PlainText(content=t), start=[0], end=[2], label=["name"]) for t in ("ann here", "bob is here")
    )
    assert difference(first, second, ABOUT_INPUT) == Apart() and difference(first, second) is None


def test_the_columns_and_times_of_an_output(tmp_path: Path) -> None:
    """Each number has its name and unit, a sound's samples are read, and a span's step is that of what holds it."""

    def told(value: object) -> list[tuple[str, str | None, int, bool]]:
        return [(c.name, c.unit, c.values.size, c.may_miss) for c in columns(value)]

    assert told({"turns": _turns(), "score": 0.5, "text": "x", "on": True}) == [
        ("level", "dB", 2, True),
        ("score", None, 1, False),
    ]
    sound = open_audio(write_wav(tone(100, duration_s=0.1), tmp_path / "a.wav"))
    assert told([sound]) == [("ch0", "FS", 1600, True)]
    span = Span(start_ns=2, end_ns=7, clock_id="c")
    spoken = Transcript(segments=(TranscriptNode(text="oak", span=span),), extent=span, time_step_ns=3)
    assert set(times({"words": spoken, "turns": [_turns()]})) == {Times(2, 7, 3), Times(0, 9, 1)}
    assert isinstance(next(iter(columns(1.0))), Column)


def test_an_output_that_cannot_be_read_is_said_to_be_unchecked() -> None:
    """An output that holds itself stops nothing."""
    loop: list[object] = []
    loop.append(loop)
    assert implausible(loop, 1.0, {}, 1) == {"unchecked": "its values could not be read: RecursionError"}
