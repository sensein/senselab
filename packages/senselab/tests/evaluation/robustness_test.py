"""`check_robustness` with functions: statuses, the second run, flags, and what is printed."""

import json
import signal
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from senselab._api.call import ApiError
from senselab.evaluation import CheckSettings, Condition, RobustnessCheck, Tool, check_robustness, conditions
from senselab.evaluation.robustness import RUNS_CAVEAT
from senselab.evaluation.time_limit import TimeLimitReached, time_limit
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import Events, Transcript, TranscriptNode
from senselab_worker.faults import ContentFault

import senselab as sl

pytestmark = pytest.mark.logic

ONCE = CheckSettings(repeat=False)
WORDS = {"a": "one", "b": "two", "c": "three"}
RECORDINGS = sl.Dataset.from_mapping({i: {"text": t} for i, t in WORDS.items()})


def _check(tool: Any, settings: CheckSettings | None = None) -> RobustnessCheck:  # noqa: ANN401 - any tool
    return check_robustness({"mine": tool}, RECORDINGS, settings)


def _spin() -> None:
    while True:
        pass


def test_every_way_a_function_can_end_has_its_own_status() -> None:
    """A stated refusal, any other error, an absence, `None` and an endless loop are told apart, with their reasons."""

    def fickle(text: str) -> object:
        if text == "refuse":
            raise ContentFault("not my language")
        if text == "break":
            raise ValueError("bad shape")
        if text == "loop":
            try:
                _spin()
            except Exception:  # noqa: BLE001 - a tool that catches everything
                return "caught"
        return {"absent": Absent(cause_class="content", cause="no-speech"), "nothing": None}.get(text, text)

    names = ("fine", "refuse", "break", "loop", "absent", "nothing")
    given = sl.Dataset.from_mapping({n: {"text": n} for n in names})
    result = check_robustness({"mine": fickle}, given, CheckSettings(repeat=False, time_limit_s=0.2))
    rows = {i.recording: i for i in result.items}
    assert {n: (r.status, r.reason) for n, r in rows.items()} == {
        "fine": ("ran", ""),
        "refuse": ("refused", "not my language"),
        "break": ("failed", "bad shape"),
        "loop": ("stopped", "stopped after the time limit of 0.2 s"),
        "absent": ("absent", "no-speech"),
        "nothing": ("absent", "it gave None"),
    }
    assert [(f.recording, f.kind) for f in result.flags] == [("nothing", "no_reason")]
    assert all(r.seconds is not None and r.repeat is None for r in rows.values())


def test_the_second_run_calls_the_tool_again_and_says_how_it_differs() -> None:
    """Changed numbers, changed text and another way to end are each `differs`; an equal output is `same`."""
    calls: dict[str, int] = {}

    def drifts(text: str) -> object:
        calls[text] = calls.get(text, 0) + 1
        if text == "three" and calls[text] > 1:
            raise RuntimeError("lost")
        return {"one": {"level": 1.0}, "two": {"level": 1 + calls[text] / 4}, "three": "x"}[text]

    a, b, c = _check(drifts).items
    assert set(calls.values()) == {2}
    assert (a.repeat, a.difference) == ("same", 0)
    assert (b.repeat, b.difference) == ("differs", 0.25)
    assert (c.status, c.repeat, c.difference) == ("ran", "differs", None) and "then failed: lost" in c.repeat_reason
    said = _check(lambda text: (text, calls.setdefault("n", 0), calls.update(n=calls["n"] + 1))[:2])
    assert {i.repeat for i in said.items} == {"differs"}


def test_an_output_that_cannot_be_compared_says_so() -> None:
    """An object without an equality is neither the same nor different."""
    first, *_ = _check(lambda _: object()).items
    assert (first.repeat, first.status) == (None, "ran") and "cannot be compared" in first.repeat_reason


def test_flags_follow_the_types_of_an_output_and_the_ranges_given() -> None:
    """A time outside the recording, a value outside a range and NaN are flagged; what is right is not."""
    given = sl.Dataset.from_records({"id": i, "inputs": {"n": i}, "sidecar": {"duration_s": 1}} for i in ("ok", "bad"))

    def measure(n: str) -> object:
        bad = n == "bad"
        at = Events.model_validate(
            {
                "time_ns": [-20 if bad else 0, 10**9 + (30 if bad else 10)],
                "label": [n, n],
                "value": None,
                "clock_id": "any",
                "time_step_ns": 10,
            }
        )
        return {"at": at, "sure": numpy.asarray([0.5, 2.0 if bad else 1.0]), "level": float("nan") if bad else 1.0}

    result = check_robustness({"m": measure}, given, CheckSettings(repeat=False, ranges={"sure": (0, 1)}))
    assert [(f.recording, f.kind) for f in result.flags] == [
        ("bad", "time_outside_recording"),
        ("bad", "value_outside_range"),
        ("bad", "no_value"),
    ]
    assert "sure has 1 of 2 values outside 0 to 1, as far as 2" in {f.message for f in result.flags}


def test_one_answer_to_every_recording_is_flagged_whatever_it_says_of_the_recording() -> None:
    """Transcripts of one text are one answer; two recordings are too few to say so, and a different one ends it."""

    def says(text: str) -> Transcript:
        return Transcript(segments=(TranscriptNode(text="thank you", confidence=1 / len(text)),))

    [flag] = _check(says, ONCE).flags
    assert (flag.recording, flag.kind) == (None, "same_answer") and "all 3 recordings" in flag.message
    assert not _check(says, CheckSettings(repeat=False, same_answer_min=4)).flags
    assert not _check(lambda text: text, ONCE).flags


def test_a_tool_runs_over_the_generated_sounds_and_the_result_reads_well() -> None:
    """Each condition is a row with what it is; the reasons are printed, and the result says it is not accuracy."""

    def one_channel(path: Path) -> dict[str, float]:
        samples, rate = soundfile.read(path)
        if samples.ndim > 1:
            raise ContentFault("one channel is needed")
        return {"length_s": len(samples) / rate}

    result = check_robustness({"length": one_channel}, "audio", ONCE)
    status = {i.recording: i.status for i in result.items}
    assert status.keys() == {c.name for c in conditions("audio")}
    assert {n for n, s in status.items() if s != "ran"} == {"stereo", "six_channels"}
    text = str(result)
    assert text.startswith(RUNS_CAVEAT) and "digital silence" in text
    assert "length on six_channels, stereo: refused: one channel is needed" in text
    assert json.loads(json.dumps(result.to_dict()))["items"][0]["tool"] == "length"
    assert len(result.to_frame("items")) == len(status) and list(result.to_frame("flags").columns)


def test_messages_about_your_own_recordings_are_in_the_table_and_not_in_the_print() -> None:
    """An error can hold a path or a text."""

    def fails(text: str) -> object:
        raise ValueError(f"cannot read {text}")

    result = _check(fails, ONCE)
    assert "ValueError" in str(result) and "cannot read" not in str(result)
    assert result.items[0].reason == "cannot read one"


def test_your_own_conditions_and_a_kept_directory(tmp_path: Path) -> None:
    """A condition's file is where its function puts it; each check has a new directory in the one given."""
    seen: list[Path] = []

    def see(path: Path) -> None:
        seen.append(path)

    def make(directory: Path) -> Path:
        soundfile.write(directory / "mine.wav", numpy.zeros(800), 8000)
        return directory / "mine.wav"

    mine = [Condition("mine", "my microphone", "audio", make)]
    for _ in range(2):
        check_robustness({"see": Tool(see, bind={"path": "audio"})}, mine, ONCE, tmp_path)
    assert len({p.parent for p in seen}) == 2 and all(p.is_file() and p.parent.parent == tmp_path for p in seen)


def test_a_check_that_cannot_be_made_is_refused_before_a_tool_runs() -> None:
    """Outputs instead of a tool, no recording, a wrong name and a task the recordings do not fit each say so."""

    def never(text: str) -> object:
        raise AssertionError(text)

    with pytest.raises(ValueError, match="mapping of outputs"):
        check_robustness({"never": never, "given": {"a": 1}}, RECORDINGS)
    with pytest.raises(ValueError, match="at least one recording"):
        check_robustness({"never": never}, sl.Dataset.from_mapping({}))
    with pytest.raises(ValueError, match="'audio' or 'video'"):
        check_robustness({"never": never}, "sound")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="from_mapping"):
        check_robustness({"never": never}, {"a": "a.wav"})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no input 'sound'"):
        _check(Tool(never, bind={"text": "sound"}))
    with pytest.raises(ApiError):
        check_robustness({"never": never, "task": sl.signal.Crop()}, RECORDINGS)


@pytest.fixture
def no_timer() -> Iterator[None]:
    """Run without the timer a test runner set, and put it back."""
    held = signal.setitimer(signal.ITIMER_REAL, 0)
    handler = signal.getsignal(signal.SIGALRM)
    yield
    signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, *held)


@pytest.mark.usefixtures("no_timer")
def test_a_time_limit_ends_its_block_only_and_leaves_an_outer_timer() -> None:
    """The timer in force before is set again, and one that would ring first is not replaced."""
    signal.signal(signal.SIGALRM, signal.SIG_IGN)
    signal.setitimer(signal.ITIMER_REAL, 1000)
    with pytest.raises(TimeLimitReached), time_limit(0.05):
        _spin()
    assert 0 < signal.getitimer(signal.ITIMER_REAL)[0] <= 1000
    assert signal.getsignal(signal.SIGALRM) is signal.SIG_IGN
    with time_limit(2000):
        assert signal.getsignal(signal.SIGALRM) is signal.SIG_IGN


def test_without_a_timer_the_check_says_there_was_no_limit() -> None:
    """In another thread a function runs without the limit, and a note says it."""
    found: list[RobustnessCheck] = []
    thread = threading.Thread(target=lambda: found.append(_check(lambda text: text, ONCE)))
    thread.start()
    thread.join(60)
    assert [i.status for i in found[0].items] == ["ran"] * 3
    assert any("no time limit" in note for note in found[0].notes)
