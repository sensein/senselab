"""`check_robustness` with functions: statuses, the second run, flags, and what is printed."""

import json
import shutil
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
from senselab.evaluation.conditions import SETTINGS
from senselab.evaluation.robustness import RUNS_CAVEAT, shortened
from senselab.evaluation.time_limit import TimeLimitReached, time_limit
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import Events, Transcript, TranscriptNode
from senselab_core.runtime.datasets import RecordSet
from senselab_worker.faults import ContentFault, ResourceFault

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


def test_a_second_lack_of_memory_is_the_same_end() -> None:
    """Its message can say how much was free."""
    free = iter(range(9))

    def full(text: str) -> object:
        raise ResourceFault(f"CUDA out of memory: {next(free)} MiB is free")

    assert {(i.status, i.repeat) for i in _check(full).items} == {("failed", "same")}


def test_a_tool_without_an_output_on_any_recording_is_not_shown_to_run() -> None:
    """The print says so in a line of its own, whichever way each recording ended."""

    def refuses(text: str) -> object:
        if text == "one":
            return None
        raise ContentFault("not my language")

    def once(text: str) -> object:
        return "x" if text == "one" else refuses(text)

    given = sl.Dataset.from_records({"id": t, "inputs": {"text": t}} for t in ("one", "two"))
    said = str(check_robustness({"once": once, "never": refuses}, given, ONCE))
    assert "Not shown to run, as no recording gave an output: never\n" in said
    assert said.index("\nnever ") < said.index("\nonce ") and "gave nothing on any" not in said


def test_a_tool_that_gave_nothing_on_any_recording_has_a_line_of_its_own() -> None:
    """It ran, and nobody knows whether it can give something."""
    given = sl.Dataset.from_records({"id": t, "inputs": {"text": t}} for t in ("one", "two"))
    tools = {"silent": lambda text: "", "half": lambda text: "x" if text == "one" else ""}
    said = str(check_robustness(tools, given, ONCE))
    assert "Ran, but gave nothing on any recording: silent\n" in said and "Not shown to run" not in said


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


def test_a_tool_that_never_measures_anything_is_flagged() -> None:
    """Every value it gives says missing."""

    def reads(text: str) -> Events:
        rows = numpy.arange(len(text))
        missing = numpy.full(rows.size, numpy.nan)
        return Events(time_ns=rows, label=rows.astype(str), value=missing, clock_id="c", time_step_ns=1)

    given = sl.Dataset.from_mapping({t: {"text": t} for t in ("a", "to", "the")})
    [flag] = check_robustness({"mine": reads}, given, ONCE).flags
    assert (flag.recording, flag.kind) == (None, "never_measured")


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
    assert "length on stereo, six_channels: refused: one channel is needed" in text
    assert json.loads(json.dumps(result.to_dict()))["items"][0]["tool"] == "length"
    assert len(result.to_frame("items")) == len(status) and list(result.to_frame("flags").columns)


def test_messages_about_your_own_recordings_are_in_the_table_and_not_in_the_print() -> None:
    """An error can hold a path or a text, also one on a condition of your own beside the generated ones."""

    def fails(text: str) -> object:
        raise ValueError(f"cannot read {text}")

    result = _check(fails, ONCE)
    assert "ValueError" in str(result) and "cannot read" not in str(result)
    assert result.items[0].reason == "cannot read one"

    def says(path: Path) -> object:
        raise ValueError(f"transcript was {path.stem}")

    mine = Condition(
        "mine", "my own", "audio", lambda d: Path(shutil.copy(conditions("audio")[0].make(d), d / "secret.wav"))
    )
    text = str(check_robustness({"says": says}, [conditions("audio")[0], mine], ONCE))
    assert "transcript was clean" in text and "secret" not in text


def test_a_condition_that_cannot_be_made_fails_alone() -> None:
    """The others are tried; its error is in the table and, being your own, not in the print."""

    def broken(directory: Path) -> Path:
        raise OSError("no such microphone")

    given = [Condition("mine", "my microphone", "audio", broken), conditions("audio")[0]]
    result = check_robustness({"a": lambda path: path.stem, "b": lambda path: path.stem}, given, ONCE)
    assert [(i.tool, i.recording, i.status) for i in result.items] == [
        (tool, *row) for tool in "ab" for row in (("mine", "not_run"), ("clean", "ran"))
    ]
    assert "no such microphone" in result.items[0].reason and "no such microphone" not in str(result)
    with pytest.raises(ValueError, match="no condition could be made"):
        check_robustness({"a": lambda path: path}, given[:1], ONCE)


def test_an_output_that_cannot_be_copied_has_run_and_is_not_checked() -> None:
    """A lock cannot be copied; nothing is said of what it holds."""
    result = _check(lambda _: threading.Lock())
    assert {(i.status, i.repeat) for i in result.items} == {("ran", None)} and not result.flags
    assert "not checked: a lock cannot be copied" in str(result)


def test_an_empty_output_and_one_without_times_are_remarked_on() -> None:
    """Neither is a flag."""
    result = _check(lambda text: "" if text == "one" else text, ONCE)
    assert [(i.reason, i.empty) for i in result.items] == [("its output is empty", True), ("", False), ("", False)]
    assert not result.flags and any("no output of mine holds times" in note for note in result.notes)


def test_two_runs_a_rounding_apart_are_the_same_and_the_largest_difference_is_printed_once() -> None:
    """`same_rel` is of the largest number; the lines of one tool's numbers are one."""
    calls: list[str] = []

    def drifts(text: str) -> float:
        calls.append(text)
        by = {"one": 1e-6, "two": 1.0, "three": 2.0}[text]
        return 100.0 + by * (calls.count(text) - 1)

    result = _check(drifts)
    assert [i.repeat for i in result.items] == ["same", "differs", "differs"]
    assert (result.items[0].difference or 0) > 0
    assert "mine on b, c: numbers up to 2 apart" in str(result) and "draws random numbers" in str(result)
    assert {i.repeat for i in _check(drifts, CheckSettings(same_rel=1)).items} == {"same"}


def test_two_failures_with_different_errors_are_not_the_same() -> None:
    """The type and the message are compared."""
    calls: list[str] = []

    def fails(text: str) -> None:
        calls.append(text)
        raise ValueError(f"call {calls.count(text) if text == 'one' else 0}")

    result = _check(fails)
    assert [i.repeat for i in result.items] == ["differs", "same", "same"]
    assert "ContentFault" in str(result)


def test_a_tool_that_keeps_running_into_the_limit_is_ended_and_the_next_one_runs() -> None:
    """After `end_after` stops its other recordings are not run, and no stopped one is run again."""
    calls: list[str] = []

    def loops(text: str) -> None:
        calls.append(text)
        _spin()

    settings = CheckSettings(time_limit_s=0.05, end_after=2)
    result = check_robustness({"loops": loops, "fine": lambda text: text}, RECORDINGS, settings)
    assert [i.status for i in result.items] == ["stopped", "stopped", "not_run", "ran", "ran", "ran"]
    assert calls == ["one", "two"] and "given up, as the time limit stopped it 2 times" in str(result)
    header, *_ = text = str(result).split("\n\n")[1].splitlines()
    assert "too slow" in header and "not tried" in header and "same on 2nd run" in header
    assert "too slow: the time limit of 0.05 s passed; not tried: it was given up" in text[-1]
    assert "refused:" not in text[-1] and "too slow: stopped after the time limit of 0.05 s" in str(result)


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
        check_robustness({"never": never}, RecordSet([]))
    with pytest.raises(ValueError, match="'audio' or 'video'"):
        check_robustness({"never": never}, "sound")  # type: ignore[arg-type, unused-ignore]
    with pytest.raises(TypeError, match="from_mapping"):
        check_robustness({"never": never}, {"a": "a.wav"})  # type: ignore[arg-type, unused-ignore]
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


@pytest.mark.usefixtures("no_timer")
def test_a_time_limit_rings_again_and_is_not_swallowed() -> None:
    """A bare `except` that goes on is ended by a later ring, and one that returns is still past its limit."""
    caught: list[BaseException] = []

    def stubborn() -> None:
        while len(caught) < 3:
            try:
                _spin()
            except BaseException as error:  # noqa: BLE001 - what a tool may do
                caught.append(error)

    with pytest.raises(TimeLimitReached, match="went on after"), time_limit(0.05, again_s=0.05):
        stubborn()
    assert len(caught) == 3
    with pytest.raises(TimeLimitReached), time_limit(0.05):
        try:
            _spin()
        except BaseException as error:  # noqa: BLE001 - what a tool may do
            raise ValueError("mine") from error


def test_a_call_past_a_limit_that_could_not_end_it_says_so() -> None:
    """In another thread nothing rings."""
    found: list[RobustnessCheck] = []
    settings = CheckSettings(repeat=False, time_limit_s=1e-9)
    thread = threading.Thread(target=lambda: found.append(_check(lambda text: text, settings)))
    thread.start()
    thread.join(60)
    assert all("longer than the time limit" in i.reason and i.status == "ran" for i in found[0].items)


def test_without_a_timer_the_check_says_there_was_no_limit() -> None:
    """In another thread a function runs without the limit, and a note says it."""
    found: list[RobustnessCheck] = []
    thread = threading.Thread(target=lambda: found.append(_check(lambda text: text, ONCE)))
    thread.start()
    thread.join(60)
    assert [i.status for i in found[0].items] == ["ran"] * 3
    assert any("no time limit" in note for note in found[0].notes)


def test_a_long_reason_is_printed_with_its_start_and_its_end() -> None:
    """The end of a worker's output names the cause; a short reason is printed whole."""
    text = shortened(f"backend 'a' did not start:\n{'at line 3 ' * 90}\nImportError: no lib")
    assert text.startswith("backend 'a' did not start: at") and text.endswith("ImportError: no lib")
    assert " ... " in text and len(text) == SETTINGS["max_reason"]
    assert shortened("a\nb") == "a b"
