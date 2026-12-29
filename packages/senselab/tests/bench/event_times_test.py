"""`benchmarks/event_times.py`: the table of events, what a tool is scored by, and which tools are refused."""

import importlib.util
import io
import json
import sys
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from email.message import Message
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy
import pytest
from senselab_core.kernel.results import Events, Intervals
from senselab_core.runtime.fetch import DataManifest
from senselab_core.runtime.network import Offline

pytestmark = pytest.mark.logic

BENCHMARKS = Path(__file__).resolve().parents[4] / "benchmarks"
S = 1_000_000_000


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("event_times", BENCHMARKS / "event_times.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _module()
VIDEO = {"events": [[5.0, 6.0], [20.0, 24.0]], "seconds": 30.0}


def _instants(*seconds: float) -> Events:
    times = numpy.array([round(s * S) for s in seconds], dtype=numpy.int64)
    label = numpy.array(["event"] * len(seconds), dtype=str)
    return Events(time_ns=times, label=label, value=None, clock_id="video", time_step_ns=S // 10)


def _spans(*seconds: tuple[float, float]) -> Intervals:
    start, end = (numpy.array([round(s[i] * S) for s in seconds], dtype=numpy.int64) for i in (0, 1))
    label = numpy.array(["event"] * len(seconds), dtype=str)
    return Intervals(start_ns=start, end_ns=end, label=label, clock_id="video", time_step_ns=S // 10)


@pytest.mark.parametrize(
    ("answers", "found", "right"),
    [
        (_instants(5, 20), 1.0, 1.0),
        (_instants(6, 19), 1.0, 1.0),
        (_instants(6.001, 18.999), 0.0, 0.0),
        (_instants(20, 5), 1.0, 1.0),
        (_instants(4.8, 5.1, 5.3), 0.5, 1 / 3),
        (_instants(23), 0.0, 0.0),
        (_instants(), 0.0, 0.0),
        (_spans((4.3, 4.9)), 0.5, 1.0),
        (_spans((4.5, 5.5)), 0.5, 1.0),
        (_spans((3, 5)), 0.0, 0.0),
    ],
    ids=[
        "exact",
        "a second off",
        "just more",
        "any order",
        "three for one event",
        "inside an event, late",
        "none",
        "near, not touching",
        "near and touching",
        "an end is no start",
    ],
)
def test_an_event_is_found_by_one_answer_near_its_start(
    answers: Events | Intervals, found: float, right: float
) -> None:
    """The other answers count against precision, whether they touch an event or not."""
    assert bench.starts_found(VIDEO, answers).value == pytest.approx(found)
    assert bench.precision(VIDEO, answers).value == pytest.approx(right)


def test_one_answer_between_two_events_finds_one() -> None:
    """An answer is not used twice."""
    close = {"events": [[5.0, 5.4], [5.8, 6.2]], "seconds": 30.0}
    assert bench.starts_found(close, _instants(5.4)).value == 0.5
    assert bench.starts_found(close, _instants(5.4, 5.5)).value == 1.0


def test_evenly_spaced_answers_get_nothing() -> None:
    """An answer each second finds every start and scores 0; two right ones score far more."""
    many = _instants(*range(30))
    assert bench.starts_found(VIDEO, many).value == 1.0
    assert bench.starts_less_chance(VIDEO, many).value == pytest.approx(0.0)
    assert bench.precision(VIDEO, many).value == pytest.approx(2 / 30)
    # Two answers 15 s apart, placed every 0.25 s: 9 of the 60 placings are within a second of each start.
    assert bench.starts_less_chance(VIDEO, _instants(5, 20)).value == pytest.approx(1 - 9 / 60)


@pytest.mark.parametrize("answers", [[5, 20.0], (5, 20), numpy.array([5.0, 20.0]), [], _instants(5), _spans((5, 6))])
def test_a_tool_may_answer_with_seconds(answers: Any) -> None:  # noqa: ANN401 - each kind of answer
    """A list, a tuple or an array of seconds becomes `Events`; the package's own types stay as they are."""
    found = bench.answered(answers)
    if isinstance(answers, Events | Intervals):
        assert found is answers
    else:
        assert found.time_ns.tolist() == [round(s * S) for s in answers]


@pytest.mark.parametrize("answers", [None, 5.0, [[5.0, 6.0]], [float("nan")], ["five"], {"start": 5}])
def test_another_answer_is_refused_with_what_to_return(answers: Any) -> None:  # noqa: ANN401 - a wrong answer
    """None is no answer; a tool that finds nothing says so with an empty list."""
    with pytest.raises(TypeError, match="a list of seconds, empty when nothing is found"):
        bench.answered(answers)


def _held(tmp_path: Path, count: int) -> tuple[dict[str, Any], dict[str, Path]]:
    shapes = ("landscape", "upright")
    held = {f"m/{i}.mp4": {**VIDEO, "definition": f"what {i}", "shape": shapes[i % 2]} for i in range(count)}
    files = {name: tmp_path / Path(name).name for name in held}
    for path in files.values():
        path.write_bytes(b"")
    return held, files


def test_the_report_has_each_tool_over_all_videos_and_by_shape(tmp_path: Path) -> None:
    """A tool gets the path and the definition; an interval is given from 60 videos up."""
    held, files = _held(tmp_path, 60)
    seen = []

    def right(video: Path, label: str) -> Events:
        seen.append((Path(video).name, label))
        return _instants(5, 20)

    report = bench.compare({"right": right, "blind": lambda video, label: _instants(*range(30))}, held, files)
    assert sorted(seen) == sorted((f"{i}.mp4", f"what {i}") for i in range(60))
    assert "| right | all, 60 | 120 | 100 % | 85 % | 100 % | +33 |" in report
    assert "| blind | upright, 30 | 60 | 100 % | 0 % | 7 % | -52 |" in report
    assert "below the minimum of 60" not in report
    # Of the blind tools, one answer at 1.5 s finds nothing here. Every 4 s from 1 to 25 s finds both starts; 29 of
    # the 60 placings of 7 evenly spaced answers find each.
    assert "| every 4 s, blind | all, 60 | 120 | 100 % | 52 % | 29 % | +0 |" in report
    assert "| one at 1.5 s, blind | all, 60 | 120 | 0 % | -8 % | 0 % | -60 |" in report
    held, files = _held(tmp_path, 59)
    assert "below the minimum of 60" in bench.compare({"right": right}, held, files)


def test_a_tool_that_does_not_look_is_shown_to_be_no_better_than_a_fixed_guess(tmp_path: Path) -> None:
    """Events come early, so it scores above 0; its difference from the better blind tool is what shows it."""
    early = {"events": [[1.0, 2.0], [9.0, 10.0]], "seconds": 30.0, "shape": "landscape"}
    late = {"events": [[12.0, 13.0], [16.0, 17.0]], "seconds": 30.0, "shape": "upright"}
    held, files = _held(tmp_path, 60)
    held = {name: {**(late if i % 3 == 0 else early), "definition": "what"} for i, name in enumerate(held)}
    report = bench.compare({"guess": lambda video, label: _instants(1.5)}, held, files)
    (row,) = [line.split(" | ") for line in report.splitlines() if line.startswith("| guess | all")]
    (same,) = [line.split(" | ") for line in report.splitlines() if line.startswith("| one at 1.5 s, blind | all")]
    assert float(row[4].removesuffix(" %")) > 0
    assert row[1:] == same[1:]
    # Every 4 s finds all of them, and an early one more than this tool in each video.
    value, low, high = (int(n) for n in row[-1].removesuffix(") |").replace(" (", " to ").split(" to "))
    assert low < value < high < 0


def _raises(video: Path, label: str) -> Events:
    raise RuntimeError("too hard")


@pytest.mark.parametrize(
    ("hard", "said"),
    [(_raises, "too hard"), (lambda video, label: None, "a list of seconds")],
    ids=["error", "nothing returned"],
)
def test_a_tool_that_skips_a_video_is_refused_and_the_others_are_scored(
    tmp_path: Path, hard: Callable[..., Any], said: str
) -> None:
    """It is not scored on its other answers; its videos and the reason are listed."""
    held, files = _held(tmp_path, 4)

    def skips(video: Path, label: str) -> Any:  # noqa: ANN401 - what a wrong tool returns
        return hard(video, label) if Path(video).name in {"1.mp4", "2.mp4"} else _instants(5, 20)

    report = bench.compare({"skips": skips, "right": lambda video, label: [5, 20]}, held, files)
    (refused,) = [line for line in report.splitlines() if "skips" in line]
    assert refused.startswith("- skips on 2 of 4 videos: ") and said in refused
    assert refused.endswith(": m/1.mp4, m/2.mp4")
    assert "| right | all, 4 | 8 | 100 % | 85 % | 100 % |" in report
    alone = bench.compare({"skips": skips}, held, files)
    assert "- skips on 2 of 4 videos: " in alone and "| skips |" not in alone


def test_the_table_is_of_the_pinned_videos() -> None:
    """Every video is in a manifest, with its events in order and inside it."""
    held = bench.videos()
    pinned = {
        f"{m.name}/{f.path}"
        for name in {n.split("/")[0] for n in held}
        for m in [DataManifest.load(BENCHMARKS / "manifests" / f"{name}.yaml")]
        for f in m.files
        if f.path.endswith((".mp4", ".avi"))
    }
    assert held.keys() == pinned and len(held) == 70
    assert sum(len(v["events"]) for v in held.values()) == 198
    for video in held.values():
        times = [t for event in video["events"] for t in event]
        assert times == sorted(times) and 0 <= times[0] and times[-1] <= video["seconds"]


GUESS = "def find(video, label):\n    return [1.5]\n"


def _run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *given: str, **tools: str) -> dict[str, Any]:
    """Run a step, in `tmp_path`, with the text of each of `tools` in a file of its name."""
    asked: dict[str, Any] = {}

    def fetch(manifest: DataManifest, network: str, **_: object) -> Mapping[str, Path]:
        asked[manifest.name] = (network, manifest.version, [f.path for f in manifest.files])
        return {f.path: tmp_path / f"{manifest.name}-{f.path}" for f in manifest.files}

    monkeypatch.setattr(bench, "fetch", fetch)
    monkeypatch.chdir(tmp_path)
    for name, text in tools.items():
        (tmp_path / f"{name}.py").write_text(text)
    bench.main([*given, *(str(tmp_path / f"{name}.py") for name in tools)])
    return asked


def test_a_video_left_out_is_said_and_not_fetched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run goes on without it, under a version of its own in the cache; an unknown name is refused."""
    whole = _run(monkeypatch, tmp_path, "run", even=GUESS)
    assert "70 of 70 videos.\n" in capsys.readouterr().out
    gone = "perception-test-actions/video_3.mp4"
    some = _run(monkeypatch, tmp_path, "run", "--without", gone, even=GUESS)
    out = capsys.readouterr().out
    assert f"69 of 70 videos. Left out: {gone}." in out and "| even | all, 69 |" in out
    network, version, files = some["perception-test-actions"]
    assert network == "offline" and "video_3.mp4" not in files and len(files) == 67
    assert version != whole["perception-test-actions"][1]
    _run(monkeypatch, tmp_path, "run", str(tmp_path / "even.py"), "--without", gone, later=GUESS)
    out = capsys.readouterr().out
    assert "| even | all, 69 |" in out and "| later | all, 69 |" in out
    with pytest.raises(SystemExit, match="not in the table: video_3"):
        _run(monkeypatch, tmp_path, "fetch", "--without", "video_3")


def test_the_answers_are_saved_as_they_come_and_can_be_scored_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run stopped in its last video leaves the answers before it; a whole run's file stands for its tools."""
    stopped = (
        "from pathlib import Path\nasked = []\ndef find(video, label):\n    asked.append(video)\n"
        "    (saved,) = Path.cwd().glob('event_times-*.jsonl')\n"
        "    if len(asked) == 70:\n        raise KeyboardInterrupt(len(saved.read_text().splitlines()))\n"
        "    return [1.5]\n"
    )
    with pytest.raises(KeyboardInterrupt, match="69"):
        _run(monkeypatch, tmp_path, "run", stopped=stopped)
    (saved,) = tmp_path.glob("event_times-*.jsonl")
    rows = [json.loads(line) for line in saved.read_text().splitlines()]
    assert len(rows) == 69 and all(r["tool"] == "stopped" and r["seconds"] == [1.5] for r in rows)
    capsys.readouterr()
    _run(monkeypatch, tmp_path, "run", str(saved))
    assert "- stopped on 1 of 70 videos: no answer saved" in capsys.readouterr().out
    saved.unlink()

    fails = "def find(video, label):\n    raise RuntimeError('too hard')\n"
    _run(monkeypatch, tmp_path, "run", guess=GUESS, fails=fails)
    first = capsys.readouterr().out
    (saved,) = tmp_path.glob("event_times-*.jsonl")
    assert str(saved.name) in first
    _run(monkeypatch, tmp_path, "run", str(saved))
    again = capsys.readouterr().out
    assert "- fails on 70 of 70 videos: " in again and "too hard" in again
    assert [x for x in again.splitlines() if x.startswith("| guess")] == [
        x for x in first.splitlines() if x.startswith("| guess")
    ]
    assert list(tmp_path.glob("event_times-*.jsonl")) == [saved]


def test_a_tool_file_loads_as_a_script_does(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It may import a file beside it, and have a dataclass with postponed annotations."""
    monkeypatch.setattr(sys, "path", [*sys.path])
    (tmp_path / "beside_the_tool.py").write_text("ANSWER = 1.5\n")
    tool = (
        "from __future__ import annotations\nfrom dataclasses import dataclass\nfrom beside_the_tool import ANSWER\n"
        "@dataclass\nclass Answer:\n    at: float\n"
        "def find(video, label):\n    return [Answer(ANSWER).at]\n"
    )
    _run(monkeypatch, tmp_path, "run", tool=tool)
    assert "| tool | all, 70 | 198 |" in capsys.readouterr().out


def test_a_first_mistake_gets_a_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing file, no file, a file without `find`, a name used twice, two folders, and videos not downloaded."""
    guess, other = tmp_path / "guess.py", tmp_path / "other" / "tool.py"
    other.parent.mkdir()
    for path in (guess, other):
        path.write_text(GUESS)
    for given, said in (
        ([str(tmp_path / "absent.py")], "absent.py: no such file"),
        ([], "give the file of a tool"),
        ([str(guess), str(guess)], "guess: two tools of this name"),
        ([str(guess), str(other)], "tools in two folders"),
    ):
        with pytest.raises(SystemExit):
            _run(monkeypatch, tmp_path, "run", *given)
        assert said in capsys.readouterr().err
    with pytest.raises(SystemExit, match="empty.py has no function `find"):
        _run(monkeypatch, tmp_path, "run", empty="")

    def offline(*_: object, **__: object) -> None:
        raise Offline("not in the cache")

    monkeypatch.setattr(bench, "fetch", offline)
    with pytest.raises(SystemExit, match=r"event_times.py fetch --without door-2.avi"):
        monkeypatch.setattr(bench, "videos", lambda without=(): {"perception-test-actions/video_3.mp4": VIDEO})
        bench.main(["run", str(guess), "--without", "door-2.avi"])


def test_the_help_has_the_three_steps(capsys: pytest.CaptureFixture[str]) -> None:
    """With the function to write and what it may return."""
    with pytest.raises(SystemExit):
        bench.main(["--help"])
    said = capsys.readouterr().out
    for part in ("event_times.py fetch", "def find(video, label):", "event_times.py run my_tool.py", "Events(time_ns="):
        assert part in said
    example = said[said.index("Events(time_ns=") : said.index("3. Compare them")]
    found = eval(example, {"numpy": numpy, "Events": Events})  # noqa: S307 - the script's own example
    assert found.time_ns.tolist() == [3_200_000_000]


def test_one_member_of_an_archive_is_read_by_ranges(monkeypatch: pytest.MonkeyPatch) -> None:
    """The member's bytes come back, without a request for the whole archive."""
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as archive:
        archive.writestr("videos/other.mp4", b"o" * 9000)
        archive.writestr("videos/one.mp4", b"one" * 1000)
    data, asked = held.getvalue(), []

    class Response(io.BytesIO):
        headers, status = Message(), 206

    class Opener:
        def open(self, request: urllib.request.Request, timeout: float) -> Response:
            assert timeout == bench.TIMEOUT_S
            if request.get_method() == "HEAD":
                found = Response()
                found.headers["Content-Length"] = str(len(data))
                return found
            first, last = map(int, str(request.get_header("Range")).removeprefix("bytes=").split("-"))
            asked.append(last - first + 1)
            return Response(data[first : last + 1])

    monkeypatch.setattr(bench, "_https_opener", Opener)
    monkeypatch.setattr(bench, "READ_AHEAD", 512)
    bench._archive.cache_clear()
    with bench.open_url("https://example.org/a.zip#videos/one.mp4") as member:
        assert member.read() == b"one" * 1000
    assert sum(asked) < len(data)
    bench._archive.cache_clear()
