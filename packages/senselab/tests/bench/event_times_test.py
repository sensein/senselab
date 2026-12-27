"""`benchmarks/event_times.py`: the table of events, what a tool is scored by, and which tools are refused."""

import importlib.util
import io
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


def test_many_answers_without_looking_get_nothing() -> None:
    """An answer each second finds every start, as evenly spaced ones do; two right ones score far more."""
    many = _instants(*range(30))
    assert bench.starts_found(VIDEO, many).value == 1.0
    assert bench.starts_less_chance(VIDEO, many).value == pytest.approx(0.0)
    assert bench.precision(VIDEO, many).value == pytest.approx(2 / 30)
    # Two answers 15 s apart, placed every 0.25 s: 9 of the 60 placings are within a second of each start.
    assert bench.starts_less_chance(VIDEO, _instants(5, 20)).value == pytest.approx(1 - 9 / 60)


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
    assert "| right | all, 60 | 120 | 100 % | 85 % | 100 % |" in report
    assert "| blind | upright, 30 | 60 | 100 % | 0 % | 7 % |" in report
    assert "below the minimum of 60" not in report
    held, files = _held(tmp_path, 59)
    assert "below the minimum of 60" in bench.compare({"right": right}, held, files)


def _raises(video: Path, label: str) -> Events:
    raise RuntimeError("too hard")


@pytest.mark.parametrize(
    ("hard", "said"),
    [
        (_raises, "failed too hard"),
        (lambda video, label: None, "missing"),
        (lambda video, label: [5.0], "not_scorable"),
    ],
    ids=["error", "nothing returned", "no events"],
)
def test_a_tool_that_skips_a_video_is_refused(tmp_path: Path, hard: Callable[..., Any], said: str) -> None:
    """Its other answers are right, but it is not scored on them alone; the video is named."""
    held, files = _held(tmp_path, 4)

    def skips(video: Path, label: str) -> Any:  # noqa: ANN401 - what a wrong tool returns
        return hard(video, label) if Path(video).name == "2.mp4" else _instants(5, 20)

    with pytest.raises(SystemExit, match=f"skips on m/2.mp4: {said}"):
        bench.compare({"skips": skips, "right": lambda video, label: _instants(5, 20)}, held, files)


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


def _run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *given: str) -> dict[str, Any]:
    asked: dict[str, Any] = {}

    def fetch(manifest: DataManifest, network: str, **_: object) -> Mapping[str, Path]:
        asked[manifest.name] = (network, manifest.version, [f.path for f in manifest.files])
        return {f.path: tmp_path / f"{manifest.name}-{f.path}" for f in manifest.files}

    monkeypatch.setattr(bench, "fetch", fetch)
    tool = tmp_path / "even.py"
    tool.write_text(
        "import numpy\nfrom senselab_core.kernel.results import Events\n"
        "def find(video, label):\n"
        "    time, label = numpy.array([0]), numpy.array(['x'])\n"
        "    return Events(time_ns=time, label=label, value=None, clock_id='v', time_step_ns=1)\n"
    )
    bench.main([*given, *([str(tool)] if given[0] == "run" else [])])
    return asked


def test_a_video_left_out_is_said_and_not_fetched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run goes on without it, under a version of its own in the cache; an unknown name is refused."""
    whole = _run(monkeypatch, tmp_path, "run")
    assert "70 of 70 videos.\n" in capsys.readouterr().out
    gone = "perception-test-actions/video_3.mp4"
    some = _run(monkeypatch, tmp_path, "run", "--without", gone)
    out = capsys.readouterr().out
    assert f"69 of 70 videos. Left out: {gone}." in out and "| even | all, 69 |" in out
    network, version, files = some["perception-test-actions"]
    assert network == "offline" and "video_3.mp4" not in files and len(files) == 67
    assert version != whole["perception-test-actions"][1]
    with pytest.raises(SystemExit, match="not in the table: video_3"):
        _run(monkeypatch, tmp_path, "fetch", "--without", "video_3")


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
