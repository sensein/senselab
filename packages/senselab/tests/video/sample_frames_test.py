"""`video.sample_frames` and its backend `pyav`: which frames are kept, against 1.x, and the stub worker."""

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy
import pytest
from scene_fixture import images, recording
from senselab.multimodal import frames
from senselab.signal.tasks import windowing
from senselab.video.tasks.sample_frames import pyav as worker
from senselab.video.tasks.sample_frames.api import SampleFramesParams
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video

LOCK_RECORDS = packaged_lock_records("senselab")
GOLDEN = json.loads((Path(__file__).parent / "data" / "scene_1x.json").read_text())
NS = 1_000_000_000
STEP = NS // AVI_FPS
CASES: dict[str, dict[str, Any]] = {
    "cuts": {"interval_s": 10.0},
    "first_three": {"interval_s": 10.0, "max_frames": 3},
}
"""The params of each sampling in the reference values."""


class _Frame:
    """A decoded frame whose reduction takes the nearest pixels."""

    def __init__(self, pixels: numpy.ndarray) -> None:
        self.pixels = pixels

    def to_ndarray(self, format: str, width: int, height: int) -> numpy.ndarray:  # noqa: A002 - PyAV's keyword
        assert (format, self.pixels.shape[:2]) == ("rgb24", (height, width))
        return self.pixels


def _params(**given: Any) -> dict[str, Any]:  # noqa: ANN401
    return SampleFramesParams.model_validate(given).model_dump(mode="json")


def _kept(
    decoded: list[tuple[int, numpy.ndarray]],
    early_ns: Fraction = Fraction(frames.EARLY_NS),
    **given: Any,  # noqa: ANN401
) -> list[tuple[int, str, float]]:
    sampler = worker.Sampler.of(_params(**given))
    for index, (t, pixels) in enumerate(decoded):
        if not sampler.see(index, t, _Frame(pixels), early_ns):
            break
    return [(decoded[i][0], label, found) for i, label, found in sampler.kept]


@pytest.mark.usecase
@pytest.mark.parametrize("name", sorted(CASES))
def test_the_frames_kept_and_their_reasons_are_those_of_1x(name: str) -> None:
    """Interval and scene-cut frames are 1.x's; its distance of 0 for a frame it did not compare is missing here."""
    kept = _kept(recording(), **CASES[name])
    old = GOLDEN["samples"][name]
    assert [[t, label] for t, label, _ in kept] == [row[:2] for row in old]
    for (t, _, found), (_, _, was) in zip(kept, old, strict=True):
        if t == 0:
            assert math.isnan(found) and was == 0.0
        else:
            assert found == pytest.approx(was, abs=1e-12)


def _window_frames(times: list[int], end_ns: int, length_ns: int) -> list[int]:
    """The first frame's time of each window of `signal.windows` that holds one, tiling, its edges on frames."""
    line = numpy.array(times, dtype=numpy.int64)
    edges = [windowing.snap_to_frames(e, line, end_ns) for e in windowing.plan(end_ns, length_ns, None, "drop", 0)]
    return [start for start, end in zip(*edges, strict=True) if end > start]


@pytest.mark.usecase
def test_regular_frames_alone_are_those_of_windows() -> None:
    """1.x's sampling without scene cuts is the first frame of each window of the interval's length."""
    old = [t for t, _, _ in GOLDEN["samples"]["interval_only"]]
    times = [t for t, _ in recording()]
    assert _window_frames(times, times[-1] + times[1], 8 * NS) == old


UNEVEN = {
    "uneven": [0, 20, 120, 153, 353, 990, 1003, 1036, 1236, 2129, 2162, 3061, 3500],
    "gap": [0, 500, 1000, 1500, 4400, 4900, 5400],
    "slow": list(range(0, 7600, 400)),
}
"""Frame times in ms."""


@pytest.mark.logic
@pytest.mark.parametrize("name", sorted(UNEVEN))
def test_the_regular_frames_of_an_uneven_video_are_those_of_windows(name: str) -> None:
    """With uneven times, a gap over whole windows or a short tail, each window that holds a frame gives its first."""
    still, times = numpy.zeros((36, 64, 3), dtype=numpy.uint8), [t * 1_000_000 for t in UNEVEN[name]]
    kept = [t for t, _, _ in _kept([(t, still) for t in times], interval_s=1.0)]
    assert kept == _window_frames(times, times[-1] + 1_000_000, NS)


@pytest.mark.usecase
def test_the_histogram_distance_is_that_of_1x() -> None:
    """Two images of different sizes are as far apart as 1.x finds them."""
    a, b = (worker.histograms(images()[name], 16) for name in ("noise", "small"))
    assert worker.distance(a, b) == pytest.approx(GOLDEN["histogram_distance_noise_small"], abs=1e-12)


@pytest.mark.logic
def test_distance_is_zero_for_one_distribution_and_one_for_disjoint_ones() -> None:
    """The distance runs from 0 to 1."""
    dark, light = (worker.histograms(numpy.full((4, 4, 3), v, dtype=numpy.uint8), 16) for v in (0, 255))
    assert worker.distance(dark, dark) == 0.0 and worker.distance(dark, light) == 1.0


@pytest.mark.logic
def test_an_instant_missed_by_a_gap_keeps_one_frame() -> None:
    """After a gap that passes several instants, one frame is kept, and the next instant is after it."""
    still = numpy.zeros((36, 64, 3), dtype=numpy.uint8)
    times = [0.0, 0.5, 3.4, 3.6, 4.0]
    kept = _kept([(round(t * NS), still) for t in times], interval_s=1.0)
    assert [t / NS for t, _, _ in kept] == [0.0, 3.4, 4.0]


@pytest.mark.logic
@pytest.mark.parametrize("early_ns", [333, 90_000])
def test_a_frame_rounded_down_to_just_before_an_instant_is_at_it(early_ns: int) -> None:
    """A frame up to 0.1 ms before 1 s, as container ticks round, is the frame of 1 s."""
    still = numpy.zeros((36, 64, 3), dtype=numpy.uint8)
    kept = _kept([(0, still), (NS - early_ns, still), (NS + STEP, still)], interval_s=1.0)
    assert [t for t, _, _ in kept] == [0, NS - early_ns]


@pytest.mark.logic
def test_a_frame_read_on_a_coarse_tick_is_taken_up_to_half_a_tick_early() -> None:
    """A frame that reads 33 ms on 1 ms ticks is that of 33.333 ms, and with exact times is not."""
    still = numpy.zeros((36, 64, 3), dtype=numpy.uint8)
    line = [(t * 1_000_000, still) for t in (0, 33, 67)]
    third = 0.0333333333
    assert [i for i, _, _ in _kept(line, frames.early_of(1_000_000, False), interval_s=third)] == [
        0,
        33_000_000,
        67_000_000,
    ]
    assert [i for i, _, _ in _kept(line, frames.early_of(1_000_000, True), interval_s=third)] == [0, 67_000_000]


@pytest.mark.logic
def test_regular_instants_count_from_the_videos_zero() -> None:
    """A video whose first frame is late keeps that frame, then the first at or after each whole second."""
    still = numpy.zeros((36, 64, 3), dtype=numpy.uint8)
    kept = _kept([(round(t * NS), still) for t in (0.7, 0.9, 1.1, 1.8, 2.1)], interval_s=1.0)
    assert [t / NS for t, _, _ in kept] == [0.7, 1.1, 2.1]


@pytest.mark.logic
@pytest.mark.parametrize(("most", "covered"), [(None, 4450), (2, 3600)])
def test_the_instants_of_a_gap_and_the_time_looked_at_are_recorded(most: int | None, covered: int) -> None:
    """No frame is there for 1 s and 2 s; with `max_frames` the time ends with the last frame looked at."""
    times = [t * 1_000_000 for t in (0, 500, 3400, 3600, 4000)]
    still = numpy.zeros((36, 64, 3), dtype=numpy.uint8)

    class Uneven(frames.StubFrames):
        def visit(self, video: Any, see: frames.See, line: Any = None) -> frames.Timeline:  # noqa: ANN401, ARG002
            read = frames.timeline_of(times, None)
            all(see(index, t, _Frame(still), read.early_ns) for index, t in enumerate(times))
            return read

    item = {"id": "a", "inputs": {"video": {"anchor": {"clock_id": "v"}}}}
    [result] = worker.handle(Uneven(), [item], _params(interval_s=1.0, max_frames=most))
    [note] = result["notes"]
    assert note["counts"] == {
        "held_frames": 2,
        "late_frames": 0,
        "passed_over": 0,
        "covered_ns": covered * 1_000_000,
    }
    assert note["spans_ns"] == {"held_frames": [[NS, 3 * NS]], "covered_ns": [[0, covered * 1_000_000]]}


@pytest.mark.logic
def test_a_regular_frame_that_may_be_one_too_late_is_recorded() -> None:
    """On 1 ms ticks a frame that reads 999 ms may be that of 1 s: the next one is taken, and the note says where."""
    still = numpy.zeros((36, 64, 3), dtype=numpy.uint8)
    line = frames.timeline_of([t * 1_000_000 for t in (0, 300, 999, 1100)], None, tick_ns=1_000_000)
    sampler = worker.Sampler.of(_params(interval_s=1.0))
    for index, t in enumerate(line.times_ns.tolist()):
        sampler.see(index, t, _Frame(still), line.early_ns)
    note = sampler.note(line)
    assert note["counts"]["late_frames"] == 1 and note["spans_ns"]["late_frames"] == [[NS, 1_100_000_000]]


def _sampled(count: int, **given: Any) -> Intervals:  # noqa: ANN401
    video = synth_video(scratch_directory() / f"sample-{count}.avi", frames=count)
    [result] = worker.handle(
        worker.load({"stub": True, "device": "cpu"}),
        [{"id": "a", "inputs": {"video": wire_form(video)}}],
        _params(**given),
    )
    assert "outputs" in result, result.get("error")
    found = from_wire_form(result["outputs"]["frames"])
    assert isinstance(found, Intervals) and found.clock_id == video.anchor.clock_id
    return found


@pytest.mark.logic
def test_each_row_spans_its_frame_alone() -> None:
    """A row runs from the frame's time to the next frame's, the last frame's to the video's end."""
    found = _sampled(26, interval_s=0.5, scene_threshold=1.0)
    assert found.start_ns.tolist() == [0, 13 * STEP, 25 * STEP]
    assert found.end_ns.tolist() == [STEP, 14 * STEP, 26 * STEP]
    assert found.label.tolist() == ["interval"] * 3 and found.value_names == ("histogram_distance",)
    assert found.values is not None and numpy.isnan(found.values[0]).all()


@pytest.mark.logic
def test_decoding_stops_after_the_last_frame_wanted() -> None:
    """With `max_frames` reached, the frame after it ends the pass, so the last row still ends at a frame."""
    seen: list[int] = []

    class Counting(frames.StubFrames):
        def visit(self, video: Any, see: frames.See, line: Any = None) -> frames.Timeline:  # noqa: ANN401, ARG002
            def counted(index: int, t: int, frame: Any, early_ns: Fraction) -> bool:  # noqa: ANN401
                seen.append(index)
                return see(index, t, frame, early_ns)

            return super().visit(video, counted)

    video = synth_video(scratch_directory() / "sample-stop.avi", frames=30)
    [result] = worker.handle(
        Counting(), [{"id": "a", "inputs": {"video": wire_form(video)}}], _params(interval_s=0.2, max_frames=2)
    )
    assert result["outputs"]["frames"]["start_ns"].tolist() == [0, 5 * STEP] and seen == list(range(7))
    assert result["outputs"]["frames"]["end_ns"].tolist() == [STEP, 6 * STEP]


@pytest.mark.logic
@pytest.mark.parametrize(
    "given",
    [
        {"interval_s": 0},
        {"analysis_fps": 0},
        {"scene_threshold": 1.5},
        {"scene_threshold": None},
        {"comparison": {"size": [0, 1], "bins": 16}},
        {"comparison": {"size": [4, 4], "bins": 10}},
    ],
)
def test_params_that_name_no_sampling_are_refused(given: dict[str, Any]) -> None:
    """A rate or interval of 0, a distance past 1 or none, an empty size and uneven bins are refused."""
    with pytest.raises(ValueError, match=next(iter(given))):
        SampleFramesParams.model_validate(given)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("video.sample_frames::", "video.sample_frames/pyav::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
