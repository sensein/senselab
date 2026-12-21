"""`signal.windows` over a `Video`: intervals on the video's clock, at its frame step, with edges on frame times."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.multimodal.frames import Timeline, timeline_of
from senselab.signal.tasks import windows as win
from senselab.signal.tasks import windows_pyav_backend  # noqa: F401 - declares the backend
from senselab.signal.tasks import windows_video as worker
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video, write_avi
from senselab_worker.faults import ContentFault, UnsupportedInput

NS = 1_000_000_000
STEP = NS // AVI_FPS
LOCK_RECORDS = packaged_lock_records("senselab")
BASE: dict[str, Any] = {"length_s": 0.1, "hop_s": None, "tail": "pin", "min_tail_s": 0.0, "align": "time"}


def _video(frames: int = 10, seed: int = 0) -> Video:
    return synth_video(scratch_directory() / f"w-{frames}-{seed}.avi", frames=frames, seed=seed)


def _run(video: Video, engine: Any = None, **params: Any) -> Intervals:  # noqa: ANN401 - an injected engine
    state = worker.load({"stub": True}) if engine is None else engine
    [result] = worker.handle(state, [{"id": "a", "inputs": {"series": wire_form(video)}}], {**BASE, **params})
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["windows"])
    assert isinstance(out, Intervals)
    return out


class _Engine:
    """An injected engine whose frames are the given times."""

    def __init__(self, times_ns: list[int]) -> None:
        self.line: Timeline = timeline_of(times_ns, None)

    def timeline(self, video: Any) -> Timeline:  # noqa: ANN401, ARG002 - the engine's interface
        return self.line


@pytest.mark.logic
def test_video_windows_on_frame_times() -> None:
    """With `align="frames"` every edge is a frame time or the video's end: the first frame at or after the edge."""
    video = _video(frames=10)
    nominal = _run(video, length_s=0.1)
    snapped = _run(video, length_s=0.1, align="frames")
    times = numpy.arange(10) * STEP

    def ceil(edges: list[int]) -> list[int]:
        return [int(times[times >= e][0]) if (times >= e).any() else 10 * STEP for e in edges]

    assert snapped.start_ns.tolist() == ceil(nominal.start_ns.tolist())
    assert snapped.end_ns.tolist() == ceil(nominal.end_ns.tolist())
    assert snapped.end_ns[-1] == 10 * STEP and numpy.all(snapped.end_ns[:-1] <= snapped.start_ns[1:] + STEP)


@pytest.mark.logic
def test_video_time_windows_are_the_plan_of_a_series_of_the_same_length() -> None:
    """Windows of a video, edges not on frames, are the windows of a series as long as the video."""
    video = _video(frames=10)
    series = Audio.from_array(numpy.zeros((1, 3200), dtype=numpy.float32), 8000.0)
    plan = win.windows_of(series.frames, series.sampling_rate, win.WindowsParams(length_s=0.1))
    out = _run(video, length_s=0.1)
    assert (out.start_ns.tolist(), out.end_ns.tolist()) == (plan[0], plan[1])


@pytest.mark.logic
def test_video_windows_state_frame_step() -> None:
    """The intervals' time step is the frame duration; of a variable frame rate it is the median step."""
    assert _run(_video()).time_step_ns == STEP
    vfr = _Engine([0, 40_000_000, 80_000_000, 120_000_000, 330_000_000])
    assert _run(_video(), vfr, length_s=0.2).time_step_ns == 40_000_000
    assert _run(_video(), vfr, length_s=0.2).end_ns[-1] == vfr.line.end_ns == 370_000_000


@pytest.mark.logic
def test_video_windows_are_on_the_videos_clock() -> None:
    """The intervals name the clock of the video's anchor, whatever clock that is."""
    video = _video()
    elsewhere = Video.model_validate(video.model_dump() | {"anchor": {"clock_id": "mine", "absolute_start_ns": None}})
    assert _run(video).clock_id == video.anchor.clock_id and _run(elsewhere).clock_id == "mine"


@pytest.mark.logic
def test_the_labels_count_the_windows() -> None:
    """Window `i` is labelled `i`, as the windows of a series are."""
    out = _run(_video(frames=10), length_s=0.1)
    assert out.label.tolist() == list(range(len(out.start_ns)))


@pytest.mark.logic
def test_a_window_shorter_than_a_frame_is_empty_and_keeps_its_label() -> None:
    """Edges on frame times leave a window shorter than the step with no frame: zero length, the label unchanged."""
    out = _run(_video(), length_s=0.01, align="frames")
    assert numpy.all(out.end_ns >= out.start_ns) and (out.end_ns == out.start_ns).any()
    assert out.label.tolist() == list(range(len(out.label)))


@pytest.mark.logic
def test_windows_over_a_gap_in_the_frames_do_not_fail_the_item() -> None:
    """A variable-rate video with a two-second gap: edges on frames give empty windows in the gap, not a fault."""
    times = [i * 40_000_000 for i in range(10)] + [2_400_000_000 + i * 40_000_000 for i in range(10)]
    out = _run(_video(), _Engine(times), length_s=0.5, tail="drop", align="frames")
    empty = out.end_ns == out.start_ns
    assert empty.any() and not empty.all() and out.label.tolist() == list(range(len(out.label)))


@pytest.mark.logic
def test_a_rewritten_video_is_refused_before_it_is_read(tmp_path: Path) -> None:
    """A file that differs from its stamp is a content fault, never read as frames."""
    video = synth_video(tmp_path / "a.avi", frames=6)
    write_avi(Path(video.source), frames=7)
    state = worker.load({"stub": True})
    [result] = worker.handle(state, [{"id": "a", "inputs": {"series": wire_form(video)}}], BASE)
    assert isinstance(result["error"], ContentFault) and "changed" in str(result["error"])


@pytest.mark.logic
def test_the_numpy_backend_refuses_a_video_and_names_the_backend_that_takes_it() -> None:
    """A video reaching the host backend is an unsupported input whose message names `pyav`."""
    [result] = win.handle(
        None, [{"id": "a", "inputs": {"series": wire_form(_video())}}], {**BASE, "backend_params": {}}
    )
    assert isinstance(result["error"], UnsupportedInput) and "pyav" in str(result["error"])


@pytest.mark.logic
def test_the_host_backend_takes_time_alignment_only() -> None:
    """Edges on frames are a video's: a plan that asks them of the series backend is refused at plan time."""
    [numpy_backend] = [b for b in REGISTRY.backends("signal.windows") if b.name == "numpy"]
    [pyav] = [b for b in REGISTRY.backends("signal.windows") if b.name == "pyav"]
    asked = win.WindowsParams(length_s=1.0, align="frames")
    assert numpy_backend.unsupported(asked) and not pyav.unsupported(asked)
    assert pyav.input_types == {"series": "Video"} and not numpy_backend.input_types


@pytest.mark.logic
def test_batch_invariant_pyav_windows() -> None:
    """Each item's windows are the same alone as in a batch of videos of other lengths."""
    items = [{"id": str(n), "inputs": {"series": wire_form(_video(frames=n))}} for n in (6, 9, 12, 25)]
    state = worker.load({"stub": True})
    params = {**BASE, "align": "frames"}
    alone = [worker.handle(state, [item], params)[0] for item in items]
    batched = worker.handle(state, items, params)
    for one, many in zip(alone, batched, strict=True):
        a, b = from_wire_form(one["outputs"]["windows"]), from_wire_form(many["outputs"]["windows"])
        assert isinstance(a, Intervals) and isinstance(b, Intervals) and a == b


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith("signal.windows/pyav::")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The backend satisfies the generated contract."""
    case()
