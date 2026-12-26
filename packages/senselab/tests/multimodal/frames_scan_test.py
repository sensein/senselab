"""`multimodal.frames` scans: the frames at given positions, one at a time, scaled and in the asked pixel layout."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.multimodal import frames
from senselab_core.kernel.media import Video
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_worker.faults import ContentFault
from senselab_worker.files import clip_wire

pytestmark = pytest.mark.logic

STEP = 1_000_000_000 // AVI_FPS
FRAMES = 12
Engine = frames.StubFrames | frames.PyAvFrames


@pytest.fixture(params=["stub", "pyav"])
def engine(request: pytest.FixtureRequest) -> Engine:
    """Each frame reader; PyAV's where the interpreter has it."""
    if request.param == "stub":
        return frames.StubFrames()
    pytest.importorskip("av")
    return frames.PyAvFrames()


def _video() -> dict[str, Any]:
    return wire_form(synth_video(scratch_directory() / f"scan-{FRAMES}.avi", frames=FRAMES, seed=5))


def _clip(engine: Engine, video: dict[str, Any], span: tuple[int, int]) -> dict[str, Any]:
    [(_, root)] = engine.roots(video, [span])
    bound = from_wire_form(clip_wire(video, span, str(root), None))
    assert isinstance(bound, Video)
    return wire_form(bound.model_copy(update={"stamp": video_io.stamp(bound.source)}))


def _scanned(engine: Engine, video: dict[str, Any], indices: list[int], **more: Any) -> dict[int, numpy.ndarray]:  # noqa: ANN401
    found: dict[int, numpy.ndarray] = {}
    engine.scan(video, engine.timeline(video), numpy.array(indices, dtype=numpy.int64), found.__setitem__, **more)
    return found


@pytest.mark.parametrize("sparse", [False, True])
def test_a_scan_gives_each_position_once_in_time_order_with_the_pixels_of_the_frame(
    engine: Engine, sparse: bool
) -> None:
    """The visits are the distinct positions ascending, each with the frame `pixels` reads there."""
    video = _video()
    found = _scanned(engine, video, [9, 2, 2, 5], sparse=sparse)
    assert list(found) == [2, 5, 9]
    assert numpy.array_equal(numpy.stack(list(found.values())), engine.pixels(video, numpy.array([2, 5, 9])))


@pytest.mark.parametrize("sparse", [False, True])
def test_a_scan_of_a_clip_counts_from_its_first_frame(engine: Engine, sparse: bool) -> None:
    """Position 0 of a clip is its span's first frame, read by seeking or in order."""
    video = _video()
    clip = _clip(engine, video, (3 * STEP, 9 * STEP))
    found = _scanned(engine, clip, [0, 5], sparse=sparse)
    assert numpy.array_equal(numpy.stack(list(found.values())), engine.pixels(video, numpy.array([3, 8])))


@pytest.mark.parametrize("sparse", [False, True])
def test_a_position_past_the_last_frame_is_a_content_fault(engine: Engine, sparse: bool) -> None:
    """A position the item has no frame for is refused, not skipped."""
    with pytest.raises(ContentFault, match=f"holds {FRAMES} frames"):
        _scanned(engine, _video(), [FRAMES], sparse=sparse)


def test_a_scan_of_no_position_visits_nothing(engine: Engine) -> None:
    """No position asked, no frame read."""
    assert _scanned(engine, _video(), []) == {}


def test_a_scan_scales_a_frame_to_even_sides_and_reads_gray(engine: Engine) -> None:
    """A scale halves the 16-pixel sides; gray frames have no channel axis; the native scale resizes nothing."""
    video = _video()
    assert _scanned(engine, video, [0], scale=0.5)[0].shape == (8, 8, 3)
    assert _scanned(engine, video, [0], scale=0.5, layout="gray")[0].shape == (8, 8)
    assert _scanned(engine, video, [0], layout="gray")[0].dtype == numpy.uint8
    assert engine.size(video) == (16, 16)


@pytest.mark.parametrize(
    ("size", "scale", "expected"),
    [
        ((1920, 1080), 0.5, (960, 540)),
        ((321, 241), 1.0, (321, 241)),
        ((321, 241), 0.5, (160, 120)),
        ((3, 3), 0.1, (2, 2)),
    ],
)
def test_a_scaled_size_is_even_and_at_least_two(size: tuple[int, int], scale: float, expected: tuple[int, int]) -> None:
    """A scaled side is the nearest even number, at least 2; the native size is kept as it is."""
    assert frames.scaled_size(*size, scale) == expected


@pytest.mark.parametrize("scale", [0.0, -1.0, 1.5])
def test_a_scale_outside_zero_to_one_is_refused(scale: float) -> None:
    """A scan never enlarges a frame."""
    with pytest.raises(ValueError, match="scale"):
        frames.scaled_size(16, 16, scale)


def test_a_file_that_changed_after_its_stamp_is_a_content_fault(engine: Engine, tmp_path: Path) -> None:
    """The scan reads the checked file: other bytes at the path are its fault."""
    video = wire_form(synth_video(tmp_path / "v.avi", frames=FRAMES, seed=1))
    line = engine.timeline(video)
    synth_video(tmp_path / "v.avi", frames=FRAMES, seed=2)
    with pytest.raises(ContentFault):
        engine.scan(video, line, numpy.array([0]), lambda *_: None)
