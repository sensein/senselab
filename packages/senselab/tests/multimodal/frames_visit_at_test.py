"""`multimodal.frames` `visit_at`: the frames at given positions, one at a time, and their size and brightness.

The PyAV reader is held to the same in `frames_visit_at_env_test.py`, where `av` is.
"""

from fractions import Fraction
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


@pytest.fixture
def engine() -> frames.StubFrames:
    """The stub frame reader."""
    return frames.StubFrames()


def _video() -> dict[str, Any]:
    return wire_form(synth_video(scratch_directory() / f"visit-at-{FRAMES}.avi", frames=FRAMES, seed=5))


def _clip(engine: frames.StubFrames, video: dict[str, Any], span: tuple[int, int]) -> dict[str, Any]:
    [(_, root)] = engine.roots(video, [span])
    bound = from_wire_form(clip_wire(video, span, str(root), None))
    assert isinstance(bound, Video)
    return wire_form(bound.model_copy(update={"stamp": video_io.stamp(bound.source)}))


def _shown(
    engine: frames.StubFrames, video: dict[str, Any], indices: list[int], stop: int | None = None
) -> dict[tuple[int, int], numpy.ndarray]:
    """Return the RGB of the frames shown by `(index, time)`; index `stop` ends the visit."""
    found: dict[tuple[int, int], numpy.ndarray] = {}

    def see(index: int, t: int, frame: Any, _: Fraction) -> bool:  # noqa: ANN401
        found[index, t] = frames.rgb(frame)
        return index != stop

    engine.visit_at(video, see, engine.timeline(video), numpy.array(indices, dtype=numpy.int64))
    return found


def test_each_position_is_shown_once_in_time_order_with_its_time(engine: frames.StubFrames) -> None:
    """The frames shown are those at the distinct positions, as `pixels` reads them."""
    video = _video()
    found = _shown(engine, video, [9, 2, 2, 5])
    assert list(found) == [(i, i * STEP) for i in (2, 5, 9)]
    assert numpy.array_equal(numpy.stack(list(found.values())), engine.pixels(video, numpy.array([2, 5, 9])))


def test_a_clip_counts_from_its_first_frame(engine: frames.StubFrames) -> None:
    """Position 0 of a clip is its span's first frame, at the clip's zero."""
    video = _video()
    found = _shown(engine, _clip(engine, video, (3 * STEP, 9 * STEP)), [0, 5])
    assert list(found) == [(0, 0), (5, 5 * STEP)]
    assert numpy.array_equal(numpy.stack(list(found.values())), engine.pixels(video, numpy.array([3, 8])))


def test_it_ends_when_told_and_shows_nothing_when_asked_nothing(engine: frames.StubFrames) -> None:
    """The frame that ends it is the last one shown."""
    assert [i for i, _ in _shown(engine, _video(), [1, 4, 6], stop=4)] == [1, 4]
    assert _shown(engine, _video(), []) == {}


def test_a_position_past_the_last_frame_is_a_content_fault(engine: frames.StubFrames) -> None:
    """A position the item has no frame for is refused, not skipped."""
    with pytest.raises(ContentFault, match=f"holds {FRAMES} frames"):
        _shown(engine, _video(), [FRAMES])


def test_gray_is_reduced_as_rgb_and_has_no_channel_axis(engine: frames.StubFrames) -> None:
    """The long side may be a fraction of a pixel: a side is the nearest even number to its share of it."""
    video = _video()
    found: list[numpy.ndarray] = []

    def see(_: int, __: int, frame: Any, ___: Fraction) -> bool:  # noqa: ANN401
        found.extend([frames.gray(frame), frames.gray(frame, 8.9)])
        return False

    engine.visit(video, see)
    assert [f.shape for f in found] == [(16, 16), (8, 8)] and {f.dtype for f in found} == {numpy.dtype(numpy.uint8)}
    assert engine.size(video) == (16, 16)
    assert frames.reduced(1280, 720, 1280 * 640 / 653) == (1254, 706)


def test_a_file_that_changed_after_its_stamp_is_a_content_fault(engine: frames.StubFrames, tmp_path: Path) -> None:
    """The checked file is read: other bytes at the path are its fault."""
    video = wire_form(synth_video(tmp_path / "v.avi", frames=FRAMES, seed=1))
    line = engine.timeline(video)
    synth_video(tmp_path / "v.avi", frames=FRAMES, seed=2)
    with pytest.raises(ContentFault):
        engine.visit_at(video, lambda *_: True, line, numpy.array([0]))
