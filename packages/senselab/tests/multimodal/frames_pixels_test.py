"""`multimodal.frames` pixels: the RGB frames of a video or a clip at given positions, decoded from the span alone."""

from collections.abc import Iterator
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

NS = 1_000_000_000
STEP = NS // AVI_FPS
FRAMES = 12


class _Frame:
    """A decoded frame at `position` that records its conversions."""

    def __init__(self, position: int, log: list[int]) -> None:
        self.position, self.log = position, log

    def to_ndarray(self, format: str) -> numpy.ndarray:  # noqa: A002 - PyAV's keyword
        assert format == "rgb24"
        self.log.append(self.position)
        return numpy.full((2, 2, 3), self.position, dtype=numpy.uint8)


def _decoded(times: list[int], consumed: list[int], converted: list[int]) -> Iterator[tuple[int, Any]]:
    for position, t in enumerate(times):
        consumed.append(position)
        yield t, _Frame(position, converted)


def test_rgb_of_converts_only_the_frames_taken_and_stops_after_the_last() -> None:
    """Frames past the last index are never decoded, and a frame taken twice is converted once."""
    consumed: list[int] = []
    converted: list[int] = []
    out = frames.rgb_of(_decoded([i * 10 for i in range(10)], consumed, converted), None, numpy.array([1, 3, 3]))
    assert out[:, 0, 0, 0].tolist() == [1, 3, 3] and out.shape == (3, 2, 2, 3) and out.dtype == numpy.uint8
    assert consumed == [0, 1, 2, 3] and converted == [1, 3]


def test_rgb_of_a_span_counts_from_its_start_and_stops_at_its_end() -> None:
    """Position 0 of a clip is its first frame at or after the span's start; a frame at its end is not read."""
    consumed: list[int] = []
    converted: list[int] = []
    out = frames.rgb_of(_decoded([i * 10 for i in range(10)], consumed, converted), (30, 70), numpy.array([0, 3]))
    assert out[:, 0, 0, 0].tolist() == [3, 6] and converted == [3, 6] and consumed == [0, 1, 2, 3, 4, 5, 6]
    with pytest.raises(ContentFault, match="holds 4 frames"):
        frames.rgb_of(_decoded([i * 10 for i in range(10)], [], []), (30, 70), numpy.array([0, 4]))


def test_rgb_of_a_span_before_the_first_frame_in_the_span_skips_the_frames_a_seek_lands_before_it() -> None:
    """A seek lands on a keyframe before the span: those frames are decoded and dropped, not counted."""
    converted: list[int] = []
    out = frames.rgb_of(_decoded([0, 10, 20, 30, 40], [], converted), (25, 100), numpy.array([0]))
    assert out[0, 0, 0, 0] == 3 and converted == [3]


def test_rgb_of_frames_out_of_time_order_are_a_content_fault() -> None:
    """Frames are indexed by decode order, so a stream whose times do not ascend is refused, not guessed."""
    with pytest.raises(ContentFault, match="not in time order"):
        frames.rgb_of(_decoded([0, 20, 10], [], []), None, numpy.array([2]))


def test_rgb_of_positions_past_the_video_are_a_content_fault() -> None:
    """An index the video has no frame for is refused."""
    with pytest.raises(ContentFault, match="holds 3 frames"):
        frames.rgb_of(_decoded([0, 10, 20], [], []), None, numpy.array([3]))


def _video() -> dict[str, Any]:
    return wire_form(synth_video(scratch_directory() / f"px-{FRAMES}.avi", frames=FRAMES, seed=5))


def _rgb(video: dict[str, Any]) -> numpy.ndarray:
    """The AVI's frames in RGB, read independently of `pixels`: the stub's reader, channels reversed."""
    _, found = frames.StubFrames.read(Path(video["source"]).read_bytes())
    return numpy.stack(found)[..., ::-1]


def test_the_stub_pixels_of_a_video_are_its_frames_in_rgb_at_the_indices() -> None:
    """Frames come back in RGB, in the order asked, a repeated index a repeated frame."""
    video = _video()
    out = frames.StubFrames().pixels(video, numpy.array([4, 0, 0, 11]))
    assert out.shape == (4, 16, 16, 3) and out.dtype == numpy.uint8
    assert numpy.array_equal(out, _rgb(video)[[4, 0, 0, 11]])


def test_the_stub_pixels_of_a_clip_are_the_frames_of_its_span_counted_from_its_start() -> None:
    """Index 0 of a clip is its span's first frame of its source, not the source's first."""
    video = _video()
    span = (3 * STEP, 9 * STEP)
    [(_, root)] = frames.StubFrames().roots(video, [span])
    bound = from_wire_form(clip_wire(video, span, str(root), None))
    assert isinstance(bound, Video)
    clip = wire_form(bound.model_copy(update={"stamp": video_io.stamp(bound.source)}))
    out = frames.StubFrames().pixels(clip, numpy.array([0, 5]))
    assert numpy.array_equal(out, _rgb(video)[[3, 8]])
    with pytest.raises(ContentFault, match="holds 6 frames"):
        frames.StubFrames().pixels(clip, numpy.array([6]))
