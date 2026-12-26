"""`multimodal.frames` pixels: the RGB frames of a video or a clip at given positions, decoded from the span alone."""

from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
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


def test_a_reduced_size_keeps_the_shape_in_even_sides_as_1x() -> None:
    """The longer side is the one asked, the other in proportion, both even and at least 2."""
    sizes = {(1920, 1080): (896, 504), (1080, 1920): (504, 896), (1000, 3): (896, 2)}
    assert {size: frames.reduced(*size, 896) for size in sizes} == sizes


def test_the_pixels_are_reduced_to_the_long_side_and_never_enlarged() -> None:
    """A frame over the long side is read reduced; one within it is read as it is."""
    video = _video()
    assert frames.StubFrames().pixels(video, numpy.array([4]), 8).shape == (1, 8, 8, 3)
    assert numpy.array_equal(frames.StubFrames().pixels(video, numpy.array([4]), 32), _rgb(video)[[4]])


def _visited(video: dict[str, Any], stop: int | None = None) -> tuple[list[tuple[int, int]], numpy.ndarray, Any]:
    """Return the `(index, time)` of the frames `visit` shows, their RGB, and its timeline; stop after index `stop`."""
    seen: list[tuple[int, int]] = []
    shown: list[numpy.ndarray] = []

    def see(index: int, t: int, frame: Any, early_ns: Fraction) -> bool:  # noqa: ANN401, ARG001
        seen.append((index, t))
        shown.append(frames.rgb(frame))
        return index != stop

    line = frames.StubFrames().visit(video, see)
    return seen, numpy.stack(shown), line


def test_a_visit_shows_every_frame_once_in_order_with_its_time() -> None:
    """The frames shown are the video's, and the timeline is the one `timeline` reads."""
    video = _video()
    seen, shown, line = _visited(video)
    assert seen == [(i, i * STEP) for i in range(FRAMES)] and numpy.array_equal(shown, _rgb(video))
    whole = frames.StubFrames().timeline(video)
    assert (line.times_ns.tolist(), line.end_ns, line.step_ns) == (whole.times_ns.tolist(), whole.end_ns, whole.step_ns)


def test_a_visit_ends_when_told_and_its_timeline_holds_the_frames_shown() -> None:
    """The frame that ends the pass is the last one shown and timed."""
    seen, _, line = _visited(_video(), stop=4)
    assert [i for i, _ in seen] == list(range(5)) and line.times_ns.size == 5


def test_a_visit_of_a_clip_shows_its_span_on_its_own_clock() -> None:
    """A clip's frames are those of its span, counted and timed from its start."""
    video = _video()
    span = (3 * STEP, 9 * STEP)
    [(_, root)] = frames.StubFrames().roots(video, [span])
    bound = from_wire_form(clip_wire(video, span, str(root), None))
    assert isinstance(bound, Video)
    seen, shown, line = _visited(wire_form(bound.model_copy(update={"stamp": video_io.stamp(bound.source)})))
    assert seen == [(i, i * STEP) for i in range(6)] and numpy.array_equal(shown, _rgb(video)[3:9])
    assert line.end_ns == 6 * STEP


class _Plane(bytearray):
    """A plane of `height` rows of `line_size` bytes, `width` pixels in each."""

    def __init__(self, data: bytes, width: int, height: int, line_size: int) -> None:
        super().__init__(data)
        self.width, self.height, self.line_size = width, height, line_size


def _stored(planes: list[_Plane], bits: int, components: list[tuple[int, int]], **over: Any) -> SimpleNamespace:  # noqa: ANN401
    """A decoded frame of a planar or packed layout; `components` are `(plane, bits)`."""
    given = {
        "name": "x",
        "padded_bits_per_pixel": bits,
        "components": [SimpleNamespace(plane=p, bits=b) for p, b in components],
        "has_palette": False,
        "chroma_width": lambda width: width,
    }
    return SimpleNamespace(planes=planes, format=SimpleNamespace(**{**given, **over}), width=2, height=2)


def test_a_frame_is_read_from_its_planes_without_the_padding() -> None:
    """A packed layout, a 10-bit planar one and an interleaved chroma plane keep every pixel byte and no padding."""
    packed = _Plane(bytes(range(20)), width=2, height=2, line_size=10)
    components = [(0, 8), (0, 8), (0, 8)]
    assert frames.stored(_stored([packed], 32, components)).tolist() == [*range(8), *range(10, 18)]
    luma, chroma = _Plane(bytes(range(12)), 2, 2, 6), _Plane(bytes(range(100, 106)), 1, 1, 6)
    planar = _stored([luma, chroma, chroma], 24, [(0, 10), (1, 10), (2, 10)])
    assert frames.stored(planar).tolist() == [0, 1, 2, 3, 6, 7, 8, 9, 100, 101, 100, 101]
    interleaved = _stored([luma, chroma], 24, [(0, 10), (1, 10), (1, 10)])
    assert frames.stored(interleaved).tolist() == [0, 1, 2, 3, 6, 7, 8, 9, 100, 101, 102, 103]


def test_an_odd_row_of_shared_chroma_keeps_its_last_group() -> None:
    """Three pixels of a packed 4:2:2 layout are two groups of four bytes: the last holds the third pixel's chroma."""
    row = _Plane(bytes(range(12)), width=3, height=1, line_size=12)
    frame = _stored([row], 16, [(0, 8), (0, 8), (0, 8)], chroma_width=lambda width: -(-width // 2))
    assert frames.stored(frame).tolist() == list(range(8))


def test_a_palette_is_part_of_the_pixels() -> None:
    """Two frames of the same indices under two palettes differ."""

    def indexed(level: int) -> SimpleNamespace:
        frame = _stored([_Plane(bytes([0, 1]), 2, 1, 2), _Plane(b"", 256, 1, 0)], 8, [(0, 8)], has_palette=True)
        frame.to_ndarray = lambda: (numpy.zeros((1, 2), numpy.uint8), numpy.full((256, 4), level, numpy.uint8))
        return frame

    dark, light = frames.stored(indexed(0)), frames.stored(indexed(9))
    assert dark.tolist() == [0, 1, *([0] * 1024)] and light.tolist() == [0, 1, *([9] * 1024)]


def test_a_frame_without_planes_is_a_content_fault_naming_its_layout() -> None:
    """A frame whose pixels are not in memory is refused, never digested as an empty one."""
    with pytest.raises(ContentFault, match="vaapi"):
        frames.stored(_stored([], 0, [], name="vaapi"))


@pytest.fixture
def digests(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The time of each frame the reader digests, in order: how often a clip's span is decoded for its root."""
    seen: list[int] = []
    add = frames.FrameDigest.frame

    def counted(self: Any, layout: str, size: tuple[int, int], t_ns: int, pixels: numpy.ndarray) -> None:  # noqa: ANN401
        seen.append(t_ns)
        add(self, layout, size, t_ns, pixels)

    monkeypatch.setattr(frames.FrameDigest, "frame", counted)
    return seen


def _clip(video: dict[str, Any], span: tuple[int, int]) -> dict[str, Any]:
    [(_, root)] = frames.StubFrames().roots(video, [span])
    bound = from_wire_form(clip_wire(video, span, str(root), None))
    assert isinstance(bound, Video)
    return wire_form(bound.model_copy(update={"stamp": video_io.stamp(bound.source)}))


def test_a_visit_of_a_clip_checks_its_root_in_the_same_pass(digests: list[int]) -> None:
    """Every frame of the span is digested once, also when the visit ends early, and a false root is refused."""
    clip = _clip(_video(), (3 * STEP, 9 * STEP))
    digests.clear()
    seen, _, line = _visited(clip, stop=1)
    assert [i for i, _ in seen] == [0, 1] and digests == [i * STEP for i in range(3, 9)]
    assert line.times_ns.tolist() == [i * STEP for i in range(6)] and line.end_ns == 6 * STEP
    with pytest.raises(ContentFault, match="not the frames root"):
        _visited({**clip, "frames_root": "ab" * 32}, stop=1)


def test_a_visit_after_the_timeline_does_not_check_the_root_again(digests: list[int]) -> None:
    """Given the timeline `timeline` read, a visit digests nothing and shows the same frames and times."""
    clip = _clip(_video(), (3 * STEP, 9 * STEP))
    alone = _visited(clip)
    line = frames.StubFrames().timeline(clip)
    digests.clear()
    shown: list[tuple[int, int]] = []

    def see(index: int, t: int, frame: Any, early_ns: Fraction) -> bool:  # noqa: ANN401, ARG001
        shown.append((index, t))
        return True

    assert frames.StubFrames().visit(clip, see, line) is line
    assert shown == alone[0] and digests == []
