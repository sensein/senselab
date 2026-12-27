"""`multimodal.frames` pixels: the RGB frames of a video or a clip at given positions, decoded from the span alone."""

import struct
from collections.abc import Iterator
from fractions import Fraction
from io import BytesIO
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
from senselab_worker import fake_av
from senselab_worker.faults import ContentFault, UnsupportedInput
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


def _visited(
    video: dict[str, Any], stop: int | None = None, reader: frames.StubFrames | None = None
) -> tuple[list[tuple[int, int]], numpy.ndarray, Any]:
    """Return the `(index, time)` of the frames `visit` shows, their RGB, and its timeline; stop after index `stop`."""
    seen: list[tuple[int, int]] = []
    shown: list[numpy.ndarray] = []

    def see(index: int, t: int, frame: Any, early_ns: Fraction) -> bool:  # noqa: ANN401, ARG001
        seen.append((index, t))
        shown.append(frames.rgb(frame))
        return index != stop

    line = (reader or frames.StubFrames()).visit(video, see)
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


class _Counted(frames.StubFrames):
    """The stub reader, recording the time of each frame it reads to digest."""

    def __init__(self) -> None:
        self.digested: list[int] = []

    def frames(self, data: bytes, start_ns: int, end_ns: int) -> Iterator[frames.Frame]:
        for frame in super().frames(data, start_ns, end_ns):
            self.digested.append(frame[0])
            yield frame


def _clip(video: dict[str, Any], span: tuple[int, int]) -> dict[str, Any]:
    [(_, root)] = frames.StubFrames().roots(video, [span])
    bound = from_wire_form(clip_wire(video, span, str(root), None))
    assert isinstance(bound, Video)
    return wire_form(bound.model_copy(update={"stamp": video_io.stamp(bound.source)}))


def test_a_visit_of_a_clip_checks_its_root_in_the_same_pass() -> None:
    """Every frame of the span is digested once, also when the visit ends early, and a false root is refused."""
    clip = _clip(_video(), (3 * STEP, 9 * STEP))
    reader = _Counted()
    seen, _, line = _visited(clip, stop=1, reader=reader)
    assert [i for i, _ in seen] == [0, 1] and reader.digested == [i * STEP for i in range(3, 9)]
    assert line.times_ns.tolist() == [i * STEP for i in range(6)] and line.end_ns == 6 * STEP
    with pytest.raises(ContentFault, match="not the frames root"):
        _visited({**clip, "frames_root": "ab" * 32}, stop=1)


def test_a_visit_after_the_timeline_does_not_check_the_root_again() -> None:
    """Given the timeline `timeline` read, a visit digests nothing and shows the same frames and times."""
    clip = _clip(_video(), (3 * STEP, 9 * STEP))
    alone = _visited(clip)
    line = frames.StubFrames().timeline(clip)
    reader = _Counted()
    shown: list[tuple[int, int]] = []

    def see(index: int, t: int, frame: Any, early_ns: Fraction) -> bool:  # noqa: ANN401, ARG001
        shown.append((index, t))
        return True

    assert reader.visit(clip, see, line) is line
    assert shown == alone[0] and reader.digested == []


class _RgbPlane(bytes):
    """The bytes of a decoded frame's only plane, of RGB rows."""

    width, height, line_size = 3, 2, 9


class _Decoded:
    """A decoded frame of 3x2 pixels, `(row, column, 0)`, at `t_ms`, that states a display matrix or none."""

    width, height, time_base, key_frame = 3, 2, Fraction(1, 1000), True
    format = SimpleNamespace(name="rgb24", has_palette=False, padded_bits_per_pixel=24, chroma_width=lambda width: 0)

    def __init__(self, *matrix: int, t_ms: int = 0) -> None:
        a, b, c, d = matrix or (0, 0, 0, 0)
        self.side_data = {"DISPLAYMATRIX": struct.pack("=9i", a, b, 0, c, d, 0, 0, 0, 1 << 30)} if matrix else {}
        self.pts = t_ms

    @property
    def planes(self) -> list[_RgbPlane]:
        return [_RgbPlane(self.to_ndarray("rgb24").tobytes())]

    def to_ndarray(self, format: str, width: int = 3, height: int = 2) -> numpy.ndarray:  # noqa: A002 - PyAV's keyword
        rows, columns = numpy.arange(height) * 2 // height, numpy.arange(width) * 3 // width
        pixels = numpy.zeros((height, width, 3), dtype=numpy.uint8)
        pixels[..., 0], pixels[..., 1] = rows[:, None], columns[None, :]
        return pixels


class _Opened(fake_av.Container):
    """A container of one video stream, 12 frames 100 ms apart, of which every fourth can be sought."""

    format = SimpleNamespace(name="mp4")

    def __init__(self, stated: dict[int, tuple[int, int, int, int]]) -> None:
        """State the matrices of `stated` at the frames that are its keys; no other frame states one."""
        super().__init__([fake_av.Stream(0, "video", width=3, height=2)], [])
        self.pictures = [_Decoded(*stated.get(i, ()), t_ms=100 * i) for i in range(12)]
        self.at = 0

    def seek(self, ticks: int, **options: object) -> None:
        self.at = max(0, ticks) // 400 * 4

    def demux(self, stream: fake_av.Stream) -> Iterator[Any]:
        while self.at < len(self.pictures):
            self.at += 1
            yield SimpleNamespace(dts=self.pictures[self.at - 1].pts, size=1, pos=0)

    def decode(self, stream: fake_av.Stream) -> Iterator[Any]:
        while self.at < len(self.pictures):
            self.at += 1
            yield self.pictures[self.at - 1]


UPRIGHT, LEFT, OVER, RIGHT = (1, 0, 0, 1), (0, -1, 1, 0), (-1, 0, 0, -1), (0, 1, -1, 0)
"""The display matrices of a frame turned by 0, 90, 180 and 270 degrees counterclockwise."""
MS = 1_000_000


@pytest.mark.parametrize(
    ("matrix", "size", "first"), [(LEFT, (2, 3), [0, 2]), (OVER, (3, 2), [1, 2]), (RIGHT, (2, 3), [1, 0])]
)
def test_a_frame_is_read_turned_as_its_display_matrix_states(
    matrix: tuple[int, int, int, int], size: tuple[int, int], first: list[int]
) -> None:
    """Its size, its pixels and its reduced pixels are the upright ones; `first` is the stored pixel at the top left."""
    frame, _ = frames.upright(_Decoded(*matrix), None)
    assert (frame.width, frame.height) == size
    pixels = frames.rgb(frame)
    assert pixels.shape == (size[1], size[0], 3) and pixels[0, 0, :2].tolist() == first
    small = frame.to_ndarray(format="rgb24", width=2 * size[0], height=2 * size[1])
    assert small.shape == (2 * size[1], 2 * size[0], 3) and numpy.array_equal(small[::2, ::2], pixels)


@pytest.mark.parametrize("matrix", [(), UPRIGHT, (0, 0, 0, 0)], ids=["none", "identity", "zero"])
def test_a_frame_without_a_rotation_is_given_as_it_is(matrix: tuple[int, ...]) -> None:
    """No matrix, or one that turns nothing, wraps nothing, so the frame and its root are what they were."""
    plain = _Decoded(*matrix)
    assert frames.upright(plain, None) == (plain, 0)


@pytest.mark.parametrize(
    ("matrix", "named"),
    [((-1, 0, 0, 1), True), ((0, -1, -1, 0), True), ((2, -1, 1, 2), True), ((1, 0, 0, -1), False)],
)
def test_a_frame_no_quarter_turn_makes_upright_is_refused(matrix: tuple[int, int, int, int], named: bool) -> None:
    """The refusal names `video.standardize`, but for a frame mirrored top to bottom, which it can copy as it is."""
    with pytest.raises(UnsupportedInput, match="display matrix") as raised:
        frames.upright(_Decoded(*matrix), None)
    assert ("video.standardize" in str(raised.value)) is named


@pytest.mark.parametrize("span", [None, (0, 1200 * MS), (500 * MS, 1200 * MS)], ids=["whole", "from the start", "late"])
@pytest.mark.parametrize("stated", [{0: LEFT}, {0: LEFT, 4: LEFT, 8: LEFT}], ids=["once", "at each keyframe"])
def test_a_rotation_stated_on_some_frames_holds_for_the_stream(
    monkeypatch: pytest.MonkeyPatch, span: tuple[int, int] | None, stated: dict[int, tuple[int, int, int, int]]
) -> None:
    """Every frame is turned, also those read from a seek past the only one that states the rotation."""
    fake_av.install(monkeypatch, _Opened(stated))
    sizes, _, _ = frames._visited(BytesIO(), span, lambda read, _: [(f.width, f.height) for _, f in read])
    assert set(sizes) == {(2, 3)} and len(sizes) == (12 if span is None or span[0] == 0 else 8)


@pytest.mark.parametrize(
    "stated", [{0: LEFT, 4: RIGHT}, {4: LEFT}, {0: LEFT, 4: UPRIGHT}], ids=["another", "a late one", "none again"]
)
@pytest.mark.parametrize("span", [None, (500 * MS, 1200 * MS)], ids=["whole", "late"])
def test_a_rotation_that_changes_is_refused(
    monkeypatch: pytest.MonkeyPatch, span: tuple[int, int] | None, stated: dict[int, tuple[int, int, int, int]]
) -> None:
    """A video that states a second rotation is a typed fault, not frames of two orientations."""
    fake_av.install(monkeypatch, _Opened(stated))
    with pytest.raises(UnsupportedInput, match="rotation changes"):
        frames._visited(BytesIO(), span, lambda read, _: list(read))


def _open(monkeypatch: pytest.MonkeyPatch, stated: dict[int, tuple[int, int, int, int]]) -> frames.PyAvFrames:
    """The PyAV reader, whose PyAV opens any file as `_Opened(stated)`."""
    fake_av.install(monkeypatch, _Opened(stated))
    return frames.PyAvFrames()


@pytest.mark.parametrize(
    ("matrix", "size"), [(UPRIGHT, (3, 2)), (LEFT, (2, 3)), (OVER, (3, 2)), (RIGHT, (2, 3))], ids=[0, 90, 180, 270]
)
def test_the_size_of_a_video_is_that_of_its_upright_frames(
    monkeypatch: pytest.MonkeyPatch, matrix: tuple[int, int, int, int], size: tuple[int, int]
) -> None:
    """A quarter turn swaps the stored width and height."""
    assert _open(monkeypatch, {0: matrix}).size(_video()) == size


def test_the_size_of_a_video_no_quarter_turn_makes_upright_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """There is no upright frame to give the size of."""
    with pytest.raises(UnsupportedInput, match="display matrix"):
        _open(monkeypatch, {0: (-1, 0, 0, 1)}).size(_video())


def test_frames_sought_past_the_one_that_states_the_rotation_are_turned(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rotation is that of the stream's first frame, for each frame sought; another one stated there is refused."""
    line = frames.timeline_of([100 * MS * i for i in range(12)], None)
    seen: list[tuple[int, int, int]] = []

    def see(index: int, _: int, frame: Any, __: Fraction) -> bool:  # noqa: ANN401
        seen.append((index, frame.width, frame.height))
        return True

    _open(monkeypatch, {0: LEFT}).visit_at(_video(), see, line, numpy.array([0, 5, 9]))
    assert seen == [(0, 2, 3), (5, 2, 3), (9, 2, 3)]
    with pytest.raises(UnsupportedInput, match="rotation changes"):
        _open(monkeypatch, {0: LEFT, 4: RIGHT}).visit_at(_video(), see, line, numpy.array([5]))


def test_a_rotation_is_part_of_a_clips_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """Four turns of the same stored pixels have four roots; a matrix that turns nothing has the root of none."""

    def root(stated: dict[int, tuple[int, int, int, int]]) -> str | None:
        fake_av.install(monkeypatch, _Opened(stated))
        [(times, found)], _, _ = frames._spans_of(BytesIO(), [(0, 1200 * MS)])
        assert len(times) == 12
        return found

    assert len({root({0: turn}) for turn in (UPRIGHT, LEFT, OVER, RIGHT)}) == 4
    assert root({0: UPRIGHT}) == root({}) == root({0: (0, 0, 0, 0)})


def test_a_root_holds_the_layout_with_its_rotation_and_the_stored_size() -> None:
    """The digested stream of a turned frame names the turn, and its size and pixels are those stored."""
    turned, _ = frames.upright(_Decoded(*LEFT), None)
    layout, size, pixels = frames._form(7, turned)[1:]
    assert (layout, size) == ("rgb24, turned 90", (3, 2))
    assert numpy.array_equal(pixels.reshape(2, 3, 3), _Decoded().to_ndarray("rgb24"))
