"""`video.tile_frames`: which frames of a video are analyzed for each tile, and the row each one gives."""

import tracemalloc
from typing import Any

import numpy
import pytest
from senselab.multimodal.frames import StubFrames, timeline_of
from senselab.video import tile_frames
from senselab.video.tile_rows import BOX, rows_wire
from senselab_core.kernel.wire import wire_form
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_worker.faults import ContentFault, UnsupportedInput
from shown_fixture import Shown

pytestmark = pytest.mark.logic
STEP = 1_000_000_000 // AVI_FPS
COLUMNS = dict.fromkeys(BOX, "px")
Row = tuple[str, tuple[int, int], tuple[int, int, int, int]]


def _video(frames: int = 10) -> dict[str, Any]:
    return wire_form(synth_video(scratch_directory() / f"tf-{frames}.avi", frames=frames, seed=3))


def _tiles(*rows: Row) -> dict[str, Any]:
    return rows_wire([r[0] for r in rows], [r[1] for r in rows], COLUMNS, [r[2] for r in rows], "c", 1)


def _read(tiles: dict[str, Any], fps: str | None, frames: int = 10, width: int = 640, most: float = 8.0) -> Any:  # noqa: ANN401
    crops: list[tuple[str, int, tuple[int, ...]]] = []

    def visit(sample: tile_frames.Sample, pixels: numpy.ndarray) -> None:
        crops.append((sample.place.tile, sample.start_ns, pixels.shape))

    return crops, tile_frames.each(StubFrames(), _video(frames), tiles, tile_frames.Sampling(fps, most, width), visit)


def test_each_tile_is_read_at_the_rate_during_its_rows_alone() -> None:
    """A frame is given once per tile that is on screen then: at its start, not at its end."""
    tiles = _tiles(("T0", (0, 10 * STEP), (0, 0, 8, 16)), ("T1", (4 * STEP, 8 * STEP), (8, 0, 8, 8)))
    crops, found = _read(tiles, "25/2")
    assert [(t, at // STEP) for t, at, _ in crops] == [
        ("T0", 0), ("T0", 2), ("T0", 4), ("T1", 4), ("T0", 6), ("T1", 6), ("T0", 8),
    ]  # fmt: skip
    assert {t: shape for t, _, shape in crops} == {"T0": (16, 8, 3), "T1": (8, 8, 3)}
    assert found.step_ns == 2 * STEP


def test_a_row_lasts_until_the_next_analyzed_frame_or_its_tile_ends() -> None:
    """Rows of one tile do not overlap, and none outlasts the tile or the video."""
    _, found = _read(_tiles(("T0", (0, 5 * STEP), (0, 0, 8, 8))), "25/2")
    assert (found.spans() // STEP).tolist() == [[0, 2], [2, 4], [4, 5]]


def test_the_videos_own_rate_gives_each_frame_once() -> None:
    """Every frame is a sample, a frame's step long."""
    _, found = _read(_tiles(("T0", (0, 10 * STEP), (0, 0, 8, 8))), str(AVI_FPS))
    assert (found.spans()[:, 0] // STEP).tolist() == list(range(10)) and found.step_ns == STEP


def test_a_rate_that_does_not_divide_the_frame_rate_takes_the_first_frame_at_each_instant() -> None:
    """25 frames per second at 10: the instants 0, 100, 200 and 300 ms have the frames at 0, 120, 200 and 320 ms."""
    _, found = _read(_tiles(("T0", (0, 10 * STEP), (0, 0, 8, 8))), "10")
    assert (found.spans() // STEP).tolist() == [[0, 3], [3, 5], [5, 8], [8, 10]]
    assert found.step_ns == 100_000_000


def test_a_rate_above_the_frame_rate_gives_each_frame_once() -> None:
    """At 100 a second each of 25 is a sample, a frame's step long."""
    _, found = _read(_tiles(("T0", (0, 10 * STEP), (0, 0, 8, 8))), "100")
    assert (found.spans()[:, 0] // STEP).tolist() == list(range(10)) and found.step_ns == STEP


@pytest.mark.parametrize(
    ("most", "taken"), [(8.0, [0, 4, 7]), (12.5, [0, 2, 4, 6, 8]), (25.0, [*range(10)]), (0.5, [0])]
)
def test_with_no_rate_it_is_the_settings_highest(most: float, taken: list[int]) -> None:
    """At most 8 of 25 frames per second is the first frame at or after each eighth of a second."""
    _, found = _read(_tiles(("T0", (0, 10 * STEP), (0, 0, 8, 8))), None, most=most)
    assert (found.spans()[:, 0] // STEP).tolist() == taken


UNEVEN_MS = (0, 90, 110, 180, 230, 700, 760, 810, 890, 1000)
"""Frame times with a jitter and a gap: at 10 a second no frame is there for the instants 300 to 600 ms."""


@pytest.mark.parametrize("fps", ["10", None])
def test_uneven_frame_times_are_sampled_by_the_frames_own_times(fps: str | None) -> None:
    """The first frame at or after each tenth of a second is read, once; its row lasts to the next, through a gap."""
    ms = 1_000_000

    class Uneven(StubFrames):
        def timeline(self, video: Any) -> Any:  # noqa: ANN401, ARG002
            return timeline_of([t * ms for t in UNEVEN_MS], None)

    video, read = _video(), []
    pixels = StubFrames().pixels(video, numpy.arange(10))

    def visit(sample: tile_frames.Sample, crop: numpy.ndarray) -> None:
        read.append((sample.start_ns // ms, [i for i in range(10) if numpy.array_equal(pixels[i], crop)]))

    height, width = pixels.shape[1:3]
    tiles = _tiles(("T0", (0, 1050 * ms), (0, 0, width, height)))
    found = tile_frames.each(Uneven(), video, tiles, tile_frames.Sampling(fps, 10.0, 640), visit)
    assert read == [(0, [0]), (110, [2]), (230, [4]), (700, [5]), (810, [7]), (1000, [9])]
    assert (found.spans() // ms).tolist() == [[0, 110], [110, 230], [230, 700], [700, 810], [810, 1000], [1000, 1050]]
    note = found.note("b", {"more": 1})
    assert note["counts"] == {
        "held_frames": 5, "late_frames": 0, "passed_over": 0, "covered_ns": 1050 * ms, "more": 1
    }  # fmt: skip
    assert note["spans_ns"]["held_frames"] == [[300 * ms, 700 * ms], [900 * ms, 1000 * ms]]


def test_only_the_time_a_tile_is_on_screen_is_counted() -> None:
    """Two rows of tiles that overlap are one span; no time is covered while none is there."""
    tiles = _tiles(
        ("T0", (0, 3 * STEP), (0, 0, 8, 8)),
        ("T1", (2 * STEP, 5 * STEP), (8, 0, 8, 8)),
        ("T0", (8 * STEP, 9 * STEP), (0, 0, 8, 8)),
    )
    _, found = _read(tiles, "50")
    assert found.where["covered_ns"] == [(0, 5 * STEP), (8 * STEP, 9 * STEP)]
    assert (found.counts["covered_ns"], found.counts["held_frames"]) == (6 * STEP, 6)


def test_a_video_shorter_than_a_period_is_analyzed_at_its_first_frame() -> None:
    """Three frames at one frame per second still give the first."""
    _, found = _read(_tiles(("T0", (0, 3 * STEP), (0, 0, 8, 8))), "1", frames=3)
    assert found.spans().tolist() == [[0, 3 * STEP]]


def test_no_tile_and_a_tile_past_the_end_give_no_sample() -> None:
    """With nothing on screen no frame is read, and no row says one was."""
    for tiles in (_tiles(), _tiles(("T0", (100 * STEP, 101 * STEP), (0, 0, 8, 8)))):
        crops, found = _read(tiles, "5")
        assert crops == [] and found.tiles == []


def test_frames_are_scaled_so_that_the_widest_tile_has_the_asked_width() -> None:
    """A 16-pixel tile read at 8 halves the frame; a narrower one beside it keeps the same scale; none is enlarged."""
    tiles = _tiles(("T0", (0, STEP), (0, 0, 16, 16)), ("T1", (0, STEP), (0, 0, 8, 8)))
    crops, _ = _read(tiles, str(AVI_FPS), width=8)
    assert [shape for _, _, shape in crops] == [(8, 8, 3), (4, 4, 3)]
    assert [shape for _, _, shape in _read(tiles, str(AVI_FPS), width=640)[0]] == [(16, 16, 3), (8, 8, 3)]


def test_an_upright_frame_is_scaled_by_its_width() -> None:
    """A frame higher than wide, with no box, is read at the asked width and keeps its shape."""
    reader = Shown([numpy.full((64, 32, 3), 9, numpy.uint8)] * 2)
    crops: list[tuple[int, ...]] = []
    tiles = {**_tiles(("T0", (0, STEP), (0, 0, 1, 1))), "value_names": [], "value_units": [], "values": None}
    sampling = tile_frames.Sampling(str(AVI_FPS), 8.0, 16)
    tile_frames.each(reader, _video(2), tiles, sampling, lambda _, pixels: crops.append(pixels.shape))
    assert crops == [(32, 16, 3)]


def test_a_sample_says_where_in_the_video_its_picture_is() -> None:
    """The region is in the first frame's pixels, however small the picture is read; without a box it is the frame."""
    frames = Shown([numpy.full((64, 32, 3), 9, numpy.uint8), numpy.full((32, 16, 3), 9, numpy.uint8)])
    boxed = _tiles(("T0", (0, 2 * STEP), (8, 16, 16, 24)))
    whole = {**boxed, "value_names": [], "value_units": [], "values": None}
    for tiles, region in ((boxed, (8, 16, 16, 24)), (whole, (0, 0, 32, 64))):
        seen: list[tile_frames.Sample] = []
        sampling = tile_frames.Sampling(str(AVI_FPS), 8.0, 8)
        tile_frames.each(frames, _video(2), tiles, sampling, lambda s, _, seen=seen: seen.append(s))  # type: ignore[misc]
        assert [s.region for s in seen] == [region] * 2


def _halves(height: int, width: int) -> numpy.ndarray:
    """A frame whose left half is dark and whose right half is bright."""
    out = numpy.full((height, width, 3), 10, numpy.uint8)
    out[:, width // 2 :] = 200
    return out


def test_a_frame_of_another_size_is_read_at_the_first_ones() -> None:
    """A call whose frames become smaller, or larger, keeps its tiles where they are."""
    reader = Shown([_halves(36, 64), _halves(18, 32), _halves(72, 128), _halves(24, 42)])
    tiles = _tiles(("T0", (0, 4 * STEP), (0, 0, 32, 36)), ("T1", (0, 4 * STEP), (32, 0, 32, 36)))
    for width, shape in ((640, (36, 32, 3)), (16, (18, 16, 3))):
        found: list[tuple[str, tuple[int, ...], float]] = []

        def visit(sample: tile_frames.Sample, pixels: numpy.ndarray, found: Any = found) -> None:  # noqa: ANN401
            found.append((sample.place.tile, pixels.shape, float(pixels.mean())))

        tile_frames.each(reader, _video(4), tiles, tile_frames.Sampling(str(AVI_FPS), 8.0, width), visit)
        assert found == [("T0", shape, 10.0), ("T1", shape, 200.0)] * 4


def test_a_frame_of_another_shape_is_refused() -> None:
    """Turned or cropped frames have no place that is that of the first ones' tiles."""
    for other in ((64, 36), (36, 48)):
        reader = Shown([_halves(36, 64), _halves(*other)])
        with pytest.raises(UnsupportedInput, match=r"change their shape, from 64 x 36 to"):
            tile_frames.each(
                reader,
                _video(2),
                _tiles(("T0", (0, 2 * STEP), (0, 0, 8, 8))),
                tile_frames.Sampling(str(AVI_FPS), 8.0, 640),
                lambda *_: None,
            )


def test_a_tile_past_the_edge_of_the_frame_is_refused() -> None:
    """A box that runs over the right edge is not cut short: its shares would be of another box."""
    with pytest.raises(UnsupportedInput, match="not inside the video's frames"):
        _read(_tiles(("T0", (0, STEP), (120, 0, 640, 16))), None)


def test_a_sample_says_which_frame_it_is_and_whether_its_place_is_seen_again() -> None:
    """The last sample of a tile at one place is marked, whichever of its rows it is in."""
    here, there = (0, 0, 8, 8), (8, 0, 8, 8)
    tiles = _tiles(
        ("T0", (0, 2 * STEP), here), ("T0", (2 * STEP, 4 * STEP), there), ("T0", (6 * STEP, 8 * STEP), here),
        ("T1", (0, 8 * STEP), here), ("T2", (STEP, STEP + 1), there), ("T2", (8 * STEP + 1, 9 * STEP), there),
    )  # fmt: skip
    seen: list[tile_frames.Sample] = []
    tile_frames.each(
        StubFrames(), _video(), tiles, tile_frames.Sampling(str(AVI_FPS), 8.0, 640), lambda s, _: seen.append(s)
    )
    assert [(s.at, s.last) for s in seen if s.place.tile == "T0"] == [
        (0, False), (1, False), (2, False), (3, True), (6, False), (7, True),
    ]  # fmt: skip
    assert [s.at for s in seen if s.place.tile == "T1" and s.last] == [7]
    assert [(s.at, s.last) for s in seen if s.place.tile == "T2"] == [(1, True)]


@pytest.mark.parametrize(("times_ms", "end_ms"), [((0, 100, 190), 200), ((0, 100, 104), 156)])
def test_the_last_row_ends_after_one_period_or_with_the_video(times_ms: tuple[int, ...], end_ms: int) -> None:
    """At ten frames a second the frame at 100 ms lasts until 200 ms, or less where the video ends before."""
    ms = 1_000_000

    class Uneven(StubFrames):
        def timeline(self, video: Any) -> Any:  # noqa: ANN401, ARG002
            return timeline_of([t * ms for t in times_ms], None)

    tiles = _tiles(("T0", (0, 1000 * ms), (0, 0, 8, 8)))
    found = tile_frames.each(Uneven(), _video(3), tiles, tile_frames.Sampling("10", 8.0, 640), lambda *_: None)
    assert (found.spans() // ms).tolist() == [[0, 100], [100, end_ms]]


def test_a_video_that_ends_before_its_index_does_is_a_content_fault() -> None:
    """The timeline says ten frames and the pass shows six: the rows of the rest are not left out unsaid."""

    class Short(StubFrames):
        def timeline(self, video: Any) -> Any:  # noqa: ANN401, ARG002
            return super().timeline(_video(10))

    with pytest.raises(ContentFault, match="ends after 6 of the 10 frames"):
        tile_frames.each(
            Short(),
            _video(6),
            _tiles(("T0", (0, 10 * STEP), (0, 0, 8, 8))),
            tile_frames.Sampling(str(AVI_FPS), 8.0, 640),
            lambda *_: None,
        )


def test_a_row_is_held_as_its_numbers_alone() -> None:
    """A thousand rows of 67 values take eight bytes a value, with the buffer's spare room, and no object per value."""
    rows = tile_frames.Rows()
    values = numpy.random.default_rng(0).random((1000, 67))
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        for row in values:
            rows.add(row.tolist())
        held = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    assert held < 1.2 * values.nbytes, f"{held} bytes hold {values.nbytes} bytes of values"
    assert numpy.array_equal(rows.values().reshape(values.shape), values)


def test_a_sample_may_give_several_rows() -> None:
    """Each row of a sample has the sample's tile and time, and the rows keep the order they were added in."""
    _, found = _read(_tiles(("T0", (0, 3 * STEP), (0, 0, 8, 8))), str(AVI_FPS))
    rows = tile_frames.Rows()
    for sample in ([[1.0]], [[2.0], [3.0]], [[4.0]]):
        rows.add(*sample)
    wire = found.wire({"v": "1"}, rows, "c")
    assert (numpy.asarray(wire["start_ns"]) // STEP).tolist() == [0, 1, 1, 2]
    assert wire["label"].tolist() == ["T0"] * 4 and wire["values"].ravel().tolist() == [1, 2, 3, 4]
