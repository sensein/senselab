"""`video.tile_frames`: which frames of a video are analysed for each tile, and the row each one gives."""

import tracemalloc
from typing import Any

import numpy
import pytest
from senselab.multimodal.frames import StubFrames
from senselab.video import tile_frames
from senselab.video.tile_rows import BOX, rows_wire
from senselab_core.kernel.wire import wire_form
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_worker.faults import ContentFault, UnsupportedInput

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


def test_a_row_lasts_until_the_next_analysed_frame_or_its_tile_ends() -> None:
    """Rows of one tile do not overlap, and none outlasts the tile or the video."""
    _, found = _read(_tiles(("T0", (0, 5 * STEP), (0, 0, 8, 8))), "25/2")
    assert (found.spans() // STEP).tolist() == [[0, 2], [2, 4], [4, 5]]


def test_the_videos_own_rate_gives_each_frame_once() -> None:
    """Every frame is a sample, a frame's step long."""
    _, found = _read(_tiles(("T0", (0, 10 * STEP), (0, 0, 8, 8))), str(AVI_FPS))
    assert (found.spans()[:, 0] // STEP).tolist() == list(range(10)) and found.step_ns == STEP


@pytest.mark.parametrize("fps", ["8", "10", "100"])
def test_a_rate_that_does_not_divide_the_frame_rate_is_refused(fps: str) -> None:
    """25 frames per second are not taken at 8, 10 or 100; the refusal names the video's rate."""
    with pytest.raises(UnsupportedInput, match="25"):
        _read(_tiles(("T0", (0, 10 * STEP), (0, 0, 8, 8))), fps)


@pytest.mark.parametrize(("most", "stride"), [(8.0, 4), (12.5, 2), (25.0, 1), (100.0, 1), (0.5, 50)])
def test_with_no_rate_it_is_the_fastest_divisor_the_settings_allow(most: float, stride: int) -> None:
    """At most 8 of 25 frames per second is every fourth; at most the video's own rate or more is every frame."""
    _, found = _read(_tiles(("T0", (0, 10 * STEP), (0, 0, 8, 8))), None, most=most)
    assert (found.spans()[:, 0] // STEP).tolist() == list(range(0, 10, stride))
    assert found.step_ns == stride * STEP


def test_a_video_whose_times_tell_no_rate_is_refused_with_and_without_one() -> None:
    """Uneven frame times have no rate to divide."""

    class Uneven(StubFrames):
        def timeline(self, video: Any) -> Any:  # noqa: ANN401
            line = super().timeline(video)
            times = line.times_ns.copy()
            times[3:] += 9_000_000
            return line._replace(times_ns=times, declared_rate=None)

    tiles = _tiles(("T0", (0, 10 * STEP), (0, 0, 8, 8)))
    for fps in ("5", None):
        with pytest.raises(
            UnsupportedInput, match=r"uneven frame times, measured .* fps.*video\.standardize\(fps=\.\.\.\)"
        ):
            tile_frames.each(Uneven(), _video(), tiles, tile_frames.Sampling(fps, 8.0, 640), lambda *_: None)


def test_a_video_shorter_than_a_period_is_analysed_at_its_first_frame() -> None:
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
