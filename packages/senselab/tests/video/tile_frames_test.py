"""`video.tile_frames`: which frames of a video are analysed for each tile, and the row each one gives."""

from typing import Any

import numpy
import pytest
from senselab.multimodal.frames import StubFrames
from senselab.video import tile_frames
from senselab.video.tile_rows import BOX, rows_wire
from senselab_core.kernel.wire import wire_form
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video

pytestmark = pytest.mark.logic
STEP = 1_000_000_000 // AVI_FPS
COLUMNS = dict.fromkeys(BOX, "px")
Row = tuple[str, tuple[int, int], tuple[int, int, int, int]]


def _video(frames: int = 10) -> dict[str, Any]:
    return wire_form(synth_video(scratch_directory() / f"tf-{frames}.avi", frames=frames, seed=3))


def _tiles(*rows: Row) -> dict[str, Any]:
    return rows_wire([r[0] for r in rows], [r[1] for r in rows], COLUMNS, [r[2] for r in rows], "c", 1)


def _read(tiles: dict[str, Any], fps: float, frames: int = 10, width: int = 640) -> Any:  # noqa: ANN401
    crops: list[tuple[str, int, tuple[int, ...]]] = []

    def visit(sample: tile_frames.Sample, pixels: numpy.ndarray) -> None:
        crops.append((sample.place.tile, sample.start_ns, pixels.shape))

    return crops, tile_frames.each(StubFrames(), _video(frames), tiles, tile_frames.Sampling(fps, width), visit)


def test_each_tile_is_read_at_the_rate_during_its_rows_alone() -> None:
    """A frame is given once per tile that is on screen then: at its start, not at its end."""
    tiles = _tiles(("T0", (0, 10 * STEP), (0, 0, 8, 16)), ("T1", (4 * STEP, 8 * STEP), (8, 0, 8, 8)))
    crops, found = _read(tiles, AVI_FPS / 2)
    assert [(t, at // STEP) for t, at, _ in crops] == [
        ("T0", 0), ("T0", 2), ("T0", 4), ("T1", 4), ("T0", 6), ("T1", 6), ("T0", 8),
    ]  # fmt: skip
    assert {t: shape for t, _, shape in crops} == {"T0": (16, 8, 3), "T1": (8, 8, 3)}
    assert found.step_ns == 2 * STEP


def test_a_row_lasts_until_the_next_analysed_frame_or_its_tile_ends() -> None:
    """Rows of one tile do not overlap, and none outlasts the tile or the video."""
    _, found = _read(_tiles(("T0", (0, 5 * STEP), (0, 0, 8, 8))), AVI_FPS / 2)
    assert [(s.start_ns // STEP, s.end_ns // STEP) for s in found.samples] == [(0, 2), (2, 4), (4, 5)]


def test_a_rate_over_the_videos_gives_each_frame_once() -> None:
    """Frames are never made up: at four times the native rate each frame is analysed once."""
    _, found = _read(_tiles(("T0", (0, 10 * STEP), (0, 0, 8, 8))), AVI_FPS * 4)
    assert [s.start_ns // STEP for s in found.samples] == list(range(10)) and found.step_ns == STEP


def test_a_video_shorter_than_a_period_is_analysed_at_its_first_frame() -> None:
    """Three frames at one frame per second still give the first."""
    _, found = _read(_tiles(("T0", (0, 3 * STEP), (0, 0, 8, 8))), 1.0, frames=3)
    assert [(s.start_ns, s.end_ns) for s in found.samples] == [(0, 3 * STEP)]


def test_no_tile_and_a_tile_past_the_end_give_no_sample() -> None:
    """With nothing on screen no frame is read, and no row says one was."""
    for tiles in (_tiles(), _tiles(("T0", (100 * STEP, 101 * STEP), (0, 0, 8, 8)))):
        crops, found = _read(tiles, 5.0)
        assert crops == [] and found.samples == []


def test_frames_are_scaled_so_that_the_widest_tile_has_the_asked_width() -> None:
    """A 16-pixel tile read at 8 halves the frame; a narrower one beside it keeps the same scale; none is enlarged."""
    tiles = _tiles(("T0", (0, STEP), (0, 0, 16, 16)), ("T1", (0, STEP), (0, 0, 8, 8)))
    crops, found = _read(tiles, AVI_FPS, width=8)
    assert [shape for _, _, shape in crops] == [(8, 8, 3), (4, 4, 3)] and found.scale == 0.5
    assert _read(tiles, AVI_FPS, width=640)[1].scale == 1.0
