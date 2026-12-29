"""`video.frame_metrics` and its backend `pyav`: the measures against 1.x, tiles, and the stub worker."""

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy
import pytest
from scene_fixture import TILES, images
from senselab.multimodal import frames
from senselab.video.tasks.frame_metrics import pyav as worker
from senselab.video.tasks.frame_metrics.api import FrameMetricsParams
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, AVI_HEIGHT, AVI_WIDTH, scratch_directory, synth_video
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
GOLDEN = json.loads((Path(__file__).parent / "data" / "scene_1x.json").read_text())
STEP = 1_000_000_000 // AVI_FPS
NAMES_1X = {
    "brightness": "brightness",
    "contrast": "contrast",
    "laplacian_variance": "blur",
    "colourfulness": "colourfulness",
    "near_black_fraction": "near_black_fraction",
    "bar_fraction": "bar_fraction",
    "near_black_fraction_inside_bars": "camera_off_fraction",
}
"""Each column's name in 1.x (`camera_off_fraction` as 1.x gives it without tiles)."""
COLUMNS = [name for name, _ in worker.COLUMNS]


def _params(**given: Any) -> dict[str, Any]:  # noqa: ANN401
    return FrameMetricsParams.model_validate(given).model_dump(mode="json")


@pytest.mark.usecase
@pytest.mark.parametrize("name", sorted(images()))
def test_the_measures_are_those_of_1x(name: str) -> None:
    """Every measure is 1.x's to float32 rounding; a frame smaller than a block has no near-black area, not 0."""
    assert list(NAMES_1X) == COLUMNS
    image, old = images()[name], GOLDEN["metrics"][name]
    for column, found in zip(COLUMNS, worker.measures(image, _params()), strict=True):
        if name == "small" and column.startswith("near_black"):
            assert math.isnan(found) and old[NAMES_1X[column]] == 0.0
        else:
            assert found == pytest.approx(old[NAMES_1X[column]], rel=1e-6, abs=1e-6), column


@pytest.mark.usecase
@pytest.mark.parametrize("name", ["pair", "dark"])
def test_the_camera_off_tiles_are_those_of_1x(name: str) -> None:
    """A dark tile with a name on it is camera-off, a live one is not."""
    luma = worker.luma_of(images()[name])
    off = [worker.tile_measures(luma, box, _params())[1] for box in TILES]
    assert off == [float(flag) for flag in GOLDEN["metrics"][name]["tiles"]]


@pytest.mark.logic
def test_a_dark_frame_with_a_centred_name_has_no_bars() -> None:
    """A full-frame camera-off card keeps its area: bars covering almost all of it are not removed."""
    card = numpy.full((360, 640, 3), 30, dtype=numpy.uint8)
    card[170:190, 260:380] = 230
    found = dict(zip(COLUMNS, worker.measures(card, _params()), strict=True))
    assert found["bar_fraction"] == 0.0 and found["near_black_fraction_inside_bars"] > 0.9


@pytest.mark.logic
def test_a_tile_smaller_than_a_block_is_not_measured() -> None:
    """A tile that holds no block is neither dark nor camera-off: both are missing."""
    assert numpy.isnan(worker.tile_measures(numpy.zeros((64, 64)), (0, 0, 8, 8), _params())).all()


@pytest.mark.logic
def test_tiles_are_boxes_of_the_source_and_scaled_to_the_reduced_frame() -> None:
    """A box in source pixels names the same part of the reduced frame; one past the frame is refused."""
    assert worker.scaled((640, 0, 640, 720), (1280, 720), (360, 640, 3)) == (320, 0, 320, 360)
    with pytest.raises(ContentFault, match="leaves the 1280x720"):
        worker.scaled((641, 0, 640, 720), (1280, 720), (360, 640, 3))


def _run(count: int, **given: Any) -> dict[str, Any]:  # noqa: ANN401
    video = synth_video(scratch_directory() / f"metrics-{count}.avi", frames=count)
    [result] = worker.handle(
        worker.load({"stub": True, "device": "cpu"}),
        [{"id": "a", "inputs": {"video": wire_form(video)}}],
        _params(**given),
    )
    return result


@pytest.mark.logic
def test_a_row_per_frame_taken_at_its_own_span() -> None:
    """At 5 fps of 25, frames 0, 5 and 10 are measured, each on its own span, as the frames themselves measure."""
    result = _run(12, fps="5")
    found, tiles = (from_wire_form(result["outputs"][port]) for port in ("measures", "tiles"))
    assert isinstance(found, Intervals) and found.values is not None
    assert found.start_ns.tolist() == [0, 5 * STEP, 10 * STEP]
    assert found.end_ns.tolist() == [STEP, 6 * STEP, 11 * STEP] and found.label.tolist() == [0, 1, 2]
    _, decoded = frames.StubFrames.read((scratch_directory() / "metrics-12.avi").read_bytes())
    assert found.values[1].tolist() == worker.measures(decoded[5][..., ::-1], _params())
    assert isinstance(tiles, Absent) and tiles.cause == "not-requested"


@pytest.mark.logic
def test_tiles_have_a_row_per_frame_and_tile() -> None:
    """Two tiles over three frames are six rows, labelled by the tile."""
    half = AVI_WIDTH // 2
    given = [[0, 0, AVI_WIDTH, AVI_HEIGHT], [half, 0, half, AVI_HEIGHT]]
    tiles = from_wire_form(_run(12, fps="5", tiles=given)["outputs"]["tiles"])
    assert isinstance(tiles, Intervals) and tiles.label.tolist() == [0, 1] * 3
    assert tiles.start_ns.tolist() == [0, 0, 5 * STEP, 5 * STEP, 10 * STEP, 10 * STEP]
    assert tiles.value_names == ("near_black_fraction", "camera_off")


@pytest.mark.logic
def test_a_rate_that_does_not_divide_the_frame_rate_is_taken_by_the_frames_times() -> None:
    """At 6 fps of 25 the first frame at or after each sixth of a second is measured, each once."""
    found = from_wire_form(_run(12, fps="6")["outputs"]["measures"])
    assert isinstance(found, Intervals) and found.start_ns.tolist() == [0, 5 * STEP, 9 * STEP]


@pytest.mark.logic
def test_an_uneven_video_is_measured_at_the_frames_own_times_and_a_gap_adds_no_row() -> None:
    """Frames after a gap keep their times, and the instants in the gap give nothing."""
    times = [t * 1_000_000 for t in (0, 40, 230, 500, 2070, 2110, 2300)]
    still = numpy.zeros((36, 64, 3), dtype=numpy.uint8)

    class Uneven(frames.StubFrames):
        def timeline(self, video: Any) -> frames.Timeline:  # noqa: ANN401, ARG002
            return frames.timeline_of(times, None)

        def visit(self, video: Any, see: frames.See, line: Any = None) -> frames.Timeline:  # noqa: ANN401, ARG002
            for index, t in enumerate(times):
                see(index, t, frames._Rgb(still), Fraction(0))  # noqa: SLF001 - the stub's decoded frame
            return self.timeline(video)

    video = {"anchor": {"clock_id": "v"}}
    [result] = worker.handle(Uneven(), [{"id": "a", "inputs": {"video": video}}], _params(fps="5"))
    assert result["outputs"]["measures"]["start_ns"].tolist() == [times[i] for i in (0, 2, 3, 4, 6)]
    [note] = result["notes"]
    assert note["counts"] == {"held_frames": 7, "late_frames": 0, "passed_over": 0, "covered_ns": 2_490_000_000}
    assert note["spans_ns"]["held_frames"] == [[600_000_000, 2_000_000_000]]


@pytest.mark.logic
def test_without_a_rate_every_frame_is_measured_and_the_time_covered_is_recorded() -> None:
    """No instant is asked for, so none is without a frame."""
    [note] = _run(12)["notes"]
    assert note["counts"] == {"held_frames": 0, "late_frames": 0, "passed_over": 0, "covered_ns": 12 * STEP}


@pytest.mark.logic
@pytest.mark.parametrize("box", [[-1, 0, 4, 4], [0, 0, 0, 4]])
def test_a_tile_with_no_area_is_refused(box: list[int]) -> None:
    """A box before the frame's corner or with no width is no tile."""
    with pytest.raises(ValueError, match="tile"):
        FrameMetricsParams.model_validate({"tiles": [box]})


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("video.frame_metrics::", "video.frame_metrics/pyav::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
