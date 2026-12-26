"""`video.tiles` and its backend `opencv`: the tiles of synthetic calls, the layout runs, and the declaration."""

import json
from pathlib import Path
from typing import Any

import gallery_fixture as gallery
import numpy
import pytest
from senselab.multimodal.frames import PyAvFrames, timeline_of
from senselab.video.tasks.tiles import (
    gutters,
    opencv,
    opencv_backend,  # noqa: F401 - declares the backend
    splits,
)
from senselab.video.tasks.tiles.api import Tiles  # noqa: F401 - declares the task
from senselab.video.tasks.tiles.settings import TilesSettings, packaged_settings
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault

logic = pytest.mark.logic
TASK = "video.tiles"
LOCK_RECORDS = packaged_lock_records("senselab")
GOLDEN = json.loads((Path(__file__).parent / "data" / "tiles_1x.json").read_text())
SETTINGS = packaged_settings().model_dump(mode="json")
SIZE = (gallery.WIDTH, gallery.HEIGHT)
Rect = tuple[int, int, int, int]
PAIR: list[Rect] = [(10, 270, 940, 530), (970, 270, 940, 530)]


def _found(name: str) -> tuple[list[splits.Tile], list[list[Rect]]]:
    small, full = gallery.frames(name)
    return opencv.tiles_of(small, full, SIZE, SETTINGS, gallery.finder(name))


@logic
@pytest.mark.parametrize("name", sorted(gallery.CASES))
def test_the_tiles_of_a_synthetic_call_are_those_1x_finds(name: str) -> None:
    """Box, label height, rule and confidence are 1.x's, for each way a tile is found."""
    tiles, _ = _found(name)
    rows = opencv.tile_values(tiles, SETTINGS)
    columns = list(opencv.TILE_COLUMNS)
    at = [columns.index(c) for c in ("x", "y", "width", "height", "label_height", "confidence")]
    ours = [[*(row[i] for i in at[:5]), tile.rule, row[at[5]]] for row, tile in zip(rows, tiles, strict=True)]
    assert ours == [[*t[:6], pytest.approx(t[6])] for t in GOLDEN["tiles"][name]]


@logic
def test_no_tile_is_the_whole_frame_with_no_confidence_and_no_label() -> None:
    """A dark video has one tile, the frame, found by no rule: `whole_frame`, confidence 0, and no label to blank."""
    dark = [numpy.zeros((90, 160), dtype=numpy.uint8)] * 3
    tiles, seen = opencv.tiles_of(dark, dark, (160, 90), SETTINGS, opencv.no_faces)
    [row] = opencv.tile_values(tiles, SETTINGS)
    assert row == [0, 0, 160, 90, 0, 0, 0, 0, 0, 0, 0, 0, 1] and seen == [[], [], []]


@logic
def test_a_strip_narrower_than_the_smallest_tile_is_none() -> None:
    """A lit strip under the least share of the frame is dropped, the tile beside it kept."""
    frame = numpy.full((360, 640), gallery.CANVAS, dtype=numpy.uint8)
    frame[40:320, 0:600] = frame[40:320, 620:630] = 150
    assert gutters.frame_layout(frame, SETTINGS) == [(0, 40, 600, 280)]


@logic
def test_a_tile_within_the_tolerance_of_the_largest_is_grown_about_its_centre() -> None:
    """A letterboxed tile takes its neighbour's size; one much smaller, a thumbnail, keeps its own."""
    assert gutters.equalized([(2, 90, 316, 178), (322, 98, 316, 162)], 0.1)[1] == (322, 90, 316, 178)
    assert gutters.equalized([(2, 90, 316, 178), (322, 98, 100, 60)], 0.1)[1] == (322, 98, 100, 60)


@logic
def test_an_edge_that_moves_between_frames_is_no_seam() -> None:
    """The median over frames keeps a boundary that stays and drops one that is elsewhere in each frame."""
    rng = numpy.random.default_rng(0)

    def shot(edge: int) -> numpy.ndarray:
        image = rng.normal(100, 5, (60, 200))
        image[:, edge:] += 60
        return image.astype(numpy.uint8)

    region = (0, 0, 200, 60)
    still = splits.find_seam([shot(100)] * 5, region, (90, 110), SETTINGS)
    moving = splits.find_seam([shot(e) for e in (92, 96, 100, 104, 108)], region, (90, 110), SETTINGS)
    assert still is not None and (still.left, still.right) == (100, 100) and still.confidence == 1
    assert moving is None


@logic
def test_layout_runs_cover_the_video_and_name_a_screen_share_and_a_camera_off() -> None:
    """Runs tile the video from 0 to its end, each starting at the sample that first shows it."""
    share: list[Rect] = [(0, 0, 1500, 1080), (1520, 0, 400, 225)]
    seen = [PAIR, PAIR, share, share, PAIR[:1], PAIR]
    labels, spans, rows = opencv.layout_rows(seen, PAIR, [5, 10, 20, 30, 40, 50], 60, 0.9)
    assert labels == ["reference", "different", "subset", "reference"]
    assert spans == [(0, 20), (20, 40), (40, 50), (50, 60)]
    assert rows == [[2, 2], [2, 2], [1, 1], [2, 1]]


@logic
def test_two_different_layouts_in_a_row_are_two_runs() -> None:
    """A change between two layouts that are both `different` starts a run."""
    other: list[list[Rect]] = [[(0, 0, 1920, 1080)], [(0, 0, 900, 1080)]]
    labels, spans, _ = opencv.layout_rows([PAIR, *other], PAIR, [0, 10, 20], 30, 0.9)
    assert labels == ["reference", "different", "different"] and spans == [(0, 10), (10, 20), (20, 30)]


@logic
def test_samples_are_distinct_frames_spread_over_the_video() -> None:
    """More instants than frames give each frame once; the margin leaves out the ends."""
    line = timeline_of([i * 10 for i in range(100)], None)
    assert opencv.sampled(line, 3, 0.1).tolist() == [10, 50, 90]
    assert opencv.sampled(line, 1000, 0.0).tolist() == list(range(100))


def _run(items: list[dict[str, Any]], fault: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    state = opencv.load({"stub": True, "device": "cpu"})
    params = {"backend_params": {"settings": SETTINGS}, **({FAULT_KEY: fault} if fault else {})}
    return opencv.handle(state, items, params)


def _item(name: str, frames: int = AVI_FPS) -> dict[str, Any]:
    video = synth_video(scratch_directory() / f"tiles-{name}-{frames}.avi", frames=frames)
    return {"id": name, "inputs": {"video": wire_form(video)}}


@logic
def test_the_outputs_are_rows_on_the_videos_clock_over_all_of_it() -> None:
    """`tiles` and `layout` are `Intervals` on the video's clock with the declared columns, spanning the video."""
    item = _item("a")
    [result] = _run([item])
    tiles, layout = (from_wire_form(result["outputs"][k]) for k in ("tiles", "layout"))
    assert isinstance(tiles, Intervals) and isinstance(layout, Intervals)
    clock = item["inputs"]["video"]["anchor"]["clock_id"]
    assert (tiles.clock_id, layout.clock_id) == (clock, clock)
    assert dict(zip(tiles.value_names, tiles.value_units, strict=True)) == opencv.TILE_COLUMNS
    assert tiles.label.tolist() == ["T0"] and layout.value_names == ("n_tiles", "samples")
    second = 1_000_000_000
    assert (tiles.start_ns.tolist(), tiles.end_ns.tolist()) == ([0], [second])
    assert layout.start_ns[0] == 0 and layout.end_ns[-1] == second


@logic
def test_a_bad_item_faults_alone(tmp_path: Path) -> None:
    """A truncated file and an injected failure are their own items' faults; the others have outputs."""
    path = tmp_path / "bad.avi"
    video = synth_video(path, frames=5)
    path.write_bytes(path.read_bytes()[:-40])
    bad = {"id": "bad", "inputs": {"video": wire_form(video)}}
    results = _run([_item("a"), bad, _item("b")], {"fail_items": ["b"]})
    assert "outputs" in results[0]
    assert isinstance(results[1]["error"], ContentFault) and isinstance(results[2]["error"], ContentFault)


@logic
def test_a_model_is_refused() -> None:
    """The backend loads no model."""
    with pytest.raises(ValueError, match="no model"):
        opencv.load({"stub": True, "model": {"source": "hf", "id": "a/b", "identity": "0" * 40}})


@logic
def test_the_settings_refuse_what_no_layout_can_have() -> None:
    """An unknown key, a reversed range of cell aspects and a share over 1 are refused."""
    for change in (
        {"gutter_fraction": 1.5},
        {"unknown": 1},
        {"split": {**SETTINGS["split"], "face_cell_aspects": [2, 1]}},
    ):
        with pytest.raises(ValueError, match="validation error"):
            TilesSettings.model_validate({**SETTINGS, **change})


@logic
def test_the_task_and_backend_are_declared() -> None:
    """`video.tiles` maps a `Video` to two `Intervals`; `opencv` runs it on the CPU in its own env, clips included."""
    spec = REGISTRY.spec(TASK)
    assert dict(spec.inputs) == {"video": "Video"} and dict(spec.outputs) == {
        "tiles": "Intervals",
        "layout": "Intervals",
    }
    [backend] = REGISTRY.backends(TASK)
    assert (backend.name, backend.env.name, backend.devices, backend.models) == ("opencv", "opencv", ("cpu",), ())
    assert backend.reads_clips and backend.batch_invariant


@logic
def test_an_encoded_call_gives_its_tiles_and_the_screen_share(tmp_path: Path) -> None:
    """Through a codec and PyAV: two tiles inside the drawn ones, and another layout while a screen is shared."""
    pytest.importorskip("av")
    pair = gallery.CASES["gallery-pair"]
    shared = gallery.Case([(0, 0, 1920, 1080)], (130,))
    images = [gallery.frame(shared if 10 <= i < 15 else pair, i)[::2, ::2] for i in range(20)]
    video = video_io.open_video(gallery.write_video(tmp_path / "call.mp4", images, 10))
    state = opencv.State(PyAvFrames(), None)
    params = {"backend_params": {"settings": SETTINGS}}
    [result] = opencv.handle(state, [{"id": "a", "inputs": {"video": wire_form(video)}}], params)
    assert "outputs" in result, result.get("error")
    tiles, layout = (from_wire_form(result["outputs"][k]) for k in ("tiles", "layout"))
    assert isinstance(tiles, Intervals) and isinstance(layout, Intervals) and tiles.values is not None
    for row, (x, y, w, h) in zip(tiles.values, pair.rects, strict=True):
        assert numpy.allclose(row[:4], [x / 2, y / 2, w / 2, h / 2], atol=10)
    assert layout.label.tolist() == ["reference", "different", "reference"]
    assert layout.start_ns.tolist() == [0, 1_000_000_000, 1_500_000_000]


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=n)
        for n, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if n.startswith(("video.tiles", "opencv"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a contract case
    """The generated contract cases of the task and its backend."""
    case()
