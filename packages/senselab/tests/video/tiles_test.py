"""`video.tiles` and its backend `opencv`: the tiles of synthetic calls, the layout runs, and the declaration."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gallery_fixture as gallery
import numpy
import pytest
from senselab.multimodal.frames import timeline_of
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
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault
from shown_fixture import Shown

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
    assert ours == [[*t[:6], t[6]] for t in GOLDEN["tiles"][name]]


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
def test_a_tile_within_the_tolerance_of_the_largest_is_grown_about_its_center() -> None:
    """A letterboxed tile takes its neighbor's size; one much smaller, a thumbnail, keeps its own."""
    assert gutters.equalized([(2, 90, 316, 178), (322, 98, 316, 162)], (640, 360), 0.1)[1] == (322, 90, 316, 178)
    assert gutters.equalized([(2, 90, 316, 178), (322, 98, 100, 60)], (640, 360), 0.1)[1] == (322, 98, 100, 60)


NARROWER: dict[str, list[Rect]] = {
    "right": [(0, 182, 636, 356), (680, 182, 600, 356)],
    "left": [(0, 182, 600, 356), (644, 182, 636, 356)],
    "lower": [(300, 0, 636, 356), (300, 390, 636, 330)],
    "all sides": [(0, 182, 636, 356), (680, 197, 580, 326)],
}
"""Lit areas of calls of 1280 x 720 in which one tile is darker at a side, or at all of them, than the other."""


@logic
@pytest.mark.parametrize("name", sorted(NARROWER))
def test_a_tile_grown_to_its_neighbor_stays_in_the_frame(name: str) -> None:
    """A tile whose content is dark at one side has its neighbor's size again, and no part of it past an edge.

    Every frame shows it, so its confidence is 1 and every arrangement is the reference.
    """
    lit = NARROWER[name]
    images = []
    for seed in range(gallery.FRAMES):
        noise = numpy.random.default_rng(seed)
        image = numpy.full((720, 1280), gallery.CANVAS, dtype=numpy.uint8)
        for x, y, w, h in lit:
            image[y : y + h, x : x + w] = numpy.clip(noise.normal(130, 30, (h, w)), 0, 255)
        images.append(image)
    small = [i.reshape(360, 2, 640, 2).mean(axis=(1, 3)).astype(numpy.uint8) for i in images]
    tiles, seen = opencv.tiles_of(small, images, (1280, 720), SETTINGS, opencv.no_faces)
    assert [t.confidence for t in tiles] == [1, 1]
    assert all(gutters.kind_of(rects, [t.rect for t in tiles], SETTINGS["match_iou"]) == "reference" for rects in seen)
    size = tuple(max(r[side] for r in lit) for side in (2, 3))
    assert [t.rect[2:] for t in tiles] == [size, size]
    for tile, (x, y, w, h) in zip(tiles, lit, strict=True):
        left, top, width, height = tile.rect
        assert 0 <= left <= x and x + w <= left + width <= 1280 and 0 <= top <= y and y + h <= top + height <= 720


@logic
@pytest.mark.parametrize("source", [(960, 540), (854, 2006), (640, 360)])
def test_a_rectangle_in_the_pixels_of_another_size_stays_in_the_frame(source: tuple[int, int]) -> None:
    """Rounding the corner and the side does not add up to a pixel past the edge, and each side has its own scale."""
    width, height = source
    for target in ((1280, 720), (427, 1003)):
        for x in range(0, width, 7):
            for y in (0, 1, 3, height // 3):
                a, b, w, h = gutters.rescaled((x, y, width - x, height - y), source, target)
                assert (a, b) == (round(x * target[0] / width), round(y * target[1] / height))
                assert target[0] - 1 <= a + w <= target[0] and target[1] - 1 <= b + h <= target[1]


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
def test_a_seam_ends_the_first_tile_and_starts_the_next_past_its_dark_columns() -> None:
    """The dark columns beside a seam belong to neither tile: they lie between its left and its right."""
    noise = numpy.random.default_rng(0)
    images = []
    for _ in range(5):
        image = numpy.clip(noise.normal(130, 20, (60, 200)), 60, 255)
        image[:, 97:103] = gallery.CANVAS
        images.append(image.astype(numpy.uint8))
    seam = splits.find_seam(images, (0, 0, 200, 60), (90, 110), SETTINGS)
    assert seam is not None and (seam.left, seam.right) == (97, 103)


FACES_APART: list[Rect] = [(60, 70, 40, 40), (300, 70, 40, 40)]
"""A face in each half of a rectangle 400 pixels wide and 150 high."""


@logic
@pytest.mark.parametrize("turned", [False, True])
def test_groups_of_faces_part_a_rectangle_away_from_the_frames_corner(turned: bool) -> None:
    """Side by side, and one above the other, the cells are in the frame's pixels, and one crossing face costs."""
    offset, rect = (30, 50), (30, 50, 400, 150)
    crossing: Rect = (180, 70, 40, 40)
    frames = [numpy.full((300, 500), 130, dtype=numpy.uint8)] * 10
    settings = {**SETTINGS, "split": {**SETTINGS["split"], "face_cell_aspects": [0.5, 2.0]}}
    faces = [[(x + offset[0], y + offset[1], w, h) for x, y, w, h in FACES_APART] for _ in frames]
    faces[0].append((crossing[0] + offset[0], crossing[1] + offset[1], *crossing[2:]))
    cells = [(30, 50, 200, 150), (230, 50, 200, 150)]
    if turned:
        frames, rect = [f.T for f in frames], (50, 30, 150, 400)
        faces = [[(y, x, h, w) for x, y, w, h in found] for found in faces]
        cells = [(y, x, h, w) for x, y, w, h in cells]
    few = {**settings["split"], "face_gap_widths": 1.0, "aspects": [9.0]}
    tiles = splits.split(frames, rect, {**settings, "split": few}, lambda *_: faces)
    assert [(t.rect, t.rule) for t in tiles] == [(c, "face_split") for c in cells]
    assert [t.confidence for t in tiles] == pytest.approx([20 / 21] * 2)


@logic
def test_the_cut_between_groups_of_faces_is_at_a_seam_when_there_is_one() -> None:
    """The first cell ends where the dark columns between the faces start, and the next starts where they end."""
    noise = numpy.random.default_rng(0)
    frames = []
    for _ in range(4):
        image = numpy.clip(noise.normal(130, 20, (150, 400)), 60, 255)
        image[:, 188:194] = gallery.CANVAS
        frames.append(image.astype(numpy.uint8))
    settings = {**SETTINGS, "split": {**SETTINGS["split"], "aspects": [9.0]}}
    tiles = splits.split(frames, (0, 0, 400, 150), settings, lambda *_: [FACES_APART for _ in frames])
    assert [t.rect for t in tiles] == [(0, 0, 188, 150), (194, 0, 206, 150)]


@logic
def test_a_face_across_the_line_of_a_grid_lowers_its_confidence() -> None:
    """Two cells with a face in every frame, and one of 21 faces on the line between them."""
    frames = [numpy.full((180, 640), 130, dtype=numpy.uint8)] * 10
    faces: list[list[Rect]] = [[(140, 70, 40, 40), (460, 70, 40, 40)] for _ in frames]
    faces[0].append((305, 70, 40, 40))
    tiles = splits.split(frames, (0, 0, 640, 180), SETTINGS, lambda *_: faces)
    assert [(t.rect, t.rule) for t in tiles] == [((x, 0, 320, 180), "aspect_split") for x in (0, 320)]
    assert [t.confidence for t in tiles] == pytest.approx([20 / 21] * 2)


@logic
def test_the_name_label_is_at_the_bottom_left_of_its_tile() -> None:
    """Inside the border the label starts at the left edge and ends at the lowest row."""
    settings = {
        **SETTINGS, "border_inset_fraction": 0.1, "label_width_fraction": 0.25, "label_height_fraction": 0.2,
    }  # fmt: skip
    box, label = gutters.inside_border((100, 200, 420, 100), settings)
    assert box == (110, 210, 400, 80) and label == (0, 64, 100, 16)


@logic
def test_faces_are_found_in_the_pixels_of_the_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A face in a scaled part of the frame is given where it is; the detector is the companion's file, checked."""
    read: list[str] = []

    class Cascade:
        def __init__(self, path: str) -> None:
            read.append(path)
            self.shapes: list[tuple[int, ...]] = []

        def empty(self) -> bool:
            return False

        def detectMultiScale(self, image: numpy.ndarray, **_: Any) -> list[Rect]:  # noqa: ANN401, N802
            self.shapes.append(image.shape)
            return [(10, 20, 30, 40)]

    package = tmp_path / "cv2"
    package.mkdir()
    (package / "w.xml").write_bytes(b"cascade")
    fake = SimpleNamespace(
        __spec__=SimpleNamespace(submodule_search_locations=[str(package)]),
        CascadeClassifier=Cascade,
        INTER_AREA=0,
        resize=lambda image, size, interpolation: numpy.zeros(size[::-1], image.dtype),  # noqa: ARG005
    )
    monkeypatch.setitem(sys.modules, "cv2", fake)
    pinned = {"source": "package", "id": "opencv==0/cv2/w.xml", "identity": hashlib.sha256(b"cascade").hexdigest()}
    for companions, says in (
        ({}, "opencv loads its faces from the pinned companion"),
        ({opencv.FACES: pinned | {"identity": "0" * 64}}, "w.xml has sha256"),
    ):
        with pytest.raises(ValueError, match=says):
            opencv.load({"device": "cpu", "companions": companions})
    assert read == []
    held = opencv.load({"device": "cpu", "companions": {opencv.FACES: pinned}}).faces
    assert held is not None and read == [str(package / "w.xml")]
    frames = [numpy.zeros((300, 500), numpy.uint8)]
    found = held.finder({**SETTINGS["split"], "face_width": 100})(frames, (50, 60, 200, 120))
    assert found == [[(70, 100, 60, 80)]]


@logic
def test_frames_are_scaled_by_their_width_whichever_side_is_longer() -> None:
    """An upright and a lying frame are both read `analysis_width` across."""
    for shape in ((32, 64), (64, 32)):
        reader = Shown([numpy.zeros((*shape, 3), numpy.uint8)] * 4)
        video = _item("a", 4)["inputs"]["video"]
        state = opencv.State(reader, None)
        read = opencv._read(state, video, reader.timeline(video), numpy.array([1]), 16)
        assert [f.shape for f in read] == [(16 * shape[0] // shape[1], 16)]


@logic
def test_a_call_whose_frames_change_size_is_read_at_one() -> None:
    """The sampled frames are as large as the first, so that a tile has one place in all of them."""
    reader = Shown([numpy.zeros((h, w, 3), numpy.uint8) for h, w in ((36, 64), (18, 32), (72, 128))])
    video = _item("a", 3)["inputs"]["video"]
    read = opencv._read(opencv.State(reader, None), video, reader.timeline(video), numpy.arange(3), 640)
    assert [f.shape for f in read] == [(36, 64)] * 3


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
