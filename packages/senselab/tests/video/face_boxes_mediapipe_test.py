"""Backend `mediapipe` of `video.face_boxes`: faces found in a tile whole and in its parts, each once."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy
import pytest
import senselab.video.tasks.face_boxes.mediapipe_backend  # noqa: F401 - declares the backend
from senselab._api.information.other import ABOUT
from senselab.multimodal.frames import StubFrames
from senselab.video.tasks.face_boxes import mediapipe as worker
from senselab.video.tasks.face_boxes import yunet
from senselab.video.tasks.face_boxes.mediapipe_backend import MediapipeBoxesParams
from senselab.video.tasks.face_boxes.settings import packaged_settings
from senselab.video.tasks.face_embeddings.sface import Face
from senselab.video.tile_rows import BOX, rows_wire
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video

import senselab as sl

logic = pytest.mark.logic
SETTINGS = packaged_settings().model_dump(mode="json")
STEP = 1_000_000_000 // AVI_FPS
WHOLE = (100, 200)
"""The height and width of the tile that the made detector looks at."""


class _Detector:
    """Finds what `find` gives for the brightest pixel's place, in the picture it is given."""

    def __init__(self, find: Callable[[numpy.ndarray], list[Face]]) -> None:
        self.find = find
        self.sizes: list[tuple[int, int]] = []

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:  # noqa: ARG002 - a Detector
        self.sizes.append((pixels.shape[0], pixels.shape[1]))
        return self.find(pixels)


def _face(x: float, y: float, width: float, height: float, score: float) -> Face:
    """A face with its six points in the middle of its box."""
    return Face(numpy.array([x, y, width, height, *[x + width / 2, y + height / 2] * 6]), score)


def _tile(*places: tuple[int, int]) -> numpy.ndarray:
    """A black tile with a white pixel at each `(x, y)`."""
    pixels = numpy.zeros((*WHOLE, 3), dtype=numpy.uint8)
    for x, y in places:
        pixels[y, x] = 255
    return pixels


def _small(pixels: numpy.ndarray) -> list[Face]:
    """A face of 10 x 10 around each white pixel, in a part only: the tile as a whole is too large for it."""
    if pixels.shape[:2] == WHOLE:
        return []
    return [_face(x - 5, y - 5, 10, 10, 0.5 + x / 1000) for y, x in numpy.argwhere(pixels[..., 0]).tolist()]


@logic
def test_a_small_face_is_found_in_a_part_and_placed_in_the_tile() -> None:
    """One in a corner, and one in the middle that all four parts show: each is one face, with its points."""
    detector = _Detector(_small)
    faces = worker.find(detector, _tile((180, 90), (100, 50)), SETTINGS)
    assert detector.sizes == [WHOLE, *[(60, 120)] * 4]
    placed = sorted(face.placed.tolist() for face in faces)
    assert placed == [[95, 45, 10, 10, *[100, 50] * 6], [175, 85, 10, 10, *[180, 90] * 6]]


@logic
def test_a_piece_of_a_face_that_a_part_cuts_is_not_a_second_one() -> None:
    """Its box lies in the whole face's and overlaps it by little; the one with the better score stays."""

    def cut(pixels: numpy.ndarray) -> list[Face]:
        if pixels.shape[:2] == WHOLE:
            return [_face(60, 10, 80, 80, 0.9)]
        return [_face(90, 20, 28, 38, 0.6)] if pixels[0, 0].any() else []

    [face] = worker.find(_Detector(cut), _tile((0, 0)), SETTINGS)
    assert face.score == 0.9
    assert len(worker.find(_Detector(cut), _tile((0, 0)), {**SETTINGS, "face_share": 1.0})) == 2


@logic
def test_two_people_side_by_side_stay_two() -> None:
    """Boxes that touch, or share a tenth, are two faces."""
    pair = [_face(20, 20, 40, 40, 0.8), _face(56, 20, 40, 40, 0.7)]
    faces = worker.find(_Detector(lambda p: pair if p.shape[:2] == WHOLE else []), _tile(), SETTINGS)
    assert [face.score for face in faces] == [0.8, 0.7]


@logic
def test_one_part_is_the_tile_alone() -> None:
    """`parts` 1 looks once; three parts of 0.4 cover the tile from edge to edge."""
    detector = _Detector(lambda _: [])
    worker.find(detector, _tile(), {**SETTINGS, "parts": 1})
    assert detector.sizes == [WHOLE]
    spans = {(d.start, d.stop) for d, _ in worker.windows(WHOLE, {"parts": 3, "part_share": 0.4})}
    assert spans == {(None, None), (0, 40), (30, 70), (60, 100)}


@logic
def test_parts_that_leave_a_gap_are_refused() -> None:
    """Two parts of 0.4 would never look at the middle of the tile."""
    with pytest.raises(ValueError, match=r"2 parts of 0\.4 of a tile leave gaps"):
        MediapipeBoxesParams(settings=packaged_settings().model_copy(update={"part_share": 0.4}))
    MediapipeBoxesParams(settings=packaged_settings().model_copy(update={"part_share": 0.4, "parts": 1}))


@logic
def test_the_rows_are_in_the_video_and_have_the_points_of_this_detector() -> None:
    """The mouth's middle and the ears, not the corners of the mouth; a tile without a face is one row."""
    video = wire_form(synth_video(scratch_directory() / "face-boxes-parts.avi", frames=4, seed=2))
    spans, boxes = [(0, 2 * STEP)], [(8, 4, 8, 8)]
    tiles = rows_wire(["T0"], spans, dict.fromkeys(BOX, "px"), boxes, video["anchor"]["clock_id"], STEP)
    found = [[_face(1, 2, 3, 4, 0.75)], []]
    state = yunet.State(_Detector(lambda _: found.pop(0)), StubFrames())
    params = {"fps": str(AVI_FPS), "backend_params": {"settings": {**SETTINGS, "parts": 1}}}
    [result] = worker.handle(state, [{"id": "one", "inputs": {"video": video, "tiles": tiles}}], params)
    faces = from_wire_form(result["outputs"]["faces"])
    assert isinstance(faces, Intervals) and faces.values is not None and list(faces.value_names) == list(worker.COLUMNS)
    assert {"mouth_x", "right_ear_x", "left_ear_y"} < set(worker.COLUMNS) and "mouth_left_x" not in worker.COLUMNS
    names = list(worker.COLUMNS)
    held = faces.values[
        :, [names.index(n) for n in ("n_faces", "face_score", "face_x", "face_y", "mouth_x", "mouth_y")]
    ]
    numpy.testing.assert_allclose(held, [[1, 0.75, 9, 6, 10.5, 8], [0, *[numpy.nan] * 5]])


@logic
def test_it_is_the_default_and_runs_without_a_permission(tmp_path: Path) -> None:
    """A call that names nothing plans this backend and its model, under the default license policy."""
    video = synth_video(tmp_path / "one.avi", frames=2)
    whole = Intervals(start_ns=[0], end_ns=[STEP], label=["camera"], clock_id=video.anchor.clock_id, time_step_ns=1)
    records = sl.Dataset.from_mapping({"a": {"video": video}})
    planned = sl.plan(sl.video.FaceBoxes(), records, inputs={"tiles": whole}, config=sl.RunConfig())
    [node] = planned.placement.nodes.values()
    assert node.backend == "mediapipe"


@logic
def test_the_page_states_the_packaged_values() -> None:
    """The parts and scores in the page's text are the settings'."""
    about = ABOUT["video.face_boxes"]
    assert f"{SETTINGS['parts']} x {SETTINGS['parts']} overlapping" in about.backends["mediapipe"]


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith("mediapipe")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The backend satisfies the generated contract."""
    case()
