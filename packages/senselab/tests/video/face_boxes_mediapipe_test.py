"""Backend `mediapipe` of `video.face_boxes`: its rows, its page, and its contract."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy
import pytest
import senselab.video.tasks.face_boxes.mediapipe_backend  # noqa: F401 - declares the backend
from senselab._api.information.other import ABOUT
from senselab.multimodal.frames import StubFrames
from senselab.video.found_faces import Face, State
from senselab.video.tasks.face_boxes import mediapipe as worker
from senselab.video.tasks.face_boxes.mediapipe_backend import MediapipeBoxesSettings
from senselab.video.tasks.face_boxes.settings import packaged_settings
from senselab.video.tile_rows import BOX, rows_wire
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video

logic = pytest.mark.logic
SETTINGS = packaged_settings(MediapipeBoxesSettings).model_dump(mode="json")
STEP = 1_000_000_000 // AVI_FPS


class _Detector:
    """Finds what `find` gives for the picture it is given."""

    def __init__(self, find: Callable[[numpy.ndarray], list[Face]]) -> None:
        self.find = find

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:  # noqa: ARG002 - a Detector
        return self.find(pixels)


def _face(x: float, y: float, width: float, height: float, score: float) -> Face:
    """A face with its six points in the middle of its box."""
    return Face(numpy.array([x, y, width, height, *[x + width / 2, y + height / 2] * 6]), score)


@logic
def test_the_rows_are_in_the_video_and_have_the_points_of_this_detector() -> None:
    """The mouth's middle and the ears, not the corners of the mouth; a tile without a face is one row."""
    video = wire_form(synth_video(scratch_directory() / "face-boxes-parts.avi", frames=4, seed=2))
    spans, boxes = [(0, 2 * STEP)], [(8, 4, 8, 8)]
    tiles = rows_wire(["T0"], spans, dict.fromkeys(BOX, "px"), boxes, video["anchor"]["clock_id"], STEP)
    found = [[_face(1, 2, 3, 4, 0.75)], []]
    state = State(_Detector(lambda _: found.pop(0)), StubFrames())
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
