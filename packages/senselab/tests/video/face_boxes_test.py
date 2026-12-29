"""`video.face_boxes` and its backend `yunet`: how many faces each tile shows, and where."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
import senselab.video.tasks.face_boxes.yunet_backend  # noqa: F401 - declares the backend
from senselab._api.call import ApiError
from senselab.multimodal.frames import StubFrames
from senselab.video.found_faces import Face, State
from senselab.video.tasks.face_boxes import yunet as worker
from senselab.video.tasks.face_boxes.api import FaceBoxes
from senselab.video.tasks.face_embeddings.settings import packaged_settings
from senselab.video.tasks.face_embeddings.sface import COLUMNS
from senselab.video.tile_rows import BOX, rows_wire
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import packaged
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video

import senselab as sl

logic = pytest.mark.logic
TASK = "video.face_boxes"
SETTINGS = packaged_settings().model_dump(mode="json")
STEP = 1_000_000_000 // AVI_FPS
NAMES = list(COLUMNS)


class _Detector:
    """A detector that finds the given faces, tile by tile."""

    def __init__(self, *found: Sequence[Face]) -> None:
        self.found = list(found)

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:
        assert pixels.dtype == numpy.uint8 and settings == SETTINGS
        return list(self.found.pop(0))


def _face(x: float, y: float, width: float, height: float, score: float) -> Face:
    """A face with its points in the corner of its box."""
    return Face(numpy.array([x, y, width, height, *[x, y] * 5], dtype=numpy.float32), score)


@logic
def test_every_face_is_a_row_with_its_box_in_the_video() -> None:
    """In the detector's order, a box from the corner of its tile on; a tile without a face is one row."""
    video = wire_form(synth_video(scratch_directory() / "face-boxes.avi", frames=6, seed=2))
    spans, boxes = [(0, 2 * STEP), (2 * STEP, 3 * STEP)], [(8, 4, 8, 8), (0, 0, 8, 8)]
    tiles = rows_wire(["T0", "T1"], spans, dict.fromkeys(BOX, "px"), boxes, video["anchor"]["clock_id"], STEP)
    small, large = _face(1, 2, 3, 4, 0.5), _face(0, 1, 6, 7, 0.75)
    state = State(_Detector([small, large], [], [large]), StubFrames())
    params = {"fps": str(AVI_FPS), "backend_params": {"settings": SETTINGS}}
    [result] = worker.handle(state, [{"id": "one", "inputs": {"video": video, "tiles": tiles}}], params)
    faces = from_wire_form(result["outputs"]["faces"])
    assert isinstance(faces, Intervals) and list(faces.value_names) == NAMES and faces.values is not None
    held = faces.values[:, [NAMES.index(n) for n in ("n_faces", "face_score", *(f"face_{b}" for b in BOX))]]
    nothing = [0, *[numpy.nan] * 5]
    expected = [[2, 0.5, 9, 6, 3, 4], [2, 0.75, 8, 5, 6, 7], nothing, [1, 0.75, 0, 1, 6, 7]]
    numpy.testing.assert_allclose(held, expected)
    assert faces.label.tolist() == ["T0", "T0", "T0", "T1"]
    [note] = result["notes"]
    assert note["counts"] == {"held_frames": 0, "late_frames": 0, "passed_over": 0, "covered_ns": 3 * STEP}
    assert (faces.start_ns // STEP).tolist() == [0, 0, 1, 2]


@logic
def test_the_model_is_refused_until_its_terms_are_accepted(tmp_path: Path) -> None:
    """The refusal names it and the backend that runs without, and not the model of the embeddings."""
    video = synth_video(tmp_path / "one.avi", frames=2)
    whole = Intervals(start_ns=[0], end_ns=[STEP], label=["camera"], clock_id=video.anchor.clock_id, time_step_ns=1)
    [spec] = [b for b in REGISTRY.backends(TASK) if b.name == "yunet"]
    yunet = packaged().catalogue.backend_entry(spec)
    assert yunet is not None
    with sl.use(config=sl.RunConfig()), pytest.raises(ApiError) as refused:
        sl.video.face_boxes(video, whole, model=f"{yunet.id}@{yunet.revision}")
    assert refused.value.envelope.code == "license_refused"
    assert "Allowed for video.face_boxes: litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range (mediapipe)" in (
        str(refused.value)
    )
    assert 'accept={"opencv/face_detection_yunet"}' in str(refused.value).splitlines()[-1]


@logic
def test_the_task_states_the_packaged_rate() -> None:
    """The rate in the description is the settings'."""
    said = " ".join(str(FaceBoxes.__doc__).split())
    assert f"{SETTINGS['max_fps']:g} frames a second when none is given" in said


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith((TASK, "yunet"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()
