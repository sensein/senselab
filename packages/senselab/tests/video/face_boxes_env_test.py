"""`video.face_boxes` with `metrika` and `retinaface`, in their locked env with the pinned models, on one portrait."""

from collections.abc import Callable
from pathlib import Path

import numpy
import pytest
import senselab.video.tasks.face_boxes.mediapipe_backend
import senselab.video.tasks.face_boxes.metrika_backend
import senselab.video.tasks.face_boxes.retinaface_backend  # noqa: F401 - these declare the backends
from face_embeddings_env_test import FPS, SIDE, _columns, _inputs, draw, portrait  # noqa: F401 - fixtures
from facial_analysis_env_test import _params
from senselab.video.tasks.face_boxes.metrika_backend import MetrikaBoxesSettings
from senselab.video.tasks.face_boxes.retinaface_backend import RetinafaceBoxesSettings
from senselab.video.tasks.face_boxes.settings import packaged_settings
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.call import packaged
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.workers import RealWorkers
from senselab_worker.units import NS_PER_S

import senselab as sl

pytestmark = pytest.mark.model

TASK = "video.face_boxes"
HEIGHTS = (60, 120, 240, 400)
"""The heights in pixels of the face in each frame."""
SETTINGS = {"metrika": MetrikaBoxesSettings, "retinaface": RetinafaceBoxesSettings}


@pytest.mark.env
@pytest.mark.parametrize("backend", SETTINGS)
def test_one_face_is_found_once_at_each_height(
    backend: str,
    real_worker: RealWorkers,
    draw: Callable[..., Path],  # noqa: F811 - the fixture
) -> None:
    """Its box is about as high as the face drawn, and `retinaface`'s points lie in it, the person's right eye left."""
    path = draw((SIDE, SIDE), [f"{height}:{SIDE // 2}:{SIDE // 2}" for height in HEIGHTS])
    items = [{"id": i, "inputs": _inputs(path, len(HEIGHTS), [(0, 0, SIDE, SIDE)])} for i in ("a", "b")]
    given = {**_params(TASK), "fps": str(FPS)}
    given["backend_params"] = {"settings": packaged_settings(SETTINGS[backend]).model_dump(mode="json")}
    results = real_worker(TASK, backend).run(items, given)
    assert all("outputs" in r for r in results), [r.get("error") for r in results]
    faces, twin = (from_wire_form(r["outputs"]["faces"]) for r in results)
    assert isinstance(faces, Intervals) and isinstance(twin, Intervals)
    numpy.testing.assert_array_equal(faces.values, twin.values)
    held, frame = _columns(faces), faces.start_ns * FPS // NS_PER_S
    print(f"{backend}:", [(h, held["face_height"][frame == i].round(1).tolist()) for i, h in enumerate(HEIGHTS)])
    assert held["n_faces"].tolist() == [1] * len(HEIGHTS)
    assert ((held["face_height"] / HEIGHTS > 0.7) & (held["face_height"] / HEIGHTS < 1.4)).all()
    if backend == "retinaface":
        for name in ("nose", "mouth_left", "right_eye"):
            assert (held[f"{name}_x"] > held["face_x"]).all()
            assert (held[f"{name}_x"] < held["face_x"] + held["face_width"]).all()
        assert (held["right_eye_x"] < held["left_eye_x"]).all()


@pytest.mark.env
def test_a_stored_result_of_mediapipe_is_not_given_for_the_default(
    site_profile: Callable[..., ExecutionProfile],
    draw: Callable[..., Path],  # noqa: F811 - the fixture
    tmp_path: Path,
) -> None:
    """The same video and tiles, first with `mediapipe` by name: the default computes its own rows."""
    video = video_io.open_video(draw((SIDE, SIDE), [f"160:{SIDE // 2}:{SIDE // 2}"]))
    whole = Intervals(start_ns=[0], end_ns=[NS_PER_S], label=["camera"], clock_id=video.anchor.clock_id, time_step_ns=1)
    # Workers as processes of this job, so the new store needs no storage that other nodes see.
    profile = site_profile().model_copy(update={"substrate": ExecutionProfile.load().substrate})
    [old] = [e for e in packaged().catalogue.entries if "mediapipe" in e.backends and TASK in e.tasks]
    with sl.use(execution=profile, store=tmp_path / "store"):
        first = sl.video.face_boxes(video, whole, model=f"{old.id}@{old.revision}")
        default = sl.video.face_boxes(video, whole)
        again = sl.video.face_boxes(video, whole)
    found = [o.outputs["faces"] for o in (first, default)]
    assert all(isinstance(f, Intervals) for f in found)
    columns = [f.value_names for f in found if isinstance(f, Intervals)]
    assert "right_ear_x" in columns[0] and "right_ear_x" not in columns[1]
    assert default.reused is None and again.reused is not None
