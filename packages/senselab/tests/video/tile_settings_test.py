"""The settings of the tasks on tiles, as `describe` shows them: a description and the packaged value of each."""

from typing import Any

import pytest
import senselab.video.tasks.body_pose.mediapipe_backend
import senselab.video.tasks.body_pose.movenet_backend
import senselab.video.tasks.body_pose.rtmw_backend
import senselab.video.tasks.face_boxes.mediapipe_backend
import senselab.video.tasks.face_boxes.metrika_backend
import senselab.video.tasks.face_boxes.retinaface_backend
import senselab.video.tasks.face_boxes.yunet_backend
import senselab.video.tasks.face_embeddings.sface_backend
import senselab.video.tasks.face_landmarks.mediapipe_backend
import senselab.video.tasks.facial_affect.emotieff_backend
import senselab.video.tasks.facial_affect.pyfeat_backend
import senselab.video.tasks.tiles.opencv_backend
import senselab.video.tasks.track_people.transformers_backend  # noqa: F401 - these declare the backends
from senselab_core.kernel.declare import REGISTRY, BackendSpec


@pytest.mark.logic
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(b, id=f"{b.task}/{b.name}")
        for task in (
            "tiles",
            "body_pose",
            "face_landmarks",
            "facial_affect",
            "face_boxes",
            "face_embeddings",
            "track_people",
        )
        for b in REGISTRY.backends(f"video.{task}")
    ],
)
def test_each_setting_says_what_it_does_and_what_it_is_unless_given(backend: BackendSpec) -> None:
    """The schema of a backend's params has both for every member, those of a nested group too."""
    schema = backend.params.model_json_schema()
    packaged = backend.params().model_dump(mode="json")["settings"]

    def check(group: str, held: dict[str, Any]) -> None:
        members = schema["$defs"][group]["properties"]
        assert members.keys() == held.keys()
        for key, shown in members.items():
            assert shown["default"] == held[key], key
            assert shown["description"].endswith("."), key
            if "$ref" in shown:
                check(shown["$ref"].rpartition("/")[2], held[key])

    check(schema["properties"]["settings"]["$ref"].rpartition("/")[2], packaged)
