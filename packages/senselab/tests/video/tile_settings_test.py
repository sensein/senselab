"""The settings of the tasks on tiles, as `describe` shows them: a description and the packaged value of each."""

from typing import Any

import pytest
import senselab.video.tasks.face_boxes.yunet_backend
import senselab.video.tasks.face_embeddings.sface_backend
import senselab.video.tasks.face_landmarks.mediapipe_backend
import senselab.video.tasks.facial_affect.pyfeat_backend
import senselab.video.tasks.tiles.opencv_backend  # noqa: F401 - these declare the backends
from senselab_core.kernel.declare import REGISTRY


@pytest.mark.logic
@pytest.mark.parametrize(
    "task", ["video.tiles", "video.face_landmarks", "video.facial_affect", "video.face_boxes", "video.face_embeddings"]
)
def test_each_setting_says_what_it_does_and_what_it_is_unless_given(task: str) -> None:
    """The schema of a backend's params has both for every member, those of a nested group too."""
    [backend] = REGISTRY.backends(task)
    schema = backend.params.model_json_schema()
    packaged = backend.params().model_dump(mode="json")["settings"]

    def check(name: str, held: dict[str, Any]) -> None:
        members = schema["$defs"][name]["properties"]
        assert members.keys() == held.keys()
        for key, shown in members.items():
            assert shown["default"] == held[key], key
            assert shown["description"].endswith("."), key
            if "$ref" in shown:
                check(shown["$ref"].rpartition("/")[2], held[key])

    check(schema["properties"]["settings"]["$ref"].rpartition("/")[2], packaged)
