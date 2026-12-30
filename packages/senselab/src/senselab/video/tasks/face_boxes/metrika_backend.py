"""Backend `metrika` of `video.face_boxes`: Metrika's FaceDetector Medium, in an isolated env."""

from importlib import resources

from pydantic import ConfigDict, Field

from senselab.device_memory import stated_bytes
from senselab.video.tasks.face_boxes.metrika import MODEL_ID, WORKER_MODULE
from senselab.video.tasks.face_boxes.settings import BoxesParams, BoxesSettings, packaged_settings
from senselab.video.tasks.face_boxes.torch_backend import torch_backend
from senselab.video.tasks.packaged import packaged_defaults

MEMORY_FILE = "data/device_memory/face_boxes_metrika.yaml"


_FILE = resources.files("senselab").joinpath("video", "data", "face_boxes_metrika.yaml")
SETTINGS_SOURCE = "video/data/face_boxes_metrika.yaml"
"""The packaged file's path under `senselab`, as the declaration's `data_sources` names it."""


class MetrikaBoxesSettings(BoxesSettings):
    """The settings of `metrika`."""

    file = _FILE
    tag = "face-boxes-metrika-settings@1.0"
    model_config = ConfigDict(json_schema_extra=packaged_defaults(_FILE))


class MetrikaBoxesParams(BoxesParams):
    """Backend params of `metrika`: `settings`, the packaged ones unless given."""

    settings: MetrikaBoxesSettings = Field(default_factory=lambda: packaged_settings(MetrikaBoxesSettings))


@torch_backend(
    WORKER_MODULE,
    SETTINGS_SOURCE,
    MEMORY_FILE,
    name="metrika",
    params=MetrikaBoxesParams,
    models=(MODEL_ID,),
    device_memory_bytes=stated_bytes(resources.files("senselab").joinpath(MEMORY_FILE)),
)
class MetrikaBoxes:
    """Metrika's FaceDetector Medium on each tile, on a GPU or the CPU: a box and a score for each face, no points."""
