"""Backend `retinaface` of `video.face_boxes`: RetinaFace with a ResNet-50, in the env of `metrika`."""

from importlib import resources

from pydantic import ConfigDict, Field

from senselab.device_memory import stated_bytes
from senselab.video.tasks.face_boxes.retinaface import MODEL_ID, WORKER_MODULE
from senselab.video.tasks.face_boxes.settings import BoxesParams, BoxesSettings, packaged_settings
from senselab.video.tasks.face_boxes.torch_backend import torch_backend
from senselab.video.tasks.packaged import packaged_defaults

MEMORY_FILE = "data/device_memory/face_boxes_retinaface.yaml"
NETWORK = "senselab.video.tasks.face_boxes.retinaface_net"
"""The module with the network, which needs torch to be imported."""


_FILE = resources.files("senselab").joinpath("video", "data", "face_boxes_retinaface.yaml")
SETTINGS_SOURCE = "video/data/face_boxes_retinaface.yaml"
"""The packaged file's path under `senselab`, as the declaration's `data_sources` names it."""


class RetinafaceBoxesSettings(BoxesSettings):
    """The settings of `retinaface`."""

    file = _FILE
    tag = "face-boxes-retinaface-settings@1.0"
    model_config = ConfigDict(json_schema_extra=packaged_defaults(_FILE))


class RetinafaceBoxesParams(BoxesParams):
    """Backend params of `retinaface`: `settings`, the packaged ones unless given."""

    settings: RetinafaceBoxesSettings = Field(default_factory=lambda: packaged_settings(RetinafaceBoxesSettings))


@torch_backend(
    WORKER_MODULE,
    SETTINGS_SOURCE,
    MEMORY_FILE,
    imported=(NETWORK,),
    name="retinaface",
    params=RetinafaceBoxesParams,
    models=(MODEL_ID,),
    device_memory_bytes=stated_bytes(resources.files("senselab").joinpath(MEMORY_FILE)),
)
class RetinafaceBoxes:
    """RetinaFace with a ResNet-50 on each tile, on a GPU or the CPU: more small and turned faces, and their points."""
