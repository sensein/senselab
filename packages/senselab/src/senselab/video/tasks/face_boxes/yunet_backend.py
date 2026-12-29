"""Backend `yunet` of `video.face_boxes`: OpenCV's YuNet in the isolated env of `video.face_embeddings`."""

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env

from senselab.video.backend import tile_backend
from senselab.video.found_faces import FOUND_FACES
from senselab.video.tasks.face_boxes.yunet import MODEL_ID, WORKER_MODULE
from senselab.video.tasks.face_embeddings.settings import SETTINGS_SOURCE, FaceEmbeddingsSettings, packaged_settings
from senselab.video.tasks.face_embeddings.sface import WORKER_MODULE as EMBEDDINGS


class YunetParams(BackendParams):
    """Backend params of `yunet`: `settings`, those of `video.face_embeddings` unless given."""

    settings: FaceEmbeddingsSettings = Field(default_factory=packaged_settings)


@tile_backend(
    "video.face_boxes",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    imported=(FOUND_FACES, EMBEDDINGS),
    name="yunet",
    version="2",
    stack="opencv-face",
    env=Env.isolated("opencv-face"),
    models=(MODEL_ID,),
    devices=("cpu",),
    precision={"cpu": "float32"},
    params=YunetParams,
)
class YunetBoxes:
    """The detector that `video.face_embeddings` finds faces with, on the CPU: more small and distant ones."""
