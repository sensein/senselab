"""Backend `opencv` of `video.face_embeddings`: OpenCV's YuNet and SFace in their isolated env."""

from pydantic import Field
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import BackendParams, Env

from senselab.video.backend import tile_backend
from senselab.video.tasks.face_embeddings.opencv import DETECTOR, MODEL_ID, WORKER_MODULE
from senselab.video.tasks.face_embeddings.settings import SETTINGS_SOURCE, FaceEmbeddingsSettings, packaged_settings


class OpencvFacesParams(BackendParams):
    """Backend params of `opencv`: `settings`, the packaged ones unless given."""

    settings: FaceEmbeddingsSettings = Field(default_factory=packaged_settings)


@tile_backend(
    "video.face_embeddings",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    name="opencv",
    stack="opencv-face",
    env=Env.isolated("opencv-face"),
    models=(MODEL_ID,),
    companions=(
        Companion(role=DETECTOR, model="opencv/face_detection_yunet@3cc26e7f1014a5ee5d74a42acee58bafc9d0a310"),
    ),
    devices=("cpu",),
    precision={"cpu": "float32"},
    params=OpencvFacesParams,
    embedding_purpose="tells-people-apart",
)
class OpencvFaces:
    """YuNet finds the faces of each tile and SFace embeds each one, on the CPU."""
