"""Backend `sface` of `video.face_embeddings`: OpenCV's YuNet and SFace in their isolated env."""

import sys

from pydantic import Field
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import BackendParams, Env

from senselab.video.backend import tile_backend
from senselab.video.found_faces import FOUND_FACES
from senselab.video.tasks.face_embeddings.settings import SETTINGS_SOURCE, FaceEmbeddingsSettings, packaged_settings
from senselab.video.tasks.face_embeddings.sface import DETECTOR, MODEL_ID, WORKER_MODULE

WITHOUT_FACES = sys.maxsize
"""The items of the generated batch-invariance case that may have no embedding: all, as its videos show no face."""


class SfaceParams(BackendParams):
    """Backend params of `sface`: `settings`, the packaged ones unless given."""

    settings: FaceEmbeddingsSettings = Field(default_factory=packaged_settings)


@tile_backend(
    "video.face_embeddings",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    imported=(FOUND_FACES,),
    name="sface",
    version="5",
    stack="opencv-face",
    env=Env.isolated("opencv-face"),
    models=(MODEL_ID,),
    companions=(
        Companion(role=DETECTOR, model="opencv/face_detection_yunet@3cc26e7f1014a5ee5d74a42acee58bafc9d0a310"),
    ),
    devices=("cpu",),
    precision={"cpu": "float32"},
    params=SfaceParams,
    empty_outputs_allowed=WITHOUT_FACES,
    embedding_purpose="tells-people-apart",
)
class Sface:
    """YuNet finds the faces of each tile and SFace embeds each one, on the CPU."""
