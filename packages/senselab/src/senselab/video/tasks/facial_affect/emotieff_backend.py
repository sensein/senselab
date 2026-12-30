"""Backend `emotieff` of `video.facial_affect`: EmotiEffLib's EfficientNet-B0 on Metrika's faces, in `torch-face`."""

from importlib import resources

from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import Env

from senselab.device_memory import stated_bytes
from senselab.video.backend import tile_backend
from senselab.video.found_faces import FOUND_FACES
from senselab.video.tasks.face_boxes.metrika import MODEL_ID as FACES_ID
from senselab.video.tasks.face_boxes.metrika import WORKER_MODULE as FACES
from senselab.video.tasks.face_boxes.metrika_backend import MEMORY_FILE as FACES_MEMORY
from senselab.video.tasks.face_boxes.metrika_backend import SETTINGS_SOURCE, MetrikaBoxesParams
from senselab.video.tasks.face_boxes.parts import PARTS
from senselab.video.tasks.facial_affect.emotieff import DETECTOR, WORKER_MODULE

_COMMIT = "8de2d590c5d6174cd6c381848db64da54daff46f"
MODEL_ID = (
    f"https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/{_COMMIT}/models/affectnet_emotions/onnx/"
    "enet_b0_8_va_mtl.onnx"
)
MEMORY_FILE = "data/device_memory/facial_affect_emotieff.yaml"


@tile_backend(
    "video.facial_affect",
    WORKER_MODULE,
    SETTINGS_SOURCE,
    FACES_MEMORY,
    MEMORY_FILE,
    imported=(FOUND_FACES, PARTS, FACES, "senselab.url_files"),
    name="emotieff",
    version="1",
    stack="torch-face",
    env=Env.isolated("torch-face"),
    models=(MODEL_ID,),
    companions=(Companion(role=DETECTOR, model=f"{FACES_ID}@c5daea0ecaa32d8234011081983b379c7d7a17dd"),),
    devices=("cuda", "cpu"),
    precision={"cuda": "float32/tf32-conv", "cpu": "float32"},
    params=MetrikaBoxesParams,
    device_memory_bytes=stated_bytes(resources.files("senselab").joinpath(MEMORY_FILE)),
)
class Emotieff:
    """Metrika's face boxes, then EmotiEffLib's `enet_b0_8_va_mtl` on each face: 8 emotions, valence and arousal."""
