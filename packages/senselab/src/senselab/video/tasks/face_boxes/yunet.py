"""Worker of backend `yunet` of `video.face_boxes`: the faces of `video.face_embeddings`, without their embeddings.

`load` takes the pinned model in `init["model"]`, or `"stub": True` for the stub detector and frame reader; `handle`
takes the settings in `params["backend_params"]["settings"]`. `cv2` and `huggingface_hub` load with the model.
"""

from typing import Any

from senselab.item_faults import init_model
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.found_faces import INIT_KEYS, State, boxes
from senselab.video.tasks.face_embeddings.sface import COLUMNS, StubModel, Yunet, find

WORKER_MODULE = "senselab.video.tasks.face_boxes.yunet"
BACKEND = "yunet"
MODEL_ID = "opencv/face_detection_yunet"


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model`, a pinned hub model, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
        PrecisionMismatch: as `Yunet`.
    """
    model = init_model(init, INIT_KEYS, "yunet")
    if model is None:
        return State(StubModel(), StubFrames())
    return State(Yunet(model, str(init["dtype"])), PyAvFrames())


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"faces": <intervals@3.0 wire form>}}` per item, or its typed fault."""
    return boxes(state, items, params, BACKEND, find, COLUMNS)
