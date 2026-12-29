"""Worker of backend `yunet` of `video.face_boxes`: the faces of `video.face_embeddings`, without their embeddings.

`load` takes the pinned model in `init["model"]`, or `"stub": True` for the stub detector and frame reader; `handle`
takes the settings in `params["backend_params"]["settings"]`. `cv2` and `huggingface_hub` load with the model.
"""

from dataclasses import dataclass
from typing import Any

import numpy
from senselab_worker.fake import injected

from senselab.item_faults import init_model, per_item
from senselab.multimodal.frame_notes import noted
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.tasks.face_embeddings.sface import COLUMNS, Detector, StubModel, Yunet, find, rows_of
from senselab.video.tile_frames import Rows, Sample, Sampling, each

WORKER_MODULE = "senselab.video.tasks.face_boxes.yunet"
BACKEND = "yunet"
MODEL_ID = "opencv/face_detection_yunet"
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


@dataclass(frozen=True)
class State:
    """A loaded backend: the detector and the frame reader."""

    detector: Detector
    frames: StubFrames | PyAvFrames


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model`, a pinned hub model, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
        PrecisionMismatch: as `Yunet`.
    """
    model = init_model(init, _INIT_KEYS, "yunet")
    if model is None:
        return State(StubModel(), StubFrames())
    return State(Yunet(model, str(init["dtype"])), PyAvFrames())


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"faces": <intervals@3.0 wire form>}}` per item, or its typed fault."""
    settings = params["backend_params"]["settings"]
    sampling = Sampling(params["fps"], settings["max_fps"], settings["tile_width"])

    notes: dict[str, dict[str, Any]] = {}

    def measure(item: dict[str, Any]) -> dict[str, Any]:
        video, rows = item["inputs"]["video"], Rows()

        def visit(sample: Sample, pixels: numpy.ndarray) -> None:
            rows.add(*rows_of(find(state.detector, pixels, settings), pixels.shape, sample.region))

        found = each(state.frames, video, item["inputs"]["tiles"], sampling, visit)
        notes[item["id"]] = found.note(BACKEND)
        return {"faces": found.wire(COLUMNS, rows, video["anchor"]["clock_id"])}

    return noted(items, per_item(items, injected(params), measure, ("faces",)), notes)
