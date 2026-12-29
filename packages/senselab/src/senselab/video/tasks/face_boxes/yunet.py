"""Worker of backend `yunet` of `video.face_boxes`: the faces of `video.face_embeddings`, without their embeddings.

`load` takes the pinned model in `init["model"]`, or `"stub": True` for the stub detector and frame reader; `handle`
takes the settings in `params["backend_params"]["settings"]`. `cv2` and `huggingface_hub` load with the model.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_worker.fake import injected

from senselab.item_faults import init_model, per_item
from senselab.multimodal.frame_notes import noted
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.tasks.face_embeddings.sface import COLUMNS, Detector, Face, StubModel, Yunet, find, rows_of
from senselab.video.tile_frames import Rows, Sample, Sampling, each

WORKER_MODULE = "senselab.video.tasks.face_boxes.yunet"
BACKEND = "yunet"
MODEL_ID = "opencv/face_detection_yunet"
INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})
Find = Callable[[Any, numpy.ndarray, Mapping[str, Any]], list[Face]]
"""Returns the faces that a detector finds in a tile under the settings."""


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
    model = init_model(init, INIT_KEYS, "yunet")
    if model is None:
        return State(StubModel(), StubFrames())
    return State(Yunet(model, str(init["dtype"])), PyAvFrames())


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"faces": <intervals@3.0 wire form>}}` per item, or its typed fault."""
    return boxes(state, items, params, BACKEND, find, COLUMNS)


def boxes(  # noqa: PLR0913 - the three of `handle`, and what differs by backend
    state: State,
    items: list[dict[str, Any]],
    params: dict[str, Any],
    backend: str,
    found_in: Find,
    columns: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Return what `handle` does for `backend`, whose faces `found_in` finds and whose rows have `columns`."""
    settings = params["backend_params"]["settings"]
    sampling = Sampling(params["fps"], settings["max_fps"], settings["tile_width"])

    notes: dict[str, dict[str, Any]] = {}

    def measure(item: dict[str, Any]) -> dict[str, Any]:
        video, rows = item["inputs"]["video"], Rows()

        def visit(sample: Sample, pixels: numpy.ndarray) -> None:
            rows.add(*rows_of(found_in(state.detector, pixels, settings), pixels.shape, sample.region, columns))

        found = each(state.frames, video, item["inputs"]["tiles"], sampling, visit)
        notes[item["id"]] = found.note(backend)
        return {"faces": found.wire(columns, rows, video["anchor"]["clock_id"])}

    return noted(items, per_item(items, injected(params), measure, ("faces",)), notes)
