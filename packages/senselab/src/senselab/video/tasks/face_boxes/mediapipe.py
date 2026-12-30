"""Worker of backend `mediapipe` of `video.face_boxes`: the faces of a tile, found in it whole and in its parts.

`load` takes the pinned model in `init["model"]`, or `"stub": True` for the stub detector and frame reader; `handle`
takes the settings in `params["backend_params"]["settings"]`. `mediapipe` and `huggingface_hub` load with the model.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy
from senselab_worker.precision import check_precision

from senselab.item_faults import init_model
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.found_faces import INIT_KEYS, Face, State, StubFaces, boxes, columns_of
from senselab.video.tasks.face_boxes.parts import find
from senselab.video.tasks.face_landmarks.mediapipe import check_release, tensor_types

WORKER_MODULE = "senselab.video.tasks.face_boxes.mediapipe"
BACKEND = "mediapipe"
MODEL_ID = "litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range"
MODEL_FILE = "blaze_face_full_range.tflite"
_POINTS = ("right_eye", "left_eye", "nose", "mouth", "right_ear", "left_ear")
"""The detector's six points in its order, right and left being the person's."""
COLUMNS = columns_of(_POINTS)
"""The columns of `faces` and their units."""


class FullRange:
    """The detector at its pinned commit, one for each score it is asked for."""

    def __init__(self, model: Mapping[str, Any], dtype: str) -> None:
        """Fetch the weights of the hub model `model` (`id`, `identity` a 40-hex commit).

        Raises:
            RuntimeError: as `check_release`.
            PrecisionMismatch: the model does not compute in `dtype`.
        """
        import huggingface_hub  # noqa: PLC0415 - loads with the model

        check_release("video.face_boxes")
        path = huggingface_hub.hf_hub_download(model["id"], MODEL_FILE, revision=model["identity"])
        self._weights = Path(path).read_bytes()
        check_precision(tensor_types(self._weights), dtype, str(model["id"]))
        self._made: dict[float, Any] = {}

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:
        """Return the faces that `settings` let through in the RGB `pixels`, without a cut into parts."""
        import mediapipe  # noqa: PLC0415 - loads with the model
        from mediapipe.tasks.python import BaseOptions, vision  # noqa: PLC0415 - as above

        score = settings["score_threshold"]
        if score not in self._made:
            base = BaseOptions(model_asset_buffer=self._weights)
            options = vision.FaceDetectorOptions(base_options=base, min_detection_confidence=score)
            self._made[score] = vision.FaceDetector.create_from_options(options)
        image = mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=numpy.ascontiguousarray(pixels))
        size, faces = numpy.array([pixels.shape[1], pixels.shape[0]]), []
        for found in self._made[score].detect(image).detections:
            box, points = found.bounding_box, [(p.x, p.y) for p in found.keypoints]
            placed = numpy.concatenate(
                [(box.origin_x, box.origin_y, box.width, box.height), (numpy.array(points) * size).ravel()]
            )
            faces.append(Face(placed, float(found.categories[0].score)))
        return faces


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model`, a pinned hub model, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
        RuntimeError, PrecisionMismatch: as `FullRange`.
    """
    model = init_model(init, INIT_KEYS, BACKEND)
    if model is None:
        return State(StubFaces(len(_POINTS)), StubFrames())
    return State(FullRange(model, str(init["dtype"])), PyAvFrames())


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"faces": <intervals@3.0 wire form>}}` per item, or its typed fault."""
    return boxes(state, items, params, BACKEND, find, COLUMNS)
