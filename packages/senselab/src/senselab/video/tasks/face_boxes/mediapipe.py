"""Worker of backend `mediapipe` of `video.face_boxes`: the faces of a tile, found in it whole and in its parts.

`load` takes the pinned model in `init["model"]`, or `"stub": True` for the stub detector and frame reader; `handle`
takes the settings in `params["backend_params"]["settings"]`. `mediapipe` and `huggingface_hub` load with the model.
"""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy
from senselab_worker.precision import check_precision

from senselab.item_faults import init_model
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.tasks.face_boxes.yunet import INIT_KEYS, State, boxes
from senselab.video.tasks.face_boxes.yunet import WORKER_MODULE as BOXES
from senselab.video.tasks.face_embeddings.sface import BOX, SEEN, Face, StubModel, overlap, shares
from senselab.video.tasks.face_embeddings.sface import WORKER_MODULE as EMBEDDINGS
from senselab.video.tasks.face_landmarks.mediapipe import WORKER_MODULE as LANDMARKS
from senselab.video.tasks.face_landmarks.mediapipe import check_release, tensor_types

WORKER_MODULE = "senselab.video.tasks.face_boxes.mediapipe"
IMPORTED = (BOXES, EMBEDDINGS, LANDMARKS)
"""The other workers this one takes code from."""
BACKEND = "mediapipe"
MODEL_ID = "litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range"
MODEL_FILE = "blaze_face_full_range.tflite"
_POINTS = ("right_eye", "left_eye", "nose", "mouth", "right_ear", "left_ear")
"""The detector's six points in its order, right and left being the person's."""
COLUMNS = {
    **dict.fromkeys(("face_present", "n_faces", "face_score"), "1"),
    **dict.fromkeys((*BOX, SEEN, *(f"{point}_{axis}" for point in _POINTS for axis in "xy")), "px"),
}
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


def windows(shape: Sequence[int], settings: Mapping[str, Any]) -> Iterator[tuple[slice, slice]]:
    """Yield the rows and columns of a tile of `shape`: all of it, then of each of its parts, evenly spread."""
    yield slice(None), slice(None)
    parts = settings["parts"]
    if parts == 1:
        return
    sides = [max(1, round(side * settings["part_share"])) for side in shape[:2]]
    starts = [[round((whole - side) * n / (parts - 1)) for n in range(parts)] for whole, side in zip(shape, sides)]
    for down in starts[0]:
        for right in starts[1]:
            yield slice(down, down + sides[0]), slice(right, right + sides[1])


def find(model: Any, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:  # noqa: ANN401 - a Detector
    """Return the faces of a tile, best score first, each once.

    Of two boxes that overlap by more than `face_overlap`, or share more than `face_share` of the smaller one, the one
    with the lower score is left out.
    """
    found = []
    for down, right in windows(pixels.shape, settings):
        corner = numpy.array([right.start or 0, down.start or 0])
        for face in model.detect(pixels[down, right], settings):
            placed = face.placed.copy()
            placed[:2] += corner
            placed[len(BOX) :] += numpy.tile(corner, len(_POINTS))
            found.append(face._replace(placed=placed))
    kept: list[Face] = []
    for face in sorted(found, key=lambda f: -f.score):
        same = (overlap(face, o) > settings["face_overlap"] or shares(face, o) > settings["face_share"] for o in kept)
        if (face.placed[2 : len(BOX)] > 0).all() and not any(same):
            kept.append(face)
    return kept


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model`, a pinned hub model, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
        RuntimeError, PrecisionMismatch: as `FullRange`.
    """
    model = init_model(init, INIT_KEYS, BACKEND)
    if model is None:
        return State(StubModel(len(_POINTS)), StubFrames())
    return State(FullRange(model, str(init["dtype"])), PyAvFrames())


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"faces": <intervals@3.0 wire form>}}` per item, or its typed fault."""
    return boxes(state, items, params, BACKEND, find, COLUMNS)
