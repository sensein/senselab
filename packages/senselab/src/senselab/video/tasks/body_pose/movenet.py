"""Worker of backend `movenet` of `video.body_pose`: MoveNet Thunder, 17 points of the body, in each box.

`load` takes the pinned model in `init["model"]`, or `"stub": True` for the stub model and frame reader; `handle` takes
the settings in `params["backend_params"]["settings"]`. `cv2`, `ai_edge_litert` and `huggingface_hub` load with the
model.
"""

import hashlib
from collections.abc import Mapping
from typing import Any, Protocol

import numpy
from senselab_worker.digest import SHA256_HEX
from senselab_worker.precision import check_precision

from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.url_files import staged
from senselab.video.tasks.body_pose import rtmw
from senselab.video.tasks.body_pose.boxes import State, crop_of, handled, warped

WORKER_MODULE = "senselab.video.tasks.body_pose.movenet"
BACKEND = "movenet"
MODEL_ID = (
    "https://www.kaggle.com/api/v1/models/google/movenet/TfLite/singlepose-thunder-tflite-float16/1/download/4.tflite"
)
POINTS = rtmw.POINTS[:17]
"""The model's points, in its order: COCO's 17."""
COLUMNS = {f"{point}_{field}": unit for point in POINTS for field, unit in {"x": "px", "y": "px", "score": "1"}.items()}
"""The columns added to the rows and their units."""
SIDE = 256  # invariant: the width and height of the picture the model takes
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


class Model(Protocol):
    """The pose model."""

    def look(self, pixels: numpy.ndarray, corners: numpy.ndarray) -> numpy.ndarray:
        """Return a row for each point in the square of the RGB `pixels` with the `corners`: down, across, and score.

        `corners` are the upper left, upper right, and lower left ones, and the places are shares of the square.
        """
        ...


class StubModel:
    """The fake stack's model: points made from the digest of the picture and the square."""

    def look(self, pixels: numpy.ndarray, corners: numpy.ndarray) -> numpy.ndarray:
        """Return points for the square of `pixels`."""
        seen = hashlib.sha256(pixels.tobytes() + corners.tobytes())
        return numpy.random.default_rng(int.from_bytes(seen.digest()[:8], "big")).random((len(POINTS), 3))


class LiteRt:
    """Google's MoveNet Thunder with 16-bit weights, run by LiteRT on the CPU."""

    def __init__(self, model: Mapping[str, Any], dtype: str) -> None:
        """Fetch the network of the model at a URL (`id`, `identity` its sha256) and load it.

        Raises:
            PrecisionMismatch: the network does not give `dtype`.
        """
        import cv2  # noqa: PLC0415 - loads with the model
        from ai_edge_litert.interpreter import Interpreter  # noqa: PLC0415 - as above

        path = staged(str(model["id"]), str(model["identity"]))
        self._network = Interpreter(model_path=str(path), num_threads=rtmw.threads() or None)
        self._network.allocate_tensors()
        [taken], [given] = self._network.get_input_details(), self._network.get_output_details()
        check_precision([numpy.dtype(given["dtype"]).name], dtype, str(model["id"]))
        self._library, self._taken, self._given = cv2, taken["index"], given["index"]

    def look(self, pixels: numpy.ndarray, corners: numpy.ndarray) -> numpy.ndarray:
        """Return the points in the square of `pixels`, which is black where it passes the edge."""
        seen = warped(self._library, pixels, corners, (SIDE, SIDE), self._library.BORDER_CONSTANT)
        self._network.set_tensor(self._taken, seen[None])
        self._network.invoke()
        points: numpy.ndarray = self._network.get_tensor(self._given).reshape(len(POINTS), 3)
        return points


def pose_in(model: Model, pixels: numpy.ndarray, box: numpy.ndarray, settings: Mapping[str, Any]) -> list[float]:
    """Return the values of `COLUMNS` for the person in `box` of the RGB `pixels`."""
    middle, side = crop_of(box, settings["box_scale"], 1.0)
    corners = middle + side / 2 * numpy.array([[-1, -1], [1, -1], [-1, 1]])
    found = model.look(pixels, corners)
    return numpy.column_stack([corners[0] + found[:, [1, 0]] * side, found[:, 2]]).ravel().tolist()


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model`, a file at a URL, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model that is not a URL pinned by its sha256, one without its `dtype`, or both
            `stub` and `model`.
        PrecisionMismatch: as `LiteRt`.
    """
    model, stub = init.get("model"), bool(init.get("stub"))
    if unknown := sorted(init.keys() - _INIT_KEYS):
        raise ValueError(f"{BACKEND} init takes only {sorted(_INIT_KEYS)}, got {unknown}")
    if stub and model is None:
        return State(StubModel(), StubFrames())
    pinned = (
        isinstance(model, dict)
        and model.get("source") == "url"
        and SHA256_HEX.fullmatch(str(model.get("identity")))
        and isinstance(init.get("dtype"), str)
    )
    if stub or not isinstance(model, dict) or not pinned:
        raise ValueError(f"{BACKEND} takes `stub`, or a URL pinned by its sha256 with its `dtype`, got {init!r}")
    return State(LiteRt(model, str(init["dtype"])), PyAvFrames())


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"poses": <intervals@3.0 wire form>}}` per item with its note, or its typed fault."""
    return handled(state, items, params, BACKEND, COLUMNS, pose_in)
