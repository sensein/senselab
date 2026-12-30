"""Worker of backend `rtmw` of `video.body_pose`: RTMW, 133 points of the whole body, in each box.

`load` takes the pinned model in `init["model"]`, or `"stub": True` for the stub model and frame reader; `handle` takes
the settings in `params["backend_params"]["settings"]`. `cv2`, `onnxruntime` and `huggingface_hub` load with the model.
"""

import hashlib
import os
import zipfile
from collections.abc import Callable, Collection, Mapping
from typing import Any, NamedTuple, Protocol

import numpy
from senselab_worker.precision import check_precision

from senselab.item_faults import init_model
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.tasks.body_pose.boxes import State, crop_of, handled, warped

WORKER_MODULE = "senselab.video.tasks.body_pose.rtmw"
BACKEND = "rtmw"
MODEL_ID = "Tau-J/RTMPose"
MODEL_FILE = "rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip"
NETWORK_FILE = "end2end.onnx"
"""The network inside `MODEL_FILE`."""
OUTPUTS = ("simcc_x", "simcc_y")
SIDES = ("left", "right")
_BODY = "ear shoulder elbow wrist hip knee ankle".split()
_FINGERS = "thumb forefinger middle_finger ring_finger pinky_finger".split()
POINTS = (
    "nose",
    *(f"{side}_eye" for side in SIDES),
    *(f"{side}_{part}" for part in _BODY for side in SIDES),
    *(f"{side}_{part}" for side in SIDES for part in ("big_toe", "small_toe", "heel")),
    *(f"face_{number}" for number in range(68)),
    *(
        f"{side}_{part}"
        for side in SIDES
        for part in ("hand_root", *(f"{finger}_{joint}" for finger in _FINGERS for joint in range(1, 5)))
    ),
)
"""The model's points, in its order: COCO's 17, the feet, the 68 of a face, and 21 of each hand."""
COLUMNS = {f"{point}_{field}": unit for point in POINTS for field, unit in {"x": "px", "y": "px", "score": "1"}.items()}
"""The columns added to the rows and their units."""
SIZE = (288, 384)  # invariant: the width and height of the picture the model takes
CELLS = 2  # invariant: the cells of the model's axes for each pixel of `SIZE`
MEAN, SPREAD = (123.675, 116.28, 103.53), (58.395, 57.12, 57.375)
"""What the red, green and blue of a picture are shifted by and divided by for the model."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


class Axes(NamedTuple):
    """What the model says of the cells of each axis for each point, `(133, cells)`; higher is more likely."""

    across: numpy.ndarray
    down: numpy.ndarray


class Model(Protocol):
    """The pose model."""

    def look(self, pixels: numpy.ndarray, middle: numpy.ndarray, width: float) -> Axes:
        """Return the axes for the crop of the RGB `pixels` around `middle` that is `width` wide."""
        ...


class StubModel:
    """The fake stack's model: axes made from the digest of the picture and the crop."""

    def look(self, pixels: numpy.ndarray, middle: numpy.ndarray, width: float) -> Axes:
        """Return axes for the crop of `pixels`."""
        seen = hashlib.sha256(pixels.tobytes() + numpy.array([*middle, width]).tobytes())
        rng = numpy.random.default_rng(int.from_bytes(seen.digest()[:8], "big"))
        return Axes(*(rng.random((len(POINTS), side * CELLS)) for side in SIZE))


def threads(affinity: Callable[[int], Collection[int]] | None = getattr(os, "sched_getaffinity", None)) -> int:
    """Return how many CPUs this process may run on; 0, which leaves it to ONNX Runtime, where that is not known."""
    return 0 if affinity is None else len(affinity(0))


class Onnx:
    """RTMW at its pinned commit, run by ONNX Runtime on the CPU."""

    def __init__(self, model: Mapping[str, Any], dtype: str) -> None:
        """Fetch the archive of the hub model `model` (`id`, `identity` a 40-hex commit) and load the network.

        Raises:
            PrecisionMismatch: the network does not take and give `dtype`.
        """
        import cv2  # noqa: PLC0415 - loads with the model
        import huggingface_hub  # noqa: PLC0415 - as above
        import onnxruntime  # noqa: PLC0415 - as above

        path = huggingface_hub.hf_hub_download(model["id"], MODEL_FILE, revision=model["identity"])
        with zipfile.ZipFile(path) as archive:
            network = archive.read(NETWORK_FILE)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads()
        self._network = onnxruntime.InferenceSession(network, options, providers=["CPUExecutionProvider"])
        [taken], given = self._network.get_inputs(), self._network.get_outputs()
        kinds = {"tensor(float)": "float32"}
        check_precision((kinds.get(one.type, one.type) for one in (taken, *given)), dtype, str(model["id"]))
        self._library, self._taken = cv2, taken.name

    def look(self, pixels: numpy.ndarray, middle: numpy.ndarray, width: float) -> Axes:
        """Return the axes for the crop of `pixels`, black where it passes the edge."""
        half = numpy.array([width, width * SIZE[1] / SIZE[0]]) / 2
        corners = middle + half * [[-1, -1], [1, -1], [-1, 1]]
        seen = (warped(self._library, pixels, corners, SIZE, self._library.BORDER_CONSTANT) - MEAN) / SPREAD
        across, down = self._network.run(OUTPUTS, {self._taken: seen.transpose(2, 0, 1)[None].astype(numpy.float32)})
        return Axes(across[0], down[0])


def pose_in(model: Model, pixels: numpy.ndarray, box: numpy.ndarray, settings: Mapping[str, Any]) -> list[float]:
    """Return the values of `COLUMNS` for the person in `box` of the RGB `pixels`.

    A point is at the highest cell of each axis, and its score is the lower of the two heights.
    """
    middle, width = crop_of(box, settings["box_scale"], SIZE[0] / SIZE[1])
    axes = model.look(pixels, middle, width)
    cells = numpy.column_stack([axis.argmax(axis=1) for axis in axes])
    places = middle + (cells / CELLS - numpy.array(SIZE) / 2) * width / SIZE[0]
    score = numpy.minimum(*(axis.max(axis=1) for axis in axes))
    return numpy.column_stack([places, score]).ravel().tolist()


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model`, a pinned hub model, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
        PrecisionMismatch: as `Onnx`.
    """
    model = init_model(init, _INIT_KEYS, BACKEND)
    if model is None:
        return State(StubModel(), StubFrames())
    return State(Onnx(model, str(init["dtype"])), PyAvFrames())


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"poses": <intervals@3.0 wire form>}}` per item with its note, or its typed fault."""
    return handled(state, items, params, BACKEND, COLUMNS, pose_in)
