"""Worker of backend `mediapipe` of `video.body_pose`: the landmark network of MediaPipe's Pose Landmarker in each box.

`load` takes the pinned model in `init["model"]`, or `"stub": True` for the stub model and frame reader; `handle` takes
the settings in `params["backend_params"]["settings"]`. The network runs on LiteRT, without MediaPipe's own finder of
people. `cv2`, `ai_edge_litert` and `huggingface_hub` load with the model.
"""

import hashlib
import zipfile
from collections.abc import Mapping
from typing import Any, NamedTuple, Protocol

import numpy
from senselab_worker.precision import check_precision

from senselab.item_faults import init_model
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.tasks.body_pose.boxes import State, crop_of, handled, warped

WORKER_MODULE = "senselab.video.tasks.body_pose.mediapipe"
BACKEND = "mediapipe"
MODEL_ID = "litert-community/MediaPipe-PoseLandmarker-Heavy"
MODEL_FILE = "pose_landmarker_heavy.task"
NETWORK_FILE = "pose_landmarks_detector.tflite"
"""The landmark network inside `MODEL_FILE`."""
POINTS = (
    "nose left_eye_inner left_eye left_eye_outer right_eye_inner right_eye right_eye_outer left_ear right_ear "
    "mouth_left mouth_right left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist left_pinky "
    "right_pinky left_index right_index left_thumb right_thumb left_hip right_hip left_knee right_knee left_ankle "
    "right_ankle left_heel right_heel left_foot_index right_foot_index"
).split()
"""The model's points, in its order."""
FIELDS = {"x": "px", "y": "px", "score": "1", "presence": "1", "world_x": "m", "world_y": "m", "world_z": "m"}
"""What each point has, and its unit."""
COLUMNS = {"pose_score": "1", **{f"{point}_{field}": unit for point in POINTS for field, unit in FIELDS.items()}}
"""The columns added to the rows and their units."""
HELD = 39  # invariant: the points of the network's output, `POINTS` and six of its own
MIDDLE, EDGE = 33, 34
"""The network's points for the middle of the body and for the edge of the circle around it."""
GRID = 64  # invariant: the cells of the network's map of a point, each way
REACH = 3  # invariant: the cells around a point its place is refined from, each way (MediaPipe's kernel of 7)
SURE = 0.5  # invariant: the least peak of the map a place is refined from (MediaPipe's `min_confidence_to_refine`)
BODY_SCALE = 1.25  # invariant: how much wider than the circle around the body the next square is, as in MediaPipe
SHAPES = {"points": (HELD * 5,), "pose": (1,), "map": (GRID, GRID, HELD), "world": (HELD * 3,)}
"""The shape of each output of the network that is read, by which it is told from the others."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


class Crop(NamedTuple):
    """A square of a picture that the network looks at: its middle, its side, and its turn in radians."""

    middle: numpy.ndarray
    side: float
    turn: float = 0.0

    def to_picture(self, places: numpy.ndarray) -> numpy.ndarray:
        """Return `places`, `(n, 2)` in shares of the square, in the picture's pixels."""
        placed: numpy.ndarray = self.middle + (places - 0.5) * self.side @ turning(self.turn).T
        return placed


class Raw(NamedTuple):
    """The network's outputs for one square, as it gives them."""

    points: numpy.ndarray
    """The place in the square's pixels, the depth, and the logits of the visibility and presence, `(39, 5)`."""
    pose: float
    """The probability that a person is in the square."""
    map: numpy.ndarray
    """The logits of where each point is, `(64, 64, 39)`."""
    world: numpy.ndarray
    """The places in meters from the middle of the hips, `(39, 3)`."""


class Network(Protocol):
    """The landmark network."""

    side: int
    """The pixels of a side of the square it takes."""

    def look(self, pixels: numpy.ndarray, crop: Crop) -> Raw:
        """Return the outputs for `crop` of the RGB `pixels`."""
        ...


def turning(turn: float) -> numpy.ndarray:
    """Return the matrix that turns a column vector `(x, y)` by `turn` radians, x to y."""
    cos, sin = numpy.cos(turn), numpy.sin(turn)
    return numpy.array([[cos, -sin], [sin, cos]])


def sigmoid(logits: numpy.ndarray) -> numpy.ndarray:
    """Return the probabilities of `logits`."""
    odds: numpy.ndarray = numpy.exp(-numpy.logaddexp(0, -logits.astype(numpy.float64)))
    return odds


def refined(places: numpy.ndarray, maps: numpy.ndarray) -> numpy.ndarray:
    """Return `places`, in shares of the square, each at the mean of the cells around it where its map is sure."""
    found = places.copy()
    for point, (column, row) in enumerate(numpy.trunc(places * GRID).astype(int).tolist()):
        if not (0 <= column < GRID and 0 <= row < GRID):
            continue
        left, top = max(0, column - REACH), max(0, row - REACH)
        near = sigmoid(maps[top : row + REACH + 1, left : column + REACH + 1, point])
        if near.max() >= SURE:
            down, across = numpy.indices(near.shape)
            found[point] = [((across + left) * near).sum(), ((down + top) * near).sum()] / near.sum() / GRID
    return found


def next_crop(middle: numpy.ndarray, edge: numpy.ndarray) -> Crop:
    """Return the square around the body whose circle has `middle` and `edge`, turned so that the body is upright."""
    across, down = edge - middle
    return Crop(middle, 2 * BODY_SCALE * float(numpy.hypot(across, down)), float(numpy.arctan2(across, -down)))


class StubNetwork:
    """The fake stack's network: outputs made from the digest of the picture and the square."""

    side = 256

    def look(self, pixels: numpy.ndarray, crop: Crop) -> Raw:
        """Return outputs for `crop` of `pixels`, a body in the middle of it."""
        seen = hashlib.sha256(pixels.tobytes() + numpy.array([*crop.middle, crop.side, crop.turn]).tobytes())
        rng = numpy.random.default_rng(int.from_bytes(seen.digest()[:8], "big"))
        points = rng.random((HELD, 5)) * [self.side, self.side, self.side, 1, 1]
        points[[MIDDLE, EDGE], :2] = [[self.side / 2] * 2, [self.side / 2, self.side / 8]]
        return Raw(points, float(rng.random()), numpy.full((GRID, GRID, HELD), -1.0), rng.random((HELD, 3)))


class LiteRt:
    """The network of the bundle at its pinned commit, run by LiteRT on the CPU."""

    def __init__(self, model: Mapping[str, Any], dtype: str) -> None:
        """Fetch the bundle of the hub model `model` (`id`, `identity` a 40-hex commit) and load the network.

        Raises:
            PrecisionMismatch: the network does not take and give `dtype`.
        """
        import cv2  # noqa: PLC0415 - loads with the model
        import huggingface_hub  # noqa: PLC0415 - as above
        from ai_edge_litert.interpreter import Interpreter  # noqa: PLC0415 - as above

        path = huggingface_hub.hf_hub_download(model["id"], MODEL_FILE, revision=model["identity"])
        with zipfile.ZipFile(path) as bundle:
            self._network = Interpreter(model_content=bundle.read(NETWORK_FILE))
        self._network.allocate_tensors()
        [taken], given = self._network.get_input_details(), self._network.get_output_details()
        check_precision((numpy.dtype(one["dtype"]).name for one in (taken, *given)), dtype, str(model["id"]))
        self._library = cv2
        self._taken = taken["index"]
        self.side = int(taken["shape"][1])
        by_shape = {tuple(one["shape"][1:].tolist()): one["index"] for one in given}
        self._given = {name: by_shape[shape] for name, shape in SHAPES.items()}

    def look(self, pixels: numpy.ndarray, crop: Crop) -> Raw:
        """Return the outputs for `crop` of `pixels`, whose edge goes on where it passes it."""
        corners = crop.to_picture(numpy.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
        seen = warped(self._library, pixels, corners, (self.side, self.side), self._library.BORDER_REPLICATE)
        self._network.set_tensor(self._taken, seen[None] / numpy.float32(255))
        self._network.invoke()
        held = {name: self._network.get_tensor(index)[0] for name, index in self._given.items()}
        return Raw(held["points"].reshape(HELD, 5), float(held["pose"][0]), held["map"], held["world"].reshape(HELD, 3))


def pose_in(network: Network, pixels: numpy.ndarray, box: numpy.ndarray, settings: Mapping[str, Any]) -> list[float]:
    """Return the values of `COLUMNS` for the person in `box` of the RGB `pixels`.

    The network looks at the square around the box, then `looks` - 1 times at the one that its last answer puts around
    the body.
    """
    crop = Crop(*crop_of(box, settings["box_scale"], 1.0))
    for look in range(settings["looks"]):
        raw = network.look(pixels, crop)
        places = refined(raw.points[:, :2] / network.side, raw.map)
        placed = crop.to_picture(places)
        if look + 1 < settings["looks"]:
            crop = next_crop(placed[MIDDLE], placed[EDGE])
    world = numpy.column_stack([raw.world[:, :2] @ turning(crop.turn).T, raw.world[:, 2]])
    held = numpy.column_stack([placed, sigmoid(raw.points[:, 3:]), world])[: len(POINTS)]
    return [raw.pose, *held.ravel().tolist()]


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model`, a pinned hub model, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
        PrecisionMismatch: as `LiteRt`.
    """
    model = init_model(init, _INIT_KEYS, BACKEND)
    if model is None:
        return State(StubNetwork(), StubFrames())
    return State(LiteRt(model, str(init["dtype"])), PyAvFrames())


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"poses": <intervals@3.0 wire form>}}` per item with its note, or its typed fault."""
    return handled(state, items, params, BACKEND, COLUMNS, pose_in)
