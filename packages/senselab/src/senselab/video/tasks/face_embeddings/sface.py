"""Worker of backend `sface` of `video.face_embeddings`: a row per face, and its embedding, in each tile and frame.

`load` takes the pinned SFace model in `init["model"]` and the detector YuNet, the companion `DETECTOR`, or
`"stub": True` for the stub model and frame reader; `handle` takes the settings in
`params["backend_params"]["settings"]`. `cv2` and `huggingface_hub` load with the model.
"""

import hashlib
from array import array
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol

import numpy
from senselab_worker.fake import injected
from senselab_worker.precision import check_precision

from senselab.item_faults import init_companion, init_model, per_item
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.faces import ALL, LARGEST, several
from senselab.video.tile_frames import Rows, Sample, Sampling, each
from senselab.video.tile_rows import Box, in_video, lengths_in_video

WORKER_MODULE = "senselab.video.tasks.face_embeddings.sface"
BACKEND = "sface"
MODEL_ID = "opencv/face_recognition_sface"
MODEL_FILE = "face_recognition_sface_2021dec.onnx"
DETECTOR = "face_detector"
"""The companion that finds the faces."""
DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
SIZE = 128  # invariant: the components of an SFace embedding
_BOX = ("face_x", "face_y", "face_width", "face_height")
_POINTS = ("right_eye", "left_eye", "nose", "mouth_right", "mouth_left")
"""The detector's five points in its order, right and left being the person's."""
SEEN = "face_height_read"
"""The column with the height of the face in the picture it was found in, in pixels of that picture."""
COLUMNS = {
    **dict.fromkeys(("face_present", "n_faces", "face", "face_score"), "1"),
    **dict.fromkeys((*_BOX, SEEN, *(f"{point}_{axis}" for point in _POINTS for axis in "xy")), "px"),
}
"""The columns of `faces` and their units."""
OUTPUTS = ("faces", "embeddings")
NO_FACE, TOO_SMALL, INVALID = "no-face", "too-small", "invalid-vector"
"""Why a row has no embedding."""
OUTSCORED = "frames_where_another_face_scored_higher"
"""The name of the note's count: the frames in which, in some tile, the largest face had a lower score than another."""
_INIT_KEYS = frozenset({"stub", "model", "companions", "device", "dtype", "array_dir"})


class Face(NamedTuple):
    """One face the detector found: its box and five points in pixels of the tile, as it gives them, and its score."""

    placed: numpy.ndarray
    """The box `(x, y, width, height)`, then `x, y` of each of `_POINTS`."""
    score: float
    reduction: int = 1
    """How many times smaller than the tile the picture was that it was found in."""


class Model(Protocol):
    """Finds the faces of a tile, and embeds one of them."""

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:
        """Return the faces that `settings` let through in the RGB `pixels`."""
        ...

    def embed(self, pixels: numpy.ndarray, face: Face) -> numpy.ndarray:
        """Return the embedding, `SIZE` components of any length, of `face` in the RGB `pixels`."""
        ...


class StubModel:
    """The fake stack's model: one face made from the digest of the tile, none in a black one."""

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:  # noqa: ARG002 - a Model
        """Return the face of `pixels`."""
        return [Face(self._drawn(pixels, len(_BOX) + 2 * len(_POINTS)), 1.0)] if pixels.any() else []

    def embed(self, pixels: numpy.ndarray, face: Face) -> numpy.ndarray:  # noqa: ARG002 - as above
        """Return a vector made from `pixels`."""
        return self._drawn(pixels, SIZE)

    @staticmethod
    def _drawn(pixels: numpy.ndarray, count: int) -> numpy.ndarray:
        seed = int.from_bytes(hashlib.sha256(pixels.tobytes()).digest()[:8], "big")
        return numpy.random.default_rng(seed).random(count)


def computed(library: Any, path: str) -> Iterator[str]:  # noqa: ANN401 - the cv2 module
    """Yield the dtype of the weights of each layer of the network at `path` that has any."""
    net = library.dnn.readNet(path)
    for name in net.getLayerNames():
        yield from (str(blob.dtype) for blob in net.getLayer(net.getLayerId(name)).blobs)


class YunetSface:
    """OpenCV's YuNet and SFace at their pinned commits, run by its own network code on the CPU."""

    def __init__(self, model: Mapping[str, Any], detector: Mapping[str, str], dtype: str) -> None:
        """Fetch the weights of `model` and of `detector`, each an `id` and its 40-hex commit `identity`, and load them.

        Raises:
            PrecisionMismatch: either model is not in `dtype`.
        """
        import cv2  # noqa: PLC0415 - loads with the model
        import huggingface_hub  # noqa: PLC0415 - as above

        fetch = huggingface_hub.hf_hub_download
        weights = fetch(model["id"], MODEL_FILE, revision=model["identity"])
        self._finder_path = fetch(detector["id"], DETECTOR_FILE, revision=detector["identity"])
        for path, who in ((weights, model["id"]), (self._finder_path, detector["id"])):
            check_precision(computed(cv2, path), dtype, str(who))
        self._library = cv2
        self._embedder = cv2.FaceRecognizerSF.create(weights, "")

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:
        """Return the faces of `pixels`, by a detector made for its size."""
        size = (pixels.shape[1], pixels.shape[0])
        options = (settings["score_threshold"], settings["face_overlap"], settings["max_candidates"])
        finder = self._library.FaceDetectorYN.create(self._finder_path, "", size, *options)
        _, found = finder.detect(self._bgr(pixels))
        return [] if found is None else [Face(row[:-1], float(row[-1])) for row in found]

    def embed(self, pixels: numpy.ndarray, face: Face) -> numpy.ndarray:
        """Return the embedding of `face`, turned and scaled by its five points to the model's 112 x 112 pixels."""
        row = numpy.append(face.placed, face.score).astype(numpy.float32)
        found: numpy.ndarray = self._embedder.feature(self._embedder.alignCrop(self._bgr(pixels), row))
        return found.ravel()

    @staticmethod
    def _bgr(pixels: numpy.ndarray) -> numpy.ndarray:
        return numpy.ascontiguousarray(pixels[..., ::-1])


def reduced(pixels: numpy.ndarray, times: int) -> numpy.ndarray:
    """Return the RGB `pixels` made `times` smaller each way, each pixel the mean of a square of them."""
    height, width = (side // times * times for side in pixels.shape[:2])
    whole, steps = pixels[:height, :width], range(times)
    total = sum(whole[down::times, right::times].astype(numpy.uint32) for down in steps for right in steps)
    return numpy.asarray(total / times**2).round().astype(numpy.uint8)


def _areas(one: Face, other: Face) -> tuple[float, float, float]:
    """Return the area that the two boxes share, and that of each."""
    (ax, ay, aw, ah), (bx, by, bw, bh) = one.placed[:4].tolist(), other.placed[:4].tolist()
    shared = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0.0, min(ay + ah, by + bh) - max(ay, by))
    return shared, aw * ah, bw * bh


def overlap(one: Face, other: Face) -> float:
    """Return the intersection of the two boxes over their union."""
    shared, first, second = _areas(one, other)
    return shared / (first + second - shared)


def _repeats(face: Face, close: Face, settings: Mapping[str, Any]) -> bool:
    """Return whether `face`, found in the tile, is the face `close` of the copy, at times with too low a box."""
    shared, area, _ = _areas(face, close)
    low = face.placed[3] > settings["close_height"] and shared > settings["close_share"] * area
    return bool(low or overlap(face, close) > settings["face_overlap"])


def find(model: Model, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:
    """Return the faces of a tile, the close ones from a smaller copy of it.

    A face is close when its box in the copy, back in the tile's pixels, is higher than `close_height`. A face of the
    tile that is the same as one of the copy that is not close stays. Any other is left out when it is a close one
    again: it overlaps that by more than `face_overlap`, or is itself higher than `close_height` and has more than
    `close_share` of its box in it. A tile not higher than `close_height` has no second search.
    """
    faces, times = model.detect(pixels, settings), settings["close_reduction"]
    if pixels.shape[0] <= settings["close_height"] or pixels.shape[1] < times:
        return faces
    again = [Face(f.placed * times, f.score, times) for f in model.detect(reduced(pixels, times), settings)]
    close = [f for f in again if f.placed[3] > settings["close_height"]]
    others = [f for f in again if f.placed[3] <= settings["close_height"]]
    return close + [
        f
        for f in faces
        if any(overlap(f, o) > settings["face_overlap"] for o in others)
        or not any(_repeats(f, c, settings) for c in close)
    ]


def unit(vector: numpy.ndarray) -> numpy.ndarray | None:
    """Return `vector` at length 1; None for one of no length, or with a component that is no number."""
    length = float(numpy.linalg.norm(vector.astype(numpy.float64)))
    return vector / length if numpy.isfinite(length) and length > 0 else None


def _cause(face: Face) -> str:
    """Return why the model gave no vector for `face`: `TOO_SMALL` when its five points lie within one pixel."""
    points = face.placed[len(_BOX) :].reshape(-1, 2)
    one_pixel = 1.0  # invariant: points this close leave nothing to turn upright
    return TOO_SMALL if (numpy.ptp(points, axis=0) < one_pixel).all() else INVALID


def rows_of(
    faces: Sequence[Face], shape: Sequence[int], region: Box, face: str
) -> tuple[list[list[float]], list[Face]]:
    """Return the rows of `COLUMNS` of a tile in which `faces` were found, and their faces.

    `shape` (height, width) is the tile's as it was read, `region` its part of the video's frame.

    `face` is `ALL`, the largest first, or `LARGEST`, by the area of the box; of two as large the first found is first.
    With no face, the one row has no measures and no face.
    """
    if not faces:
        return [[0.0, 0.0] + [numpy.nan] * (len(COLUMNS) - 2)], []
    ordered = sorted(faces, key=lambda f: -float(f.placed[2]) * float(f.placed[3]))
    taken = ordered if face == ALL else ordered[:1]
    size = (shape[1], shape[0])
    rows = []
    for rank, found in enumerate(taken):
        corner, sides, *points = found.placed.astype(numpy.float64).reshape(-1, 2)
        corner, *points = in_video(numpy.array([corner, *points]), size, region)
        box = [*corner, *lengths_in_video(sides, size, region), found.placed[3] / found.reduction]
        measured = [1.0, len(faces), rank, found.score, *box, *numpy.ravel(points)]
        rows.append([float(value) for value in measured])
    return rows, taken


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, the frame reader, and the space the embeddings live in."""

    model: Model
    frames: StubFrames | PyAvFrames
    space: str


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model`, a pinned hub model, the companion `DETECTOR`, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model or companion that is not pinned, or both `stub` and `model`.
        PrecisionMismatch: as `YunetSface`.
    """
    model = init_model(init, _INIT_KEYS, BACKEND)
    if model is None:
        return State(StubModel(), StubFrames(), "stub")
    loaded = YunetSface(model, init_companion(init, DETECTOR, BACKEND), str(init["dtype"]))
    return State(loaded, PyAvFrames(), f"{model['id']}@{model['identity']}")


class _Found:
    """The rows of one item's faces and, in the same order, their embeddings."""

    def __init__(self, model: Model, settings: Mapping[str, Any], face: str) -> None:
        self._model, self._settings, self._face = model, settings, face
        self._vectors = array("f")
        self._missing: list[str | None] = []
        self.rows = Rows()
        self.outscored: set[int] = set()
        """The times of the frames in which the one face taken of a tile had a lower score than one left out."""

    def visit(self, sample: Sample, pixels: numpy.ndarray) -> None:
        """Find and embed the faces of one tile in one frame."""
        every = find(self._model, pixels, self._settings)
        rows, faces = rows_of(every, pixels.shape, sample.region, self._face)
        if every and max(f.score for f in every) > max(f.score for f in faces):
            self.outscored.add(sample.start_ns)
        self.rows.add(*rows)
        if not faces:
            self._add(None, NO_FACE)
        for face in faces:
            self._add(unit(self._model.embed(pixels, face)), _cause(face))

    def _add(self, vector: numpy.ndarray | None, cause: str) -> None:
        """Add one embedding, or without one a row of NaN and its `cause`."""
        self._missing.append(cause if vector is None else None)
        self._vectors.extend(numpy.full(SIZE, numpy.nan) if vector is None else vector)

    def embeddings(self, space: str) -> dict[str, Any]:
        """Return the `embedding-rows@1.0` wire form."""
        vectors = numpy.frombuffer(self._vectors, dtype=numpy.float32).reshape(-1, SIZE)
        return {"format": "embedding-rows@1.0", "vectors": vectors, "missing": self._missing, "space": space}


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the wire forms of `faces` and `embeddings` under `"outputs"` per item, or its typed fault.

    With `params["face"]` `LARGEST`, an item with several faces in a tile has the note `several`, which also
    counts `OUTSCORED` when there is such a frame.
    """
    settings = params["backend_params"]["settings"]
    sampling = Sampling(params["fps"], settings["max_fps"], settings["tile_width"])

    outscored: dict[str, int] = {}

    def measure(item: dict[str, Any]) -> dict[str, Any]:
        video = item["inputs"]["video"]
        found = _Found(state.model, settings, params["face"])
        analyzed = each(state.frames, video, item["inputs"]["tiles"], sampling, found.visit)
        outscored[item["id"]] = len(found.outscored)
        faces = analyzed.wire(COLUMNS, found.rows, video["anchor"]["clock_id"])
        return {"faces": faces, "embeddings": found.embeddings(state.space)}

    results = per_item(items, injected(params), measure, OUTPUTS)
    for item, result in zip(items, results, strict=True):
        if params["face"] == LARGEST and "outputs" in result and (note := several(BACKEND, result["outputs"]["faces"])):
            if frames := outscored.get(item["id"]):
                note[0]["counts"][OUTSCORED] = frames
            result["notes"] = note
    return results
