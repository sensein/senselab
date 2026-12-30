"""Worker of backend `mediapipe` of `video.face_landmarks`: an `intervals@3.0` row per tile and analyzed frame.

Each tile is tracked by a landmarker of its own, one for each box it takes, made at the first frame it is seen there and
closed after the last, so an item's result does not depend on the ones before it. `load` takes the pinned model in
`init["model"]`, or `"stub": True` for the stub model and frame reader; `handle` takes the settings in
`params["backend_params"]["settings"]`.
`mediapipe` and `huggingface_hub` load with the model.
"""

import contextlib
import hashlib
import importlib.metadata
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol

import numpy
from senselab_worker.fake import injected
from senselab_worker.precision import check_precision
from senselab_worker.units import NS_PER_S

from senselab.item_faults import init_model, per_item
from senselab.multimodal.frame_notes import noted
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.tasks.face_landmarks.pose import GEOMETRY_FILE, CanonicalFace, canonical_face, fit_pose, stub_face
from senselab.video.tile_frames import Rows, Sample, Sampling, each
from senselab.video.tile_rows import Box, in_video

WORKER_MODULE = "senselab.video.tasks.face_landmarks.mediapipe"
RELEASE = "0.10.33"
"""The release of `mediapipe` this worker runs on, and no other: later ones report their use to Google."""
BACKEND = "mediapipe"
MODEL_ID = "litert-community/MediaPipe-FaceLandmarker"
MODEL_FILE = "face_landmarker.task"
DETECTOR_FILE = "face_detector.tflite"
"""The face detector inside `MODEL_FILE`, which the landmarker looks for faces with."""
PROPOSED = 896  # invariant: the boxes the detector proposes in a picture, so the most faces there can be
OVER = "frames_over_num_faces"
"""The note's count: the frames in which some tile had more faces than `num_faces`."""
MESH = 478  # invariant: the points of the face mesh, iris included
EYES = ((468, 33, 133), (473, 362, 263))
"""The iris center and the corners at the image's left and right of each eye, as points of the mesh."""
MOUTH = (13, 14, 78, 308)
"""The inner lips' top, bottom and the corners at the image's left and right, as points of the mesh."""
BLENDSHAPES = (
    "_neutral browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft "
    "cheekSquintRight eyeBlinkLeft eyeBlinkRight eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight "
    "eyeLookOutLeft eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight eyeWideLeft eyeWideRight "
    "jawForward jawLeft jawOpen jawRight mouthClose mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight "
    "mouthFunnel mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight mouthPucker "
    "mouthRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthSmileLeft mouthSmileRight "
    "mouthStretchLeft mouthStretchRight mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight"
).split()
"""The model's expression coefficients, in its order."""
MEASURES = {
    **dict.fromkeys(("head_pitch", "head_yaw", "head_roll"), "deg"),
    **dict.fromkeys(("head_x", "head_y", "head_z"), "cm"),
    **dict.fromkeys(("face_x", "face_y", "face_width", "face_height"), "px"),
    **dict.fromkeys(("eye_horizontal", "eye_vertical", "mouth_aspect"), "1"),
    **dict.fromkeys(BLENDSHAPES, "1"),
}
"""The columns measured on a face, and their units."""
COLUMNS = {**dict.fromkeys(("face_present", "n_faces", "motion_energy"), "1"), **MEASURES}
"""The columns of `faces` and their units."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})
Pair = tuple[float, float]


class Face(NamedTuple):
    """One face the landmarker found."""

    points: numpy.ndarray
    """The mesh, `(478, 3)`, in shares of the image's sides."""
    scores: Mapping[str, float]
    """The coefficient of each blendshape."""


class Fit(NamedTuple):
    """What a head is fitted with: the camera's field of view along the longer side, and the canonical face."""

    long_side_fov_deg: float
    face: CanonicalFace


class Tracker(Protocol):
    """Follows the faces of one tile through its frames."""

    def detect(self, pixels: numpy.ndarray, time_ms: int) -> list[Face]:
        """Return the faces in the RGB `pixels` of the frame at `time_ms`, later than the frame before."""
        ...

    def count(self, pixels: numpy.ndarray) -> int:
        """Return how many faces the detector alone finds in the RGB `pixels`, measured or not."""
        ...

    def close(self) -> None:
        """Free the tracker."""
        ...


def eye_offset(points: numpy.ndarray) -> Pair:
    """Return how far the irises are along and across their eyes from the middle of the corners, in eye widths.

    `points` are the mesh in pixels. Along is from the corner on an upright face's image left toward the other one,
    across is toward the chin. Both eyes' offsets are summed and divided by their summed widths, corner to corner.
    NaN when no eye's corners are apart.
    """
    along = across = width = 0.0
    for iris, left, right in EYES:
        line = points[right, :2] - points[left, :2]
        length = float(numpy.linalg.norm(line))
        if not length:
            continue
        (ux, uy), (dx, dy) = line / length, points[iris, :2] - (points[left, :2] + points[right, :2]) / 2
        along, across, width = along + dx * ux + dy * uy, across + dy * ux - dx * uy, width + length
    return (float(along / width), float(across / width)) if width else (numpy.nan, numpy.nan)


def mouth_aspect(points: numpy.ndarray) -> float:
    """Return the inner lips' opening over the width of the mouth, of a mesh in pixels; NaN for a mouth of no width."""
    top, bottom, left, right = points[list(MOUTH), :2]
    width = float(numpy.linalg.norm(right - left))
    return float(numpy.linalg.norm(bottom - top)) / width if width else numpy.nan


def thinned(pixels: numpy.ndarray, width: int) -> numpy.ndarray:
    """Return the brightness, 0 to 1, of every n-th pixel of `pixels`, n the whole stride nearest to `width` across."""
    stride = max(1, round(pixels.shape[1] / width))
    return pixels[::stride, ::stride].mean(axis=2) / numpy.iinfo(pixels.dtype).max


def rows_of(faces: Sequence[Face], counted: int, motion: float, region: Box, fit: Fit) -> list[list[float]]:
    """Return the rows of `COLUMNS` of a tile, `region` in the video, with `faces` measured and `counted` found.

    The rows are in the model's order. With no face measured, the one row has the counts and the motion alone. The
    tile is the camera's picture that `fit` fits the heads in.

    Raises:
        ValueError: when the model's mesh or blendshapes are not the ones the columns name.
    """
    n_faces = float(max(counted, len(faces)))
    if not faces:
        return [[0.0, n_faces, motion] + [numpy.nan] * len(MEASURES)]
    return [[1.0, n_faces, motion, *_measures(face, region, fit)] for face in faces]


def _measures(face: Face, region: Box, fit: Fit) -> list[float]:
    points, scores = face
    if points.shape != (MESH, 3) or set(scores) != set(BLENDSHAPES):
        raise ValueError(f"the model gave a mesh of {points.shape} and the blendshapes {sorted(scores)}")
    head = fit_pose(points[:, :2] * region[2:], region[2:], fit.long_side_fov_deg, fit.face)
    pixels = in_video(points[:, :2], (1, 1), region)
    corner = pixels.min(axis=0)
    box = [*corner, *(pixels.max(axis=0) - corner)]
    row = [*head, *box, *eye_offset(pixels), mouth_aspect(pixels), *(scores[n] for n in BLENDSHAPES)]
    return [float(v) for v in row]


class StubTracker:
    """The fake stack's tracker: one face made from the digest of the pixels, none in a black tile."""

    def detect(self, pixels: numpy.ndarray, time_ms: int) -> list[Face]:  # noqa: ARG002 - a Tracker
        """Return the face of `pixels`."""
        if not pixels.any():
            return []
        rng = numpy.random.default_rng(int.from_bytes(hashlib.sha256(pixels.tobytes()).digest()[:8], "big"))
        scores = dict(zip(BLENDSHAPES, rng.random(len(BLENDSHAPES)).tolist(), strict=True))
        return [Face(rng.random((MESH, 3)), scores)]

    def count(self, pixels: numpy.ndarray) -> int:
        """Return 1, or 0 for a black tile."""
        return int(pixels.any())

    def close(self) -> None:
        """Free nothing."""


class StubModel:
    """The fake stack's model."""

    face = stub_face()

    def tracker(self, settings: Mapping[str, Any]) -> Tracker:  # noqa: ARG002 - as `Landmarker.tracker`
        """Return a new stub tracker."""
        return StubTracker()


class _LandmarkerTracker:
    """A Face Landmarker in video mode, and its face detector on its own."""

    def __init__(self, landmarker: Any, detector: Any, image: Any) -> None:  # noqa: ANN401 - mediapipe objects
        self._landmarker, self._detector, self._image = landmarker, detector, image

    def detect(self, pixels: numpy.ndarray, time_ms: int) -> list[Face]:
        """Return the faces the landmarker finds."""
        found = self._landmarker.detect_for_video(self._image(numpy.ascontiguousarray(pixels)), time_ms)
        return [
            Face(
                numpy.array([(p.x, p.y, p.z) for p in mesh], dtype=numpy.float64),
                {c.category_name: c.score for c in shapes},
            )
            for mesh, shapes in zip(found.face_landmarks, found.face_blendshapes, strict=True)
        ]

    def count(self, pixels: numpy.ndarray) -> int:
        """Return how many faces the detector finds."""
        return len(self._detector.detect(self._image(numpy.ascontiguousarray(pixels))).detections)

    def close(self) -> None:
        """Free the landmarker and the detector."""
        self._landmarker.close()
        self._detector.close()


def check_release(task: str) -> None:
    """Refuse any installed `mediapipe` but `RELEASE` for `task`.

    Raises:
        RuntimeError: another release is installed, or none is.
    """
    try:
        found = importlib.metadata.version("mediapipe")
    except importlib.metadata.PackageNotFoundError:
        found = "none"
    if found != RELEASE:
        raise RuntimeError(
            f"{task} runs on mediapipe {RELEASE} only, and this env has {found}: later releases send "
            f"usage figures to Google. {RELEASE} has no wheel for Linux on aarch64, so the task does not run there"
        )


def tensor_types(network: bytes) -> Iterator[str]:
    """Yield the dtype of each input and output of a `.tflite` network."""
    from mediapipe.tasks.metadata import schema_py_generated as schema  # noqa: PLC0415 - loads with the model

    names = {value: name.lower() for name, value in vars(schema.TensorType).items() if isinstance(value, int)}
    graph = schema.Model.GetRootAs(network, 0).Subgraphs(0)
    for tensor in (*graph.InputsAsNumpy(), *graph.OutputsAsNumpy()):
        yield names[graph.Tensors(tensor).Type()]


def computed(path: str) -> Iterator[str]:
    """Yield the dtype of each input and output of each network in the bundle at `path`."""
    with zipfile.ZipFile(path) as bundle:
        for name in (n for n in bundle.namelist() if n.endswith(".tflite")):
            yield from tensor_types(bundle.read(name))


class Landmarker:
    """The Face Landmarker bundle at its pinned commit, from which trackers are made."""

    def __init__(self, model: Mapping[str, Any], dtype: str) -> None:
        """Fetch the bundle of the hub model `model` (`id`, `identity` a 40-hex commit).

        Raises:
            RuntimeError: as `check_release`.
            PrecisionMismatch: a network of the bundle does not compute in `dtype`.
        """
        import huggingface_hub  # noqa: PLC0415 - loads with the model

        check_release("video.face_landmarks")

        self._path = huggingface_hub.hf_hub_download(model["id"], MODEL_FILE, revision=model["identity"])
        check_precision(computed(self._path), dtype, str(model["id"]))
        with zipfile.ZipFile(self._path) as bundle:
            self.face = canonical_face(bundle.read(GEOMETRY_FILE))

    def tracker(self, settings: Mapping[str, Any]) -> Tracker:
        """Return a new landmarker in video mode under `settings`; it smooths its values only for `num_faces` 1."""
        import mediapipe  # noqa: PLC0415 - loads with the model
        from mediapipe.tasks.python import BaseOptions, vision  # noqa: PLC0415 - as above

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self._path),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=settings["num_faces"] or PROPOSED,
            min_face_detection_confidence=settings["min_face_detection_confidence"],
            min_face_presence_confidence=settings["min_face_presence_confidence"],
            min_tracking_confidence=settings["min_tracking_confidence"],
            output_face_blendshapes=True,
        )
        with zipfile.ZipFile(self._path) as bundle:
            finder = vision.FaceDetectorOptions(
                base_options=BaseOptions(model_asset_buffer=bundle.read(DETECTOR_FILE)),
                min_detection_confidence=settings["min_face_detection_confidence"],
            )

        def image(pixels: numpy.ndarray) -> Any:  # noqa: ANN401 - a mediapipe image
            return mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=pixels)

        landmarker = vision.FaceLandmarker.create_from_options(options)
        return _LandmarkerTracker(landmarker, vision.FaceDetector.create_from_options(finder), image)


@dataclass(frozen=True)
class State:
    """A loaded backend: the model trackers are made from, and the frame reader."""

    model: Any  # noqa: ANN401 - a StubModel or a Landmarker
    frames: StubFrames | PyAvFrames


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model`, a pinned hub model, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
        RuntimeError: `mediapipe` is not the release `RELEASE`.
        PrecisionMismatch: as `Landmarker`.
    """
    model = init_model(init, _INIT_KEYS, "mediapipe")
    return (
        State(StubModel(), StubFrames())
        if model is None
        else State(Landmarker(model, str(init["dtype"])), PyAvFrames())
    )


class _Tracks:
    """The trackers of one item, and the row each sample gives."""

    def __init__(self, model: Any, settings: Mapping[str, Any]) -> None:  # noqa: ANN401 - as `State.model`
        self._model, self._settings = model, settings
        self._held: dict[Any, Tracker] = {}
        self._before: dict[Any, tuple[int, numpy.ndarray]] = {}
        self._last_ms = -1
        self._frame_ns = -1
        self.rows = Rows()
        self.over: set[int] = set()
        """The times of the frames in which a tile had more faces than `num_faces`."""

    def visit(self, sample: Sample, pixels: numpy.ndarray) -> None:
        """Measure one tile in one frame; a frame's time is at least 1 ms after the one before."""
        key = (sample.place.tile, sample.place.box)
        if key not in self._held:
            self._held[key] = self._model.tracker(self._settings)
        if sample.start_ns != self._frame_ns:
            self._frame_ns = sample.start_ns
            self._last_ms = max(round(1000 * sample.start_ns / NS_PER_S), self._last_ms + 1)
        faces = self._held[key].detect(pixels, self._last_ms)
        counted = self._held[key].count(pixels)
        fit = Fit(self._settings["long_side_fov_deg"], self._model.face)
        self.rows.add(*rows_of(faces, counted, self._motion(key, sample.at, pixels), sample.region, fit))
        if counted > (self._settings["num_faces"] or PROPOSED):
            self.over.add(sample.start_ns)
        if sample.last:
            self._held.pop(key).close()
            del self._before[key]

    def _motion(self, key: object, at: int, pixels: numpy.ndarray) -> float:
        """Return the mean absolute change in brightness, 0 to 1, since the frame before; NaN if `key` was not in it."""
        small = thinned(pixels, self._settings["motion_width"])
        before, held = self._before.get(key, (None, small))
        self._before[key] = (at, small)
        return float(numpy.abs(small - held).mean()) if before == at - 1 else numpy.nan

    def close(self) -> None:
        """Free every tracker."""
        for tracker in self._held.values():
            tracker.close()


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"faces": <intervals@3.0 wire form>}}` per item, or its typed fault.

    An item's note is `Analyzed.note`, with the number of frames in which a tile had more faces than the settings'
    `num_faces`, if any.
    """
    settings = params["backend_params"]["settings"]
    sampling = Sampling(params["fps"], settings["max_fps"], settings["tile_width"])
    notes: dict[str, dict[str, Any]] = {}

    def measure(item: dict[str, Any]) -> dict[str, Any]:
        video = item["inputs"]["video"]
        with contextlib.closing(_Tracks(state.model, settings)) as tracks:
            found = each(state.frames, video, item["inputs"]["tiles"], sampling, tracks.visit)
        notes[item["id"]] = found.note(BACKEND, {OVER: len(tracks.over)} if tracks.over else {})
        return {"faces": found.wire(COLUMNS, tracks.rows, video["anchor"]["clock_id"])}

    return noted(items, per_item(items, injected(params), measure, ("faces",)), notes)
