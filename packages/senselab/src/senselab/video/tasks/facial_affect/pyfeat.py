"""Worker of backend `pyfeat` of `video.facial_affect`: an `intervals@3.0` row per tile and analyzed frame.

`load` takes the pinned multitask model in `init["model"]`, or `"stub": True` for the stub model and frame reader, and
builds it at once beside the face detector, the companion `DETECTOR`; `handle` takes the settings in
`params["backend_params"]["settings"]`. `torch`, `feat` and `huggingface_hub` load with the model.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.precision import check_module

from senselab.item_faults import init_companion, init_model, per_item
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.stand_ins import stand_in
from senselab.video.faces import LARGEST, by_size, several
from senselab.video.tile_frames import Rows, Sample, Sampling, each
from senselab.video.tile_rows import Box, in_video, lengths_in_video

WORKER_MODULE = "senselab.video.tasks.facial_affect.pyfeat"
BACKEND = "pyfeat"
MODEL_ID = "py-feat/face_multitask_v2"
MODEL_FILE = "face_multitask_v28.safetensors"
DETECTOR = "face_detector"
"""The companion that finds the faces."""
DETECTOR_FILE = "model.safetensors"
EMOTIONS = ("Neutral", "Happy", "Sad", "Surprise", "Fear", "Disgust", "Anger")
"""The model's emotions, in its order; their columns are in lower case."""
ACTION_UNITS = tuple(f"AU{n:02d}" for n in (1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 17, 20, 23, 24, 25, 26, 28, 43))
"""The model's facial action units, in its order."""
_BOX = ("FaceRectX", "FaceRectY", "FaceRectWidth", "FaceRectHeight")
_ANGLES = {
    "Pitch": "head_pitch",
    "Yaw": "head_yaw",
    "Roll": "head_roll",
    "gaze_pitch": "gaze_pitch",
    "gaze_yaw": "gaze_yaw",
}
DETECTED = ("FaceScore", *_BOX, *_ANGLES, *EMOTIONS, "valence", "arousal", *ACTION_UNITS)
"""The columns read from py-feat's table of faces: the box in pixels, the angles in radians."""
COLUMNS = {
    **dict.fromkeys(("face_present", "n_faces", "face", "face_score"), "1"),
    **dict.fromkeys(("face_x", "face_y", "face_width", "face_height"), "px"),
    **dict.fromkeys(_ANGLES.values(), "deg"),
    **dict.fromkeys((*(e.lower() for e in EMOTIONS), "valence", "arousal", *ACTION_UNITS), "1"),
}
"""The columns of `affect` and their units."""
_INIT_KEYS = frozenset({"stub", "model", "companions", "device", "dtype", "array_dir"})


def stand_in_for_torchcodec() -> None:
    """Give `feat` the name it imports from torchcodec, which the env leaves out: the worker decodes no file with it."""
    stand_in("torchcodec")
    stand_in("torchcodec.decoders", VideoDecoder=None)


def check_names(emotions: Sequence[str], action_units: Sequence[str]) -> None:
    """Check that the weights score the emotions and action units the columns name, in their order.

    Raises:
        ValueError: when they do not.
    """
    given, declared = [*emotions, *action_units], [*EMOTIONS, *ACTION_UNITS]
    if given != declared:
        raise ValueError(f"the weights score {given}, the columns name {declared}")


def batch_of(shape: Sequence[int], settings: Mapping[str, Any]) -> int:
    """Return how many crops of `shape` (height, width) are one batch: at least 1, else within both bounds."""
    return max(1, min(int(settings["batch_size"]), int(settings["batch_pixels"]) // (shape[0] * shape[1])))


def rows_of(found: numpy.ndarray, shape: tuple[int, ...], region: Box, face: str) -> list[list[float]]:
    """Return the rows of `COLUMNS` of a crop of `shape` (height, width), `region` in the video, with faces `found`.

    `found` has a row of `DETECTED` per face, one of no box when there is none. `face` is `LARGEST` or `ALL`, as
    `by_size`; with no face the one row has no measures.
    """
    box = [DETECTED.index(n) for n in _BOX]
    faces = found[numpy.isfinite(found[:, box]).all(axis=1)]
    if not len(faces):
        return [[0.0, 0.0] + [numpy.nan] * (len(COLUMNS) - 2)]
    taken = faces[by_size(faces[:, box[2:]], face)].astype(numpy.float64)
    size = (shape[1], shape[0])
    taken[:, box[:2]] = in_video(taken[:, box[:2]], size, region)
    taken[:, box[2:]] = lengths_in_video(taken[:, box[2:]], size, region)
    angles = [DETECTED.index(n) for n in _ANGLES]
    taken[:, angles] = numpy.degrees(taken[:, angles])
    return [[1.0, float(len(faces)), float(rank), *row] for rank, row in enumerate(taken.tolist())]


class StubModel:
    """The fake stack's model: one face made from the digest of the crop, none in a black one."""

    def detect(self, crops: list[numpy.ndarray], settings: Mapping[str, Any]) -> list[numpy.ndarray]:  # noqa: ARG002
        """Return the faces of each crop."""
        return [self._face(crop) if crop.any() else numpy.empty((0, len(DETECTED))) for crop in crops]

    @staticmethod
    def _face(crop: numpy.ndarray) -> numpy.ndarray:
        seed = int.from_bytes(hashlib.sha256(crop.tobytes()).digest()[:8], "big")
        return numpy.random.default_rng(seed).random((1, len(DETECTED)))


class Detector:
    """py-feat's `Detectorv2`: RetinaFace and the multitask model at their pinned commits, with no identity model."""

    def __init__(self, model: Mapping[str, Any], detector: Mapping[str, str], device: str, dtype: str) -> None:
        """Fetch the weights of `model` and of `detector`, each an `id` and its 40-hex commit `identity`, and load them.

        py-feat's own constructor fetches its weights by ref and loads an identity model, so its parts are put
        together here.

        Raises:
            PrecisionMismatch: either model is not in `dtype`.
        """
        import huggingface_hub  # noqa: PLC0415 - loads with the model

        stand_in_for_torchcodec()
        import torch  # noqa: I001, PLC0415 - its OpenMP runtime loads before the one feat's xgboost brings
        from feat import detector_v2  # noqa: PLC0415 - as above
        from feat.face_detectors.Retinaface.Retinaface_test import Retinaface  # noqa: PLC0415 - as above
        from feat.multitask.inference import _DLIB68_IDX, CHIP_SIZE, MultitaskModel  # noqa: PLC0415 - as above
        from safetensors.torch import load_file  # noqa: PLC0415 - as above

        fetch = huggingface_hub.hf_hub_download
        weights = fetch(model["id"], MODEL_FILE, revision=model["identity"])
        faces = fetch(detector["id"], DETECTOR_FILE, revision=detector["identity"])
        self._torch, on = torch, torch.device(device)
        self._library = detector_v2
        built = detector_v2.Detectorv2.__new__(detector_v2.Detectorv2)
        torch.nn.Module.__init__(built)
        built.device, built.face_size = on, CHIP_SIZE
        built.face_detector = Retinaface(device=on, pretrained="pinned")
        built.face_detector.net.load_state_dict(load_file(faces), strict=True)
        built.face_detector.net.to(on).eval()
        built.multitask = MultitaskModel(device=on, weights_path=weights, amp=False)
        check_module(built.face_detector.net, dtype, detector["id"])
        check_module(built.multitask.model, dtype, str(model["id"]))
        built.identity_detector = None
        built._idx68 = _DLIB68_IDX.to(on)
        built.info = {"face_model": "retinaface", "multitask_model": "face_multitask_v2", "identity_model": None}
        check_names(built.multitask.emotion_names, built.multitask.au_names)
        self._detector = built

    def detect(self, crops: list[numpy.ndarray], settings: Mapping[str, Any]) -> list[numpy.ndarray]:
        """Return the faces of each crop, all of one size, that `settings` let through, as rows of `DETECTED`."""
        torch, threshold = self._torch, settings["face_detection_threshold"]
        finder = self._detector.face_detector
        finder.detection_threshold, finder.nms_threshold = threshold, settings["face_overlap"]
        self._library.EXPAND_BBOX = settings["face_margin"]  # the library takes its margin from here at each call
        batch = torch.from_numpy(numpy.stack(crops)).permute(0, 3, 1, 2).contiguous()
        none = torch.zeros(len(crops))
        placed = {
            "Image": batch,
            "Scale": torch.ones(len(crops)),
            "Padding": dict.fromkeys(("Left", "Top", "Right", "Bottom"), none),
        }
        faces = self._detector.detect_faces(batch, face_detection_threshold=threshold)
        table = self._detector.forward(faces, placed)[list(DETECTED)].to_numpy(dtype=numpy.float32)
        ends = numpy.cumsum([int(f["scores"].shape[0]) for f in faces])
        return numpy.split(table, ends[:-1])


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a `StubModel` or a `Detector`, and the frame reader."""

    model: Any
    frames: StubFrames | PyAvFrames


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model`, a pinned hub model, the companion `DETECTOR`, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model or companion that is not pinned, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "pyfeat")
    if model is None:
        return State(StubModel(), StubFrames())
    return State(
        Detector(model, init_companion(init, DETECTOR, BACKEND), str(init["device"]), str(init["dtype"])), PyAvFrames()
    )


class _Batches:
    """The rows of one item's crops, detected in batches of one size, so that no crop's pixels depend on another's."""

    def __init__(self, model: Any, settings: Mapping[str, Any], face: str) -> None:  # noqa: ANN401 - as `State.model`
        self._model, self._settings, self._face = model, settings, face
        self._held: dict[tuple[int, ...], list[tuple[int, Box, numpy.ndarray]]] = {}
        self.rows = Rows()

    def visit(self, sample: Sample, pixels: numpy.ndarray) -> None:
        """Hold one crop; detect the ones held when those of a size are a batch, or when they have many sizes."""
        group = self._held.setdefault(pixels.shape, [])
        group.append((self.held(), sample.region, pixels))
        if len(group) == batch_of(pixels.shape, self._settings) or len(self._held) > self._settings["batch_size"]:
            self.flush()

    def held(self) -> int:
        """Return how many crops are held."""
        return sum(len(group) for group in self._held.values())

    def flush(self) -> None:
        """Detect the crops held, if any, and add their rows in the order the crops came."""
        found: dict[int, list[list[float]]] = {}
        for shape, group in self._held.items():
            faces = self._model.detect([crop for *_, crop in group], self._settings)
            for (position, region, _), each_crop in zip(group, faces, strict=True):
                found[position] = rows_of(each_crop, shape, region, self._face)
        for position in sorted(found):
            self.rows.add(*found[position])
        self._held = {}


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"affect": <intervals@3.0 wire form>}}` per item, or its typed fault.

    With `params["face"]` the task's default, `LARGEST`, an item with several faces in a tile has the note `several`.
    """
    settings = params["backend_params"]["settings"]
    sampling = Sampling(params["fps"], settings["max_fps"], settings["tile_width"])

    def measure(item: dict[str, Any]) -> dict[str, Any]:
        video = item["inputs"]["video"]
        batches = _Batches(state.model, settings, params["face"])
        found = each(state.frames, video, item["inputs"]["tiles"], sampling, batches.visit)
        batches.flush()
        return {"affect": found.wire(COLUMNS, batches.rows, video["anchor"]["clock_id"])}

    results = per_item(items, injected(params), measure, ("affect",))
    for result in results:
        if (
            params["face"] == LARGEST
            and "outputs" in result
            and (note := several(BACKEND, result["outputs"]["affect"]))
        ):
            result["notes"] = note
    return results
