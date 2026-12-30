"""Worker of backend `emotieff` of `video.facial_affect`: an `intervals@3.0` row per face, tile and analyzed frame.

`load` takes the pinned ONNX file in `init["model"]` and Metrika's face detector, the companion `DETECTOR`, or
`"stub": True` for stubs of both and of the frame reader; `handle` takes the finder's settings in
`params["backend_params"]["settings"]`. `torch`, `torchvision`'s PIL, `onnx2torch` and `huggingface_hub` load with the
models.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.precision import check_module

from senselab.item_faults import init_companion, per_item
from senselab.multimodal.frame_notes import noted
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.url_files import staged
from senselab.video.found_faces import BOX, Detector, Face, columns_of, drawn, rows_of
from senselab.video.tasks.face_boxes.metrika import Medium
from senselab.video.tasks.face_boxes.parts import find
from senselab.video.tile_frames import Rows, Sample, Sampling, each

WORKER_MODULE = "senselab.video.tasks.facial_affect.emotieff"
BACKEND = "emotieff"
_COMMIT = "8de2d590c5d6174cd6c381848db64da54daff46f"
MODEL_ID = (
    f"https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/{_COMMIT}/models/affectnet_emotions/onnx/"
    "enet_b0_8_va_mtl.onnx"
)
DETECTOR = "face_detector"
"""The companion that finds the faces."""
LABELS = ("anger", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise")
"""The model's emotions, in the order of its outputs; valence and arousal follow them."""
EMOTIONS = ("neutral", "happy", "sad", "surprise", "fear", "disgust", "anger", "contempt")
"""The emotion columns, in their order."""
_SEEN = 3 + len(BOX)
"""The leading columns that say which face a row is."""
COLUMNS = {
    **dict(list(columns_of(()).items())[:_SEEN]),
    **dict.fromkeys((*EMOTIONS, "valence", "arousal"), "1"),
}
"""The columns of `affect` and their units."""
SIDE, MEAN, SPREAD = 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
"""The picture the model was trained on: its side, and ImageNet's mean and standard deviation of each channel."""
_INIT_KEYS = frozenset({"stub", "model", "companions", "device", "dtype", "array_dir"})

Score = Callable[[numpy.ndarray], Sequence[float]]
"""Returns the measures of an RGB crop of one face: the probabilities of `EMOTIONS`, then valence and arousal."""


def crop_of(box: numpy.ndarray, shape: Sequence[int]) -> tuple[int, int, int, int] | None:
    """Return the corners `(left, top, right, bottom)` of `box` (x, y, width, height) in a picture of `shape`.

    The corners are truncated to whole pixels and kept inside the picture; None when no pixel is left.
    """
    x, y, width, height = (float(value) for value in box)
    left, right = (min(max(math.trunc(v), 0), shape[1]) for v in (x, x + width))
    top, bottom = (min(max(math.trunc(v), 0), shape[0]) for v in (y, y + height))
    return (left, top, right, bottom) if right > left and bottom > top else None


class Scorer:
    """The expression model, a network that takes a batch of pictures and gives 8 logits, valence and arousal."""

    def __init__(self, net: Callable[[Any], Any], device: str) -> None:
        """Run `net` on `device`."""
        self._net, self._device = net, device

    def __call__(self, crop: numpy.ndarray) -> list[float]:
        """Return the measures of the RGB `crop`, prepared as EmotiEffLib's torch engine prepares it."""
        import torch  # noqa: PLC0415 - loads with the model
        from PIL import Image  # noqa: PLC0415 - as above

        resized = Image.fromarray(crop).resize((SIDE, SIDE), Image.Resampling.BILINEAR)
        scaled = torch.from_numpy(numpy.array(resized)).permute(2, 0, 1).float() / 255
        picture = (scaled - torch.tensor(MEAN)[:, None, None]) / torch.tensor(SPREAD)[:, None, None]
        with torch.inference_mode():
            out = self._net(picture[None].to(self._device))[0].float().cpu()
        probabilities = dict(zip(LABELS, torch.softmax(out[: len(LABELS)], 0).tolist(), strict=True))
        dimensions = [float(value) for value in out[len(LABELS) :].tolist()]
        return [probabilities[name] for name in EMOTIONS] + dimensions


class _StubFinder:
    """The fake stack's finder: the whole picture is one face, none in a black one."""

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:  # noqa: ARG002 - a Detector
        """Return the face of `pixels`."""
        height, width = pixels.shape[:2]
        return [Face(numpy.array([0.0, 0.0, width, height]), 1.0)] if pixels.any() else []


def _stub_score(crop: numpy.ndarray) -> list[float]:
    made = drawn(crop, len(EMOTIONS) + 2)
    return [*(made[: len(EMOTIONS)] / made[: len(EMOTIONS)].sum()).tolist(), *made[len(EMOTIONS) :].tolist()]


def _pinned(weights: Mapping[str, str], device: str, dtype: str) -> Scorer:
    """Return the scorer of the ONNX file `weights` (`id` its URL, `identity` its sha256), turned into torch layers."""
    import onnx2torch  # noqa: PLC0415 - loads with the model

    net = onnx2torch.convert(str(staged(weights["id"], weights["identity"])))
    check_module(net, dtype, weights["id"])
    return Scorer(net.to(device).eval(), device)


@dataclass(frozen=True)
class State:
    """A loaded backend: the face finder, the expression model and the frame reader."""

    finder: Detector
    score: Score
    frames: StubFrames | PyAvFrames


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model`, the file at a URL pinned by its sha256, the companion `DETECTOR`, `device` and `dtype`, or
    `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model or companion that is not pinned, or both `stub` and `model`.
    """
    unknown = sorted(init.keys() - _INIT_KEYS)
    model = init.get("model")
    if unknown or (init.get("stub") and model is not None):
        raise ValueError(f"{BACKEND} init takes {sorted(_INIT_KEYS)} and `stub` or `model`, got {unknown or 'both'}")
    if init.get("stub"):
        return State(_StubFinder(), _stub_score, StubFrames())
    if not model or model.get("source") != "url" or "dtype" not in init:
        raise ValueError(f"{BACKEND} loads a file at a URL in a stated dtype, got {model!r}")
    weights = init_companion({"companions": {"model": model}}, "model", BACKEND)
    device, dtype = str(init["device"]), str(init["dtype"])
    finder = Medium.pinned(init_companion(init, DETECTOR, BACKEND), device, dtype)
    return State(finder, _pinned(weights, device, dtype), PyAvFrames())


def _faces(state: State, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[tuple[Face, list[float]]]:
    """Return each face of a tile with its measures; the face's box is that of the crop it was read from."""
    read = []
    for face in find(state.finder, pixels, settings):
        if (corners := crop_of(face.placed[: len(BOX)], pixels.shape)) is None:
            continue
        left, top, right, bottom = corners
        box = numpy.array([left, top, right - left, bottom - top], dtype=float)
        read.append((face._replace(placed=box), list(state.score(pixels[top:bottom, left:right]))))
    return read


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"affect": <intervals@3.0 wire form>}}` per item, or its typed fault."""
    settings = params["backend_params"]["settings"]
    sampling = Sampling(params["fps"], settings["max_fps"], settings["tile_width"])

    notes: dict[str, dict[str, Any]] = {}

    def measure(item: dict[str, Any]) -> dict[str, Any]:
        video, rows = item["inputs"]["video"], Rows()

        def visit(sample: Sample, pixels: numpy.ndarray) -> None:
            read = _faces(state, pixels, settings)
            placed = rows_of([face for face, _ in read], pixels.shape, sample.region, columns_of(()))
            blank = [numpy.nan] * (len(COLUMNS) - _SEEN)
            measures = [measured for _, measured in read] or [blank]
            rows.add(*(row[:_SEEN] + measured for row, measured in zip(placed, measures, strict=True)))

        found = each(state.frames, video, item["inputs"]["tiles"], sampling, visit)
        notes[item["id"]] = found.note(BACKEND)
        return {"affect": found.wire(COLUMNS, rows, video["anchor"]["clock_id"])}

    return noted(items, per_item(items, injected(params), measure, ("affect",)), notes)
