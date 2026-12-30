"""Worker of backend `metrika` of `video.face_boxes`: the faces that Metrika's FaceDetector Medium finds.

`load` takes the pinned model in `init["model"]`, or `"stub": True` for the stub detector and frame reader; `handle`
takes the settings in `params["backend_params"]["settings"]`. `torch`, `onnx2torch` and `huggingface_hub` load with the
model.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy
from senselab_worker.precision import check_module

from senselab.item_faults import init_model
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.found_faces import INIT_KEYS, Face, State, StubFaces, boxes, columns_of
from senselab.video.tasks.face_boxes.parts import find

WORKER_MODULE = "senselab.video.tasks.face_boxes.metrika"
BACKEND = "metrika"
MODEL_ID = "metrika-labs/FaceDetector-medium"
MODEL_FILE = "model.onnx"
COLUMNS = columns_of(())
"""The columns of `faces` and their units; the detector gives no points."""
SIDE = 640
"""The side of the square picture the model was made for."""
STRIDES, ANCHORS = (8, 16, 32), 2
"""The pixels between two places of each of the model's three grids, and its boxes at each place."""
MIDDLE, SPREAD = 127.5, 128.0
"""What the model's pixel values are taken less, and then divided by."""


class Medium:
    """The detector, a network that takes a picture and gives the scores of its three grids, then their boxes."""

    def __init__(self, net: Callable[[Any], Sequence[Any]], device: str) -> None:
        """Run `net` on `device`."""
        import torch  # noqa: PLC0415 - loads with the model

        self._net, self._device = net, torch.device(device)
        grids = []
        for stride in STRIDES:
            along = torch.arange(0, SIDE, stride, dtype=torch.float32)
            down, right = torch.meshgrid(along, along, indexing="ij")
            place = torch.stack([right, down, torch.full_like(right, stride)], -1)
            grids.append(place.reshape(-1, 3).repeat_interleave(ANCHORS, 0))
        self._places = torch.cat(grids).to(self._device)

    @classmethod
    def pinned(cls, model: Mapping[str, Any], device: str, dtype: str) -> "Medium":
        """Return the detector with the weights of the hub model `model` (`id`, `identity` a 40-hex commit).

        Raises:
            PrecisionMismatch: the model does not compute in `dtype`.
        """
        import huggingface_hub  # noqa: PLC0415 - loads with the model
        import onnx2torch  # noqa: PLC0415 - as above

        net = onnx2torch.convert(huggingface_hub.hf_hub_download(model["id"], MODEL_FILE, revision=model["identity"]))
        check_module(net, dtype, str(model["id"]))
        return cls(net.to(device).eval(), device)

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:
        """Return the boxes that reach `score_threshold` in the RGB `pixels`, several to a face."""
        import torch  # noqa: PLC0415 - loads with the model

        height, width = pixels.shape[:2]
        scale = SIDE / max(height, width)
        size = [max(1, int(side * scale)) for side in (height, width)]
        with torch.inference_mode():
            given = torch.from_numpy(numpy.ascontiguousarray(pixels)).to(self._device).permute(2, 0, 1)[None].float()
            picture = torch.zeros((1, 3, SIDE, SIDE), device=self._device)
            picture[..., : size[0], : size[1]] = torch.nn.functional.interpolate(given, size=size, mode="bilinear")
            out = [part.reshape(-1, part.shape[-1]) for part in self._net((picture - MIDDLE) / SPREAD)]
            scores, sides = torch.cat(out[: len(STRIDES)])[:, 0], torch.cat(out[len(STRIDES) :])
            taken = scores >= settings["score_threshold"]
            middle, stride = self._places[taken][:, :2], self._places[taken][:, 2:]
            before, after = (sides[taken] * stride / scale).split(2, 1)
            placed = torch.cat([middle / scale - before, before + after], 1).cpu().numpy()
            return [Face(box, score) for box, score in zip(placed, scores[taken].tolist(), strict=True)]


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model`, a pinned hub model, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
        PrecisionMismatch: as `Medium.pinned`.
    """
    model = init_model(init, INIT_KEYS, BACKEND)
    if model is None:
        return State(StubFaces(0), StubFrames())
    return State(Medium.pinned(model, str(init["device"]), str(init["dtype"])), PyAvFrames())


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"faces": <intervals@3.0 wire form>}}` per item, or its typed fault."""
    return boxes(state, items, params, BACKEND, find, COLUMNS)
