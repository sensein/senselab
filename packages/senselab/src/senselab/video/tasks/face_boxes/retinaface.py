"""Worker of backend `retinaface` of `video.face_boxes`: the faces that RetinaFace with a ResNet-50 finds.

`load` takes the pinned model in `init["model"]`, or `"stub": True` for the stub detector and frame reader; `handle`
takes the settings in `params["backend_params"]["settings"]`. `torch`, `torchvision` and `huggingface_hub` load with
the model.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy
from senselab_worker.precision import check_module

from senselab.item_faults import init_model
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.found_faces import INIT_KEYS, Face, State, StubFaces, boxes, columns_of
from senselab.video.tasks.face_boxes.parts import find

WORKER_MODULE = "senselab.video.tasks.face_boxes.retinaface"
BACKEND = "retinaface"
MODEL_ID = "akhaliq/RetinaFace-R50"
MODEL_FILE = "RetinaFace-R50.pth"
_POINTS = ("right_eye", "left_eye", "nose", "mouth_right", "mouth_left")
"""The detector's five points in its order, right and left being the person's."""
COLUMNS = columns_of(_POINTS)
"""The columns of `faces` and their units."""
SIDES = {8: (16, 32), 16: (64, 128), 32: (256, 512)}
"""The pixels between two places of each feature map, and the sides of the squares the model starts from there."""
NEAR, LARGE = 0.1, 0.2
"""The units of the model's distances, in sides of the square, and of the logarithms of its sizes."""
MEAN = (104.0, 117.0, 123.0)
"""What the model's blue, green and red are taken less."""


class Resnet50:
    """The detector: a network that takes a picture and gives the boxes, the classes and the points of its squares."""

    def __init__(self, net: Callable[[Any], Sequence[Any]], device: str) -> None:
        """Run `net` on `device`."""
        import torch  # noqa: PLC0415 - loads with the model

        self._net, self._device = net, torch.device(device)
        self._mean = torch.tensor(MEAN, device=self._device).view(3, 1, 1)

    @classmethod
    def pinned(cls, model: Mapping[str, Any], device: str, dtype: str) -> "Resnet50":
        """Return the detector with the weights of the hub model `model` (`id`, `identity` a 40-hex commit).

        The file is a pickle, of which tensors alone are read.

        Raises:
            PrecisionMismatch: the model does not compute in `dtype`.
        """
        import huggingface_hub  # noqa: PLC0415 - loads with the model
        import torch  # noqa: PLC0415 - as above

        from senselab.video.tasks.face_boxes.retinaface_net import forward, network  # noqa: PLC0415 - as above

        path = huggingface_hub.hf_hub_download(model["id"], MODEL_FILE, revision=model["identity"])
        held = torch.load(path, map_location="cpu", weights_only=True)
        net = network()
        net.load_state_dict({name.removeprefix("module."): weights for name, weights in held.items()})
        check_module(net, dtype, str(model["id"]))
        net.to(device).eval()
        return cls(lambda picture: forward(net, picture), device)

    def _squares(self, height: int, width: int) -> Any:  # noqa: ANN401 - a torch tensor
        """Return the middle and the side of each square of a picture, in the network's order."""
        import torch  # noqa: PLC0415 - loads with the model

        grids = []
        for stride, sides in SIDES.items():
            down, right = (torch.arange(-(-side // stride), device=self._device) for side in (height, width))
            y, x = torch.meshgrid((down + 0.5) * stride, (right + 0.5) * stride, indexing="ij")
            places = torch.stack([x, y], -1).reshape(-1, 1, 2).expand(-1, len(sides), 2)
            side = torch.tensor(sides, dtype=torch.float32, device=self._device).view(1, -1, 1)
            grids.append(torch.cat([places, side.expand(len(places), -1, 1)], -1).reshape(-1, 3))
        return torch.cat(grids)

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:
        """Return the boxes that reach `score_threshold` in the RGB `pixels`, several to a face."""
        import torch  # noqa: PLC0415 - loads with the model

        with torch.inference_mode():
            given = torch.from_numpy(numpy.ascontiguousarray(pixels)).to(self._device)
            placed, classes, points = self._net((given.permute(2, 0, 1).flip(0).float() - self._mean)[None])
            scores = classes.softmax(-1)[:, 1]
            taken = scores >= settings["score_threshold"]
            middle, side = self._squares(*pixels.shape[:2])[taken].split([2, 1], 1)
            moved, grown = placed[taken].split(2, 1)
            size = side * (grown * LARGE).exp()
            corner = middle + moved * NEAR * side - size / 2
            marks = middle[:, None] + points[taken].view(-1, len(_POINTS), 2) * NEAR * side[:, None]
            found = torch.cat([corner, size, marks.flatten(1)], 1).cpu().numpy()
            return [Face(face, score) for face, score in zip(found, scores[taken].tolist(), strict=True)]


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`: `model`, a pinned hub model, `device` and `dtype`, or `"stub": True`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
        PrecisionMismatch: as `Resnet50.pinned`.
    """
    model = init_model(init, INIT_KEYS, BACKEND)
    if model is None:
        return State(StubFaces(len(_POINTS)), StubFrames())
    return State(Resnet50.pinned(model, str(init["device"]), str(init["dtype"])), PyAvFrames())


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"faces": <intervals@3.0 wire form>}}` per item, or its typed fault."""
    return boxes(state, items, params, BACKEND, find, COLUMNS)
