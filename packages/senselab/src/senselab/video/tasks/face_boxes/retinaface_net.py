"""RetinaFace with a ResNet-50, as a torch module whose weights have the names of the published file.

The network is that of https://github.com/biubug6/Pytorch_Retinaface at b984b4b775b2c4dced95c1eadd195a5c7d32a60b, MIT
License, Copyright (c) 2019. `torch` and `torchvision` load with the module.
"""

from typing import Any

import torch
import torchvision
from torch import nn

WIDTH = 256
"""The channels of each feature map that faces are found in."""
STAGES = {"layer2": 512, "layer3": 1024, "layer4": 2048}
"""The stages of the ResNet-50 that are read, and their channels."""
BOXES = 2
"""The boxes at each place of a feature map."""
HEADS = {"BboxHead": 4, "ClassHead": 2, "LandmarkHead": 10}
"""The numbers that each head gives for a box: its place, its two classes, and five points."""


def _conv(given: int, size: int, channels: int = WIDTH, last: bool = False) -> nn.Sequential:
    """A convolution of `size` that keeps the picture's size, and its norm; then a ReLU, but for the `last`."""
    layers = [nn.Conv2d(given, channels, size, padding=size // 2, bias=False), nn.BatchNorm2d(channels)]
    return nn.Sequential(*layers, *([] if last else [nn.ReLU()]))


def _context() -> nn.ModuleDict:
    """The block that looks at a place with its surroundings, in three widths."""
    half, quarter = WIDTH // 2, WIDTH // 4
    return nn.ModuleDict(
        {
            "conv3X3": _conv(WIDTH, 3, half, last=True),
            "conv5X5_1": _conv(WIDTH, 3, quarter),
            "conv5X5_2": _conv(quarter, 3, quarter, last=True),
            "conv7X7_2": _conv(quarter, 3, quarter),
            "conv7x7_3": _conv(quarter, 3, quarter, last=True),
        }
    )


def network() -> nn.ModuleDict:
    """Return the layers, without weights."""
    resnet = torchvision.models.resnet50(weights=None)
    levels = range(1, len(STAGES) + 1)
    inward = {f"output{n}": _conv(channels, 1) for n, channels in zip(levels, STAGES.values(), strict=True)}
    return nn.ModuleDict(
        {
            "body": nn.ModuleDict({n: layer for n, layer in resnet.named_children() if n not in ("avgpool", "fc")}),
            "fpn": nn.ModuleDict({**inward, "merge1": _conv(WIDTH, 3), "merge2": _conv(WIDTH, 3)}),
            **{f"ssh{n}": _context() for n in levels},
            **{
                name: nn.ModuleList(nn.ModuleDict({"conv1x1": nn.Conv2d(WIDTH, BOXES * of, 1)}) for _ in levels)
                for name, of in HEADS.items()
            },
        }
    )


def forward(net: Any, picture: torch.Tensor) -> list[torch.Tensor]:  # noqa: ANN401 - `network()`, whose layers are not typed
    """Return what each head of `HEADS` gives for `picture` `(1, 3, height, width)`: a row for each box."""
    stages, x = [], picture
    for name, layer in net["body"].items():
        x = layer(x)
        if name in STAGES:
            stages.append(x)
    fpn = net["fpn"]
    maps = [fpn[f"output{n}"](stage) for n, stage in enumerate(stages, 1)]
    for n in (1, 0):
        larger = nn.functional.interpolate(maps[n + 1], size=maps[n].shape[2:], mode="nearest")
        maps[n] = fpn[f"merge{n + 1}"](maps[n] + larger)
    seen = []
    for n, x in enumerate(maps, 1):
        block = net[f"ssh{n}"]
        wider = block["conv5X5_1"](x)
        widest = block["conv7x7_3"](block["conv7X7_2"](wider))
        seen.append(torch.cat([block["conv3X3"](x), block["conv5X5_2"](wider), widest], 1).relu())
    return [
        torch.cat([head["conv1x1"](x).permute(0, 2, 3, 1).reshape(-1, of) for head, x in zip(net[name], seen)])
        for name, of in HEADS.items()
    ]
