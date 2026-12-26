"""A worker of `video.describe_scene` over the stub frames whose model gives no valid reply about one frame."""

from collections.abc import Mapping
from typing import Any

import numpy
from senselab.multimodal.frames import StubFrames
from senselab.video.tasks.describe_scene import describe
from stub_crop_fixture import wired

UNREADABLE = 1
"""The index in a video of `synth_video` of the frame that gets no valid reply."""
BLUE_PER_FRAME = 7
"""How much the first blue value grows from one frame of `synth_video` to the next, from 0."""


class Describer(describe.StubDescriber):
    """The stub model, but for a frame of index `UNREADABLE`: neither the first reply nor the repair is valid."""

    def reply(self, prompt: str, image: numpy.ndarray | None, params: Mapping[str, Any]) -> describe.Reply:
        """Return the stub's description of `image`; a repair and the unreadable frame get no JSON."""
        if image is None or image[0, 0, 2] == UNREADABLE * BLUE_PER_FRAME:
            return describe.Reply("I cannot say.", cut_off=False)
        return super().reply(prompt, image, params)


def load(init: Mapping[str, Any]) -> Describer:  # noqa: ARG001 - the model needs nothing
    """Return the model."""
    return Describer()


def handle(state: Describer, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Describe the first frame of each item's video."""
    return describe.describe_items("canned", state, StubFrames(), wired(items), params)
