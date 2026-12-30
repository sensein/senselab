"""The worker of `video.face_embeddings` in this process, with a model that finds `COUNTS` faces per frame."""

from collections.abc import Iterator, Mapping
from typing import Any

import numpy
from senselab.multimodal.frames import StubFrames
from senselab.video.found_faces import Face
from senselab.video.tasks.face_embeddings import sface
from senselab_core.kernel.wire import wire_form

COUNTS = (0, 1, 3)
"""The faces in the first frames looked at; the later ones have none."""


class Counted:
    """A model that finds as many faces as `COUNTS` says, side by side."""

    def __init__(self) -> None:
        """Start at the first frame."""
        self._counts: Iterator[int] = iter(COUNTS)

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:  # noqa: ARG002 - a Model
        """Return the faces of the next frame, each larger than the one before."""
        boxes = [[4 * k, 0, 2, 2 + k, *[4 * k, 1, 4 * k + 2, 2] * 2, 4 * k, 2] for k in range(next(self._counts, 0))]
        return [Face(numpy.array(box, dtype=numpy.float32), 0.9) for box in boxes]

    def embed(self, pixels: numpy.ndarray, face: Face) -> numpy.ndarray:  # noqa: ARG002 - as above
        """Return a vector along the axis of the face's height."""
        vector = numpy.zeros(sface.SIZE, dtype=numpy.float32)
        vector[int(face.placed[3])] = 1
        return vector


def load(init: dict[str, Any]) -> sface.State:  # noqa: ARG001 - a worker's load
    """Return the state of the real worker with this model."""
    return sface.State(Counted(), StubFrames(), "counted")


def handle(state: sface.State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return what the real worker gives, which reads wire forms where a worker in this process is given values."""
    wired = [{**item, "inputs": {port: wire_form(value) for port, value in item["inputs"].items()}} for item in items]
    return sface.handle(state, wired, params)
