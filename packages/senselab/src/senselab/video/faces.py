"""Which of the faces found in a tile are measured, and the note that a tile had several.

Imports are numpy and `senselab_worker`, so a worker's env needs nothing else.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy
from senselab_worker.notes import validation

FACES = "senselab.video.faces"
"""This module, which a worker that imports it is given the source of."""
TRACKED, LARGEST, ALL = "tracked", "largest", "all"
"""The faces to measure: the one a tracker follows, the largest in each frame, or each."""
SEVERAL = "frames_with_several_faces"
"""The name of the note's count: the frames in which some tile had more than one face. In them the landmarks and the
affect of a tile can be of two people, as each task has its own default choice of face."""


def by_size(sides: Sequence[Sequence[float]] | numpy.ndarray, face: str) -> list[int]:
    """Return the positions in `sides` of the faces to measure, the largest first: every one with `ALL`, else one.

    `sides` has the width and height in pixels of the box of each face. The size of a face is its longer side, which
    a box and the square around it have in common.
    """
    longer = numpy.asarray(sides, dtype=numpy.float64).reshape(-1, 2).max(axis=1)
    order: list[int] = numpy.argsort(-longer, kind="stable").tolist()
    return order if face == ALL else order[:1]


def several(backend: str, table: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the note that some tile had more than one face in so many frames of the wire form `table`.

    There is none for 0 frames, nor for an absent form.
    """
    if "values" not in table:
        return []
    counts = numpy.asarray(table["values"])[:, list(table["value_names"]).index("n_faces")]
    frames = numpy.unique(numpy.asarray(table["start_ns"])[counts > 1]).size
    return [validation(backend, {SEVERAL: int(frames)})] if frames else []
