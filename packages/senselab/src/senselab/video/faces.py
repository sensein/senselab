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


def by_size(sizes: Sequence[float], face: str) -> list[int]:
    """Return the positions in `sizes` of the faces to measure, the largest first: every one with `ALL`, else one."""
    order: list[int] = numpy.argsort(-numpy.asarray(sizes, dtype=numpy.float64), kind="stable").tolist()
    return order if face == ALL else order[:1]


def several(backend: str, table: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the note that some tile had more than one face in so many frames of the wire form `table`; none for 0."""
    counts = numpy.asarray(table["values"])[:, list(table["value_names"]).index("n_faces")]
    frames = numpy.unique(numpy.asarray(table["start_ns"])[counts > 1]).size
    return [validation(backend, {SEVERAL: int(frames)})] if frames else []
