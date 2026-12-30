"""The search for faces in a tile, whole and in its overlapping parts, by the workers whose settings have `parts`."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy

from senselab.video.found_faces import BOX, Detector, Face, overlap, shares

PARTS = "senselab.video.tasks.face_boxes.parts"
"""This module, which a worker that imports it is given the source of."""


def windows(shape: Sequence[int], settings: Mapping[str, Any]) -> Iterator[tuple[slice, slice]]:
    """Yield the rows and columns of a tile of `shape`: all of it, then of each of its parts, evenly spread."""
    yield slice(None), slice(None)
    parts = settings["parts"]
    if parts == 1:
        return
    sides = [max(1, round(side * settings["part_share"])) for side in shape[:2]]
    starts = [[round((whole - side) * n / (parts - 1)) for n in range(parts)] for whole, side in zip(shape, sides)]
    for down in starts[0]:
        for right in starts[1]:
            yield slice(down, down + sides[0]), slice(right, right + sides[1])


def find(model: Detector, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:
    """Return the faces of a tile, best score first, each once.

    Of two boxes that overlap by more than `face_overlap`, or share more than `face_share` of the smaller one, the one
    with the lower score is left out.
    """
    found = []
    for down, right in windows(pixels.shape, settings):
        corner = numpy.array([right.start or 0, down.start or 0])
        for face in model.detect(pixels[down, right], settings):
            placed = face.placed.copy()
            placed[:2] += corner
            placed[len(BOX) :] += numpy.resize(corner, len(placed) - len(BOX))
            if (placed[2 : len(BOX)] > 0).all():
                found.append(face._replace(placed=placed))
    found.sort(key=lambda face: -face.score)
    boxes, left = numpy.array([face.placed[: len(BOX)] for face in found]), numpy.arange(len(found))
    kept = []
    while len(left):
        best, left = left[0], left[1:]
        kept.append(found[best])
        one, others = boxes[best], boxes[left]
        same = (overlap(one, others) > settings["face_overlap"]) | (shares(one, others) > settings["face_share"])
        left = left[~same]
    return kept
