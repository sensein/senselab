"""The faces a detector finds in the tiles of a video, as rows: what the workers that find faces share.

A worker's env needs `av` and `numpy`.
"""

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol

import numpy
from senselab_worker.fake import injected

from senselab.item_faults import per_item
from senselab.multimodal.frame_notes import noted
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.tile_frames import Rows, Sample, Sampling, each
from senselab.video.tile_rows import Box, in_video, lengths_in_video

FOUND_FACES = "senselab.video.found_faces"
"""This module, which a worker that imports it is given the source of."""
BOX = ("face_x", "face_y", "face_width", "face_height")
SEEN = "face_height_read"
"""The column with the height of the face in the picture it was found in, in pixels of that picture."""
INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


def columns_of(points: Sequence[str]) -> dict[str, str]:
    """Return the columns of `faces` and their units, for a detector that gives `points`, in that order."""
    placed = (*BOX, SEEN, *(f"{point}_{axis}" for point in points for axis in "xy"))
    return {**dict.fromkeys(("face_present", "n_faces", "face_score"), "1"), **dict.fromkeys(placed, "px")}


class Face(NamedTuple):
    """One face the detector found: its box and points in pixels of the tile, as it gives them, and its score."""

    placed: numpy.ndarray
    """The box `(x, y, width, height)`, then `x, y` of each point."""
    score: float
    reduction: int = 1
    """How many times smaller than the tile the picture was that it was found in."""


class Detector(Protocol):
    """Finds the faces of a tile."""

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:
        """Return the faces that `settings` let through in the RGB `pixels`."""
        ...


def drawn(pixels: numpy.ndarray, count: int) -> numpy.ndarray:
    """Return `count` numbers made from the digest of `pixels`."""
    seed = int.from_bytes(hashlib.sha256(pixels.tobytes()).digest()[:8], "big")
    return numpy.random.default_rng(seed).random(count)


class StubFaces:
    """The fake stack's detector: one face made from the digest of the tile, none in a black one."""

    def __init__(self, points: int) -> None:
        """Give each face `points` points."""
        self._points = points

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:  # noqa: ARG002 - a Detector
        """Return the face of `pixels`."""
        return [Face(drawn(pixels, len(BOX) + 2 * self._points), 1.0)] if pixels.any() else []


def areas_of(one: numpy.ndarray, other: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return the area that two boxes share, and that of each; either can be an array of boxes, one to a row."""
    corners, sides = zip(*((box[..., :2], box[..., 2:4]) for box in (one.astype(float), other.astype(float))))
    ends = numpy.minimum(corners[0] + sides[0], corners[1] + sides[1])
    shared = numpy.maximum(0.0, ends - numpy.maximum(*corners)).prod(-1)
    return shared, sides[0].prod(-1), sides[1].prod(-1)


def overlap(one: numpy.ndarray, other: numpy.ndarray) -> numpy.ndarray:
    """Return the intersection of the two boxes of `areas_of` over their union."""
    shared, first, second = areas_of(one, other)
    return numpy.asarray(shared / (first + second - shared))


def shares(one: numpy.ndarray, other: numpy.ndarray) -> numpy.ndarray:
    """Return the share of the smaller of the two boxes of `areas_of` that lies in the other one."""
    shared, *areas = areas_of(one, other)
    return numpy.asarray(shared / numpy.minimum(*areas))


def rows_of(faces: Sequence[Face], shape: Sequence[int], region: Box, columns: Mapping[str, str]) -> list[list[float]]:
    """Return the rows of `columns` of a tile in which `faces` were found, in their order.

    `shape` (height, width) is the tile's as it was read, `region` its part of the video's frame. With no face, the one
    row has no measures.
    """
    if not faces:
        return [[0.0, 0.0] + [numpy.nan] * (len(columns) - 2)]
    size = (shape[1], shape[0])
    rows = []
    for found in faces:
        corner, sides, *points = found.placed.astype(numpy.float64).reshape(-1, 2)
        corner, *points = in_video(numpy.array([corner, *points]), size, region)
        box = [*corner, *lengths_in_video(sides, size, region), found.placed[3] / found.reduction]
        measured = [1.0, len(faces), found.score, *box, *numpy.ravel(points)]
        rows.append([float(value) for value in measured])
    return rows


Find = Callable[[Any, numpy.ndarray, Mapping[str, Any]], list[Face]]
"""Returns the faces that a detector finds in a tile under the settings."""


@dataclass(frozen=True)
class State:
    """A loaded backend: the detector and the frame reader."""

    detector: Detector
    frames: StubFrames | PyAvFrames


def boxes(  # noqa: PLR0913 - the three of `handle`, and what differs by backend
    state: State,
    items: list[dict[str, Any]],
    params: dict[str, Any],
    backend: str,
    found_in: Find,
    columns: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Return what `handle` does for `backend`, whose faces `found_in` finds and whose rows have `columns`."""
    settings = params["backend_params"]["settings"]
    sampling = Sampling(params["fps"], settings["max_fps"], settings["tile_width"])

    notes: dict[str, dict[str, Any]] = {}

    def measure(item: dict[str, Any]) -> dict[str, Any]:
        video, rows = item["inputs"]["video"], Rows()

        def visit(sample: Sample, pixels: numpy.ndarray) -> None:
            rows.add(*rows_of(found_in(state.detector, pixels, settings), pixels.shape, sample.region, columns))

        found = each(state.frames, video, item["inputs"]["tiles"], sampling, visit)
        notes[item["id"]] = found.note(backend)
        return {"faces": found.wire(columns, rows, video["anchor"]["clock_id"])}

    return noted(items, per_item(items, injected(params), measure, ("faces",)), notes)
