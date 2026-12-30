"""The search for faces in a tile whole and in its parts, which several backends of `video.face_boxes` share."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy
import pytest
from senselab.video.found_faces import Face
from senselab.video.tasks.face_boxes.mediapipe_backend import MediapipeBoxesParams, MediapipeBoxesSettings
from senselab.video.tasks.face_boxes.metrika_backend import MetrikaBoxesParams, MetrikaBoxesSettings
from senselab.video.tasks.face_boxes.parts import find, windows
from senselab.video.tasks.face_boxes.retinaface_backend import RetinafaceBoxesParams, RetinafaceBoxesSettings
from senselab.video.tasks.face_boxes.settings import (
    BoxesParams,
    BoxesSettings,
    packaged_settings,
)

logic = pytest.mark.logic
SETTINGS = packaged_settings(MediapipeBoxesSettings).model_dump(mode="json")
WHOLE = (100, 200)
"""The height and width of the tile that the made detector looks at."""


class _Detector:
    """Finds what `find` gives for the picture it is given, and notes the sizes it was given."""

    def __init__(self, find: Callable[[numpy.ndarray], list[Face]]) -> None:
        self.find = find
        self.sizes: list[tuple[int, int]] = []

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[Face]:  # noqa: ARG002 - a Detector
        self.sizes.append((pixels.shape[0], pixels.shape[1]))
        return self.find(pixels)


def _face(x: float, y: float, width: float, height: float, score: float) -> Face:
    """A face with its six points in the middle of its box."""
    return Face(numpy.array([x, y, width, height, *[x + width / 2, y + height / 2] * 6]), score)


def _tile(*places: tuple[int, int]) -> numpy.ndarray:
    """A black tile with a white pixel at each `(x, y)`."""
    pixels = numpy.zeros((*WHOLE, 3), dtype=numpy.uint8)
    for x, y in places:
        pixels[y, x] = 255
    return pixels


def _small(pixels: numpy.ndarray) -> list[Face]:
    """A face of 10 x 10 around each white pixel, in a part only: the tile as a whole is too large for it."""
    if pixels.shape[:2] == WHOLE:
        return []
    return [_face(x - 5, y - 5, 10, 10, 0.5 + x / 1000) for y, x in numpy.argwhere(pixels[..., 0]).tolist()]


@logic
def test_a_small_face_is_found_in_a_part_and_placed_in_the_tile() -> None:
    """One in a corner, and one in the middle that all four parts show: each is one face, with its points."""
    detector = _Detector(_small)
    faces = find(detector, _tile((180, 90), (100, 50)), SETTINGS)
    assert detector.sizes == [WHOLE, *[(60, 120)] * 4]
    placed = sorted(face.placed.tolist() for face in faces)
    assert placed == [[95, 45, 10, 10, *[100, 50] * 6], [175, 85, 10, 10, *[180, 90] * 6]]


@logic
def test_a_piece_of_a_face_that_a_part_cuts_is_not_a_second_one() -> None:
    """Its box lies in the whole face's and overlaps it by little; the one with the better score stays."""

    def cut(pixels: numpy.ndarray) -> list[Face]:
        if pixels.shape[:2] == WHOLE:
            return [_face(60, 10, 80, 80, 0.9)]
        return [_face(90, 20, 28, 38, 0.6)] if pixels[0, 0].any() else []

    [face] = find(_Detector(cut), _tile((0, 0)), SETTINGS)
    assert face.score == 0.9
    assert len(find(_Detector(cut), _tile((0, 0)), {**SETTINGS, "face_share": 1.0})) == 2


@logic
def test_two_people_side_by_side_stay_two() -> None:
    """Boxes that touch, or share a tenth, are two faces."""
    pair = [_face(20, 20, 40, 40, 0.8), _face(56, 20, 40, 40, 0.7)]
    faces = find(_Detector(lambda p: pair if p.shape[:2] == WHOLE else []), _tile(), SETTINGS)
    assert [face.score for face in faces] == [0.8, 0.7]


@logic
def test_one_part_is_the_tile_alone() -> None:
    """`parts` 1 looks once; three parts of 0.4 cover the tile from edge to edge."""
    detector = _Detector(lambda _: [])
    find(detector, _tile(), {**SETTINGS, "parts": 1})
    assert detector.sizes == [WHOLE]
    spans = {(d.start, d.stop) for d, _ in windows(WHOLE, {"parts": 3, "part_share": 0.4})}
    assert spans == {(None, None), (0, 40), (30, 70), (60, 100)}


@logic
@pytest.mark.parametrize(
    ("params", "kind"),
    [
        (MediapipeBoxesParams, MediapipeBoxesSettings),
        (MetrikaBoxesParams, MetrikaBoxesSettings),
        (RetinafaceBoxesParams, RetinafaceBoxesSettings),
    ],
)
def test_parts_that_leave_a_gap_are_refused(params: type[BoxesParams], kind: type[BoxesSettings]) -> None:
    """Two parts of 0.4 would never look at the middle of the tile."""
    with pytest.raises(ValueError, match=r"2 parts of 0\.4 of a tile leave gaps"):
        params(settings=packaged_settings(kind).model_copy(update={"part_share": 0.4, "parts": 2}))
    params(settings=packaged_settings(kind).model_copy(update={"part_share": 0.4, "parts": 1}))


@logic
def test_a_detector_without_points_is_searched_the_same_way() -> None:
    """Its faces are a box alone, placed in the tile."""

    def bare(pixels: numpy.ndarray) -> list[Face]:
        return [face._replace(placed=face.placed[:4]) for face in _small(pixels)]

    [face] = find(_Detector(bare), _tile((180, 90)), SETTINGS)
    assert face.placed.tolist() == [175, 85, 10, 10]
