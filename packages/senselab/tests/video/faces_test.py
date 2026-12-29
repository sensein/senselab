"""`video.faces`: which of the faces in a tile are measured, and the note that a tile had several."""

import numpy
import pytest
from senselab.video import faces
from senselab.video.tasks.face_landmarks import mediapipe
from senselab.video.tasks.facial_affect import pyfeat

pytestmark = pytest.mark.logic


def test_faces_are_taken_from_the_largest_down() -> None:
    """The size is the longer side; of two as large the first found is first; the largest alone or all; none of none."""
    sides = [(1.0, 1.0), (3.0, 1.0), (2.0, 2.0), (0.5, 3.0)]
    assert faces.by_size(sides, faces.ALL) == [1, 3, 2, 0]
    assert faces.by_size(sides, faces.LARGEST) == [1]
    assert faces.by_size([], faces.ALL) == faces.by_size([], faces.LARGEST) == []


def test_both_tasks_take_the_same_face_as_the_largest() -> None:
    """Of a turned face, high and narrow, and a frontal one of more area, both take the one with the longer side."""
    tile, boxes = (640, 360), [(20, 200, 95, 100), (300, 100, 60, 110)]
    meshes = []
    for x, y, w, h in boxes:
        points = numpy.zeros((mediapipe.MESH, 3))
        points[:, :2] = (x / tile[0], y / tile[1])
        points[1, :2] = ((x + w) / tile[0], (y + h) / tile[1])
        meshes.append(mediapipe.Face(points, None, dict.fromkeys(mediapipe.BLENDSHAPES, 0.5)))
    [ours] = mediapipe.rows_of(meshes, 2, 0.0, faces.LARGEST, (0, 0, *tile))
    assert ours[list(mediapipe.COLUMNS).index("face_x")] == pytest.approx(300)
    crops = numpy.full((2, len(pyfeat.DETECTED)), 0.5)
    for crop, (x, y, w, h) in zip(crops, boxes, strict=True):
        side = max(w, h)  # py-feat gives the square its model reads
        crop[1:5] = (x + (w - side) / 2, y + (h - side) / 2, side, side)
    [theirs] = pyfeat.rows_of(crops, (360, 640), (0, 0, *tile), faces.LARGEST)
    assert theirs[list(pyfeat.COLUMNS).index("face_x")] == pytest.approx(300 - 25)


def test_the_note_counts_the_frames_once() -> None:
    """Two rows of one frame with several faces are one frame; a table without any has no note."""
    table = {"start_ns": [0, 0, 10, 20], "value_names": ["face_present", "n_faces"]}
    values = numpy.array([[1, 2], [1, 3], [1, 1], [0, 2]], dtype=float)
    assert faces.several("b", {**table, "values": values}) == [
        {"backend": "b", "counts": {"frames_with_several_faces": 2}}
    ]
    assert faces.several("b", {**table, "values": numpy.minimum(values, 1)}) == []
