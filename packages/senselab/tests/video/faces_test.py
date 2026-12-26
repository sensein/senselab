"""`video.faces`: which of the faces in a tile are measured, and the note that a tile had several."""

import numpy
import pytest
from senselab.video import faces

pytestmark = pytest.mark.logic


def test_faces_are_taken_from_the_largest_down() -> None:
    """The largest alone or all of them; of two as large, the first found is first; none of none."""
    assert faces.by_size([1.0, 3.0, 2.0, 3.0], faces.ALL) == [1, 3, 2, 0]
    assert faces.by_size([1.0, 3.0, 2.0, 3.0], faces.LARGEST) == [1]
    assert faces.by_size([], faces.ALL) == faces.by_size([], faces.LARGEST) == []


def test_the_note_counts_the_frames_once() -> None:
    """Two rows of one frame with several faces are one frame; a table without any has no note."""
    table = {"start_ns": [0, 0, 10, 20], "value_names": ["face_present", "n_faces"]}
    values = numpy.array([[1, 2], [1, 3], [1, 1], [0, 2]], dtype=float)
    assert faces.several("b", {**table, "values": values}) == [
        {"backend": "b", "counts": {"frames_with_several_faces": 2}}
    ]
    assert faces.several("b", {**table, "values": numpy.minimum(values, 1)}) == []
