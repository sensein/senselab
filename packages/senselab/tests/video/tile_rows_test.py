"""`video.tile_rows`: reading the rows of a tiles `Intervals`, and cutting a tile out of a frame."""

from typing import Any

import numpy
import pytest
from senselab.video import tile_rows
from senselab.video.tile_rows import BOX, LABEL_BOX, Placement
from senselab_core.kernel.wire import from_wire_form
from senselab_worker.faults import UnsupportedInput

pytestmark = pytest.mark.logic
COLUMNS = dict.fromkeys((*BOX, *LABEL_BOX), "px")
NAN = float("nan")


def _rows(
    values: list[list[float]], spans: list[tuple[int, int]] | None = None, labels: list[str] | None = None
) -> dict[str, Any]:
    names = labels or [f"T{i}" for i in range(len(values))]
    return tile_rows.rows_wire(names, spans or [(0, 10)] * len(values), COLUMNS, values, "c", 1)


def test_rows_are_a_valid_intervals_with_their_labels() -> None:
    """The wire form reads back as an `Intervals`, with no row too."""
    held: Any = from_wire_form(_rows([[0, 0, 4, 4, 0, 3, 2, 1]]))
    assert held.label.tolist() == ["T0"] and held.value_names == (*BOX, *LABEL_BOX)
    empty: Any = from_wire_form(_rows([]))
    assert empty.label.size == 0


def test_a_row_is_its_box_and_label_during_its_span() -> None:
    """A tile that moves has a row for each place; a label of no area is none."""
    found = tile_rows.placements(
        _rows([[5, 0, 4, 4, 0, 3, 2, 1], [0, 0, 4, 4, 0, 0, 0, 0]], [(10, 20), (0, 10)], ["P0", "P0"])
    )
    assert found == [
        Placement("P0", 0, 10, (0, 0, 4, 4), None),
        Placement("P0", 10, 20, (5, 0, 4, 4), (0, 3, 2, 1)),
    ]


def test_rows_are_in_the_order_their_tiles_are_first_given() -> None:
    """A tenth tile comes after the second, as given, and a tile's own rows are in time order."""
    box: list[float] = [0, 0, 4, 4, 0, 0, 0, 0]
    names = [*(f"T{i}" for i in range(11)), "T2"]
    found = tile_rows.placements(_rows([box] * 12, [*[(10, 20)] * 11, (0, 10)], names))
    assert [p.tile for p in found] == ["T0", "T1", "T2", "T2", *(f"T{i}" for i in range(3, 11))]
    assert [p.start_ns for p in found if p.tile == "T2"] == [0, 10]


def test_a_box_between_pixels_is_the_nearest_whole_one() -> None:
    """Corners and sides are rounded, not cut."""
    [place] = tile_rows.placements(_rows([[1.6, 2.4, 9.7, 8.2, 0.6, 1.4, 3.5, 2.6]]))
    assert place.box == (2, 2, 10, 8) and place.label == (1, 1, 4, 3)


def test_a_row_with_no_box_is_the_whole_frame() -> None:
    """Intervals without columns, and a row of NaN boxes, name a time and not a place."""
    plain = {**_rows([[0] * 8]), "value_names": [], "value_units": [], "values": None}
    blank = _rows([[NAN] * 8])
    assert [p.box for p in tile_rows.placements(plain) + tile_rows.placements(blank)] == [None, None]


@pytest.mark.parametrize(
    ("values", "match"),
    [([0, 0, 0, 4], "inside the frame"), ([-1, 0, 4, 4], "inside the frame"), ([NAN, 0, 4, 4], "all given or none")],
)
def test_a_box_that_is_none_is_refused(values: list[float], match: str) -> None:
    """A box of no area, one that starts before the frame and one half given are refused."""
    with pytest.raises(UnsupportedInput, match=match) as raised:
        tile_rows.placements(_rows([[*values, 0, 0, 0, 0]], labels=["Jane Doe"]))
    assert "Jane" not in str(raised.value)


@pytest.mark.parametrize("names", [["x", "y", "width"], ["face_x", "face_y", "face_width", "face_height"], ["score"]])
def test_columns_without_a_box_are_refused_by_name(names: list[str]) -> None:
    """The refusal has the columns given, the four needed, and how to get the times alone."""
    wire = _rows([[0, 0, 4, 4, 0, 0, 0, 0]])
    wire = {**wire, "value_names": names, "values": wire["values"][:, : len(names)]}
    with pytest.raises(UnsupportedInput) as refused:
        tile_rows.placements(wire)
    said = str(refused.value)
    assert str(names) in said and str(list(BOX)) in said and "signal.spans" in said


def test_two_places_of_one_tile_at_one_time_are_refused() -> None:
    """A tile is in one place at a time; two tiles may overlap."""
    box: list[float] = [0, 0, 4, 4, 0, 0, 0, 0]
    assert len(tile_rows.placements(_rows([box, box], [(0, 10), (5, 15)], ["a", "b"]))) == 2
    with pytest.raises(UnsupportedInput, match="overlap in time") as raised:
        tile_rows.placements(_rows([box, box], [(0, 10), (5, 15)], ["Jane Doe"] * 2))
    assert "Jane" not in str(raised.value)


def test_a_crop_is_a_copy_at_the_scale_with_the_label_blanked() -> None:
    """The label takes the tile's mean color and the frame is untouched."""
    frame = numpy.zeros((50, 100, 3), dtype=numpy.uint8)
    frame[5:30, 10:60] = 100
    frame[25:30, 10:25] = 255
    place = Placement("T0", 0, 1, (20, 10, 100, 50), (0, 40, 30, 10))
    part = tile_rows.crop(frame, place, 0.5)
    assert part.shape == (25, 50, 3) and part[2, 2, 0] == 100
    assert 100 <= part[22, 5, 0] < 255 and frame[27, 12, 0] == 255
    assert tile_rows.crop(frame, place._replace(box=None, label=None), 0.5).shape == frame.shape


def test_the_label_takes_the_color_1x_gives_it() -> None:
    """The mean of every eighth pixel of every eighth row, cut to a whole level: not the mean of all pixels."""
    frame = numpy.zeros((32, 32, 3), numpy.uint8)
    frame[::8, ::8] = 90
    frame[0, 0] = 89
    placed = tile_rows.Placement("T0", 0, 1, (0, 0, 32, 32), (1, 1, 3, 2))
    assert numpy.unique(tile_rows.crop(frame, placed, 1.0)[1:3, 1:4]).tolist() == [89]


@pytest.mark.parametrize("box", [(4, 0, 7, 8), (0, 3, 10, 6), (20, 0, 5, 5)])
def test_a_box_past_the_frames_edge_is_refused(box: tuple[int, int, int, int]) -> None:
    """A tile that ends right of or below a frame of 10 by 8 is refused, and one that ends at its edges is not."""
    inside = [Placement("Jane Doe", 0, 1, b, None) for b in ((0, 0, 10, 8), (4, 3, 6, 5), None)]
    tile_rows.check_inside(inside, (10, 8))
    with pytest.raises(UnsupportedInput, match=r"not inside the video's frames of 10 x 8 pixels") as raised:
        tile_rows.check_inside([*inside, Placement("Jane Doe", 5, 6, box, None)], (10, 8))
    assert str(list(box)) in str(raised.value) and "Jane" not in str(raised.value)


def test_the_widest_counts_a_whole_frame() -> None:
    """The widest box sets the scale frames are read at."""
    rows = [Placement("a", 0, 1, (0, 0, 30, 5), None), Placement("b", 0, 1, None, None)]
    assert tile_rows.widest(rows[:1], 100) == 30 and tile_rows.widest(rows, 100) == 100
