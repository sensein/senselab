"""`video.track`: the boxes of one person get one number, and not those of two."""

import inspect
import pathlib
from collections.abc import Callable
from typing import Any

import numpy
import pytest
from senselab.video.tasks import track
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import UnsupportedInput
from track_cases_fixture import (
    CASES,
    NS,
    Draw,
    Path,
    cross,
    crowd,
    drawn,
    home,
    meet_and_turn,
    rows_of,
    seated,
    swaps_and_breaks,
    turning,
)

import senselab as sl

logic = pytest.mark.logic
CAREFUL = 0.5
"""A `margin` at which two people who meet are seldom exchanged."""
DRAWS = 10
"""The draws of each case at each rate."""
MOST = {"cross": 40, "cross_seen": 45, "meet_and_turn": 40, "close_missed": 35}
"""The most breaks in `DRAWS` draws; `DRAWS` in a case that is not named."""


def _run(boxes: Intervals, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    track.load({})
    [result] = track.handle(None, [{"id": "a", "inputs": {"boxes": wire_form(boxes)}}], params)
    return result


def _tracked(boxes: Intervals, **params: Any) -> tuple[Intervals, Intervals]:  # noqa: ANN401
    outputs = _run(boxes, **params)["outputs"]
    rows, tracks = from_wire_form(outputs["boxes"]), from_wire_form(outputs["tracks"])
    assert isinstance(rows, Intervals) and isinstance(tracks, Intervals)
    return rows, tracks


def _column(rows: Intervals, name: str) -> numpy.ndarray:
    assert rows.values is not None
    found: numpy.ndarray = rows.values[:, rows.value_names.index(name)]
    return found


def _still(*places: tuple[float, float], frames: int = 5) -> list[Path]:
    """Return the boxes, 100 by 100 pixels, of people who stay at `places`."""
    return [numpy.tile([x, y, x + 100, y + 100], (frames, 1)).astype(float) for x, y in places]


def _picked(rows: Intervals, at: Any) -> Intervals:  # noqa: ANN401 - an index of rows
    assert rows.values is not None
    held = {name: getattr(rows, name)[at] for name in ("start_ns", "end_ns", "label", "values")}
    return rows.model_copy(update=held)


def _count(found: list[tuple[Intervals, numpy.ndarray]], **params: Any) -> tuple[int, int]:  # noqa: ANN401
    """Return the swaps and the breaks in all the clips `found`."""
    counts = [swaps_and_breaks(people, _column(_tracked(boxes, **params)[0], "track")) for boxes, people in found]
    swaps, breaks = numpy.sum(counts, axis=0).tolist()
    return swaps, breaks


@logic
@pytest.mark.parametrize("fps", [10, 5])
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.__name__)
def test_two_people_do_not_share_a_track(
    case: Callable[[Draw], list[Path]], fps: int, record_property: Callable[[str, object], None]
) -> None:
    """With a high `margin`; both counts are recorded.

    Someone who sits down in another's place within a second is taken for them, and one face beside a missed one is too.
    """
    swaps, breaks = _count([drawn(case, fps, seed) for seed in range(DRAWS)], margin=CAREFUL)
    record_property("swaps", swaps)
    record_property("breaks", breaks)
    assert swaps <= {"replaced": 3, "close_missed": 1}.get(case.__name__, 0)
    assert breaks <= MOST.get(case.__name__, DRAWS)


@logic
def test_a_margin_of_0_swaps_people_who_meet_and_breaks_less() -> None:
    """The margin is what ends the tracks of two people who could be exchanged."""
    found = [drawn(meet_and_turn, 10, seed) for seed in range(DRAWS)]
    swaps, breaks = _count(found, margin=0.0)
    careful = _count(found, margin=CAREFUL)
    assert swaps > careful[0] and breaks < careful[1]


@logic
def test_the_packaged_margin_breaks_less_than_a_high_one_and_swaps_less_than_none() -> None:
    """On people who meet and turn back, where the three differ most."""
    found = [drawn(meet_and_turn, 10, seed) for seed in range(DRAWS)]
    (none, _), (swaps, breaks), (_, many) = (_count(found, **m) for m in ({"margin": 0.0}, {}, {"margin": CAREFUL}))
    assert swaps < none and breaks < many


@logic
@pytest.mark.parametrize(("clips", "fps"), [(crowd, 10), (home, 12)])
def test_fewer_are_swapped_than_by_the_best_match(
    clips: Callable[[float, int], tuple[Intervals, numpy.ndarray]],
    fps: int,
    record_property: Callable[[str, object], None],
) -> None:
    """In two other sets of made clips, by rules of their own."""
    found = [clips(fps, seed) for seed in range(2 * DRAWS)]
    careful, best = _count(found, margin=CAREFUL), _count(found, margin=0.0)
    record_property("careful", careful)
    record_property("best", best)
    print(clips.__name__, careful, best)
    assert careful[0] < best[0]


def _row_that_moves(places: tuple[float, ...], shift: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return each person's track before and after one turn moves a row of people by `shift`."""
    steps = [0.0] * 5 + [shift]
    paths = [numpy.array([[x + s, 0, x + s + 40, 50] for s in steps], dtype=float) for x in places]
    rows, who = rows_of(numpy.arange(6) / 10, paths)
    numbers = _column(_tracked(rows)[0], "track")
    last = rows.start_ns == rows.start_ns.max()
    order = [
        numpy.flatnonzero((who == person) & (last == now)) for now in (False, True) for person in range(len(places))
    ]
    held = numpy.array([numbers[at[-1]] for at in order]).reshape(2, len(places))
    return held[0], held[1]


@logic
def test_a_turn_of_the_camera_does_not_hand_the_tracks_on() -> None:
    """People at uneven places keep their tracks when all move; in an even row, or of two people, all end."""
    before, after = _row_that_moves((0, 60, 170, 220, 340, 400), 85)
    assert (before == after).all()
    for places in ((0, 70, 150, 215), (0, 70)):
        before, after = _row_that_moves(places, 70)
        assert not set(before) & set(after)


@logic
def test_a_missed_box_and_a_newcomer_do_not_shift_a_still_row() -> None:
    """One end of a row is missed as someone appears at the other: nobody gets the neighbor's track."""
    places = numpy.arange(5) * 52.0
    paths = [numpy.array([[x, 0, x + 40, 50]] * 6) for x in places]
    paths[0][5:], paths[4][:5] = numpy.nan, numpy.nan
    rows, who = rows_of(numpy.arange(6) / 10, paths)
    numbers = _column(_tracked(rows)[0], "track")
    for number in set(numbers):
        assert len(set(who[numbers == number])) == 1


@logic
@pytest.mark.parametrize("degrees", [0, 4])
def test_a_row_with_missed_boxes_is_not_swapped(degrees: int, record_property: Callable[[str, object], None]) -> None:
    """People who sit in a row, before a camera that is still or turns slowly as they leave and enter."""
    swaps, breaks = _count([seated(10, seed, degrees) for seed in range(DRAWS)])
    record_property("swaps and breaks", (swaps, breaks))
    print(degrees, swaps, breaks)
    assert swaps == 0


@logic
@pytest.mark.parametrize("degrees", [20, 40, 60])
def test_a_turning_camera_seldom_swaps(degrees: int, record_property: Callable[[str, object], None]) -> None:
    """Three to five people in a row, seen by a phone that turns: under one swap in 100 boxes."""
    found = [turning(10, seed, degrees) for seed in range(DRAWS)]
    swaps, _ = _count(found)
    boxes = sum(int((who >= 0).sum()) for _, who in found)
    record_property("swaps", swaps)
    print(degrees, swaps, boxes)
    assert swaps < boxes / 100


@logic
def test_the_rows_and_their_columns_are_kept() -> None:
    """`boxes` has the rows given, in their order, and one column more, so that paired embeddings still match."""
    ordered, _ = drawn(cross, 5, 0)
    mixed = numpy.random.default_rng(0).permutation(len(ordered.start_ns))
    given = _picked(ordered, mixed)
    rows, _ = _tracked(given)
    assert rows.values is not None and given.values is not None
    assert rows.value_names == (*given.value_names, "track") and rows.value_units == (*given.value_units, "1")
    numpy.testing.assert_array_equal(rows.values[:, :-1], given.values)
    for name in ("start_ns", "end_ns", "label"):
        numpy.testing.assert_array_equal(getattr(rows, name), getattr(given, name))
    back = _column(rows, "track")[numpy.argsort(mixed)]
    same = (back[:, None] == back).astype(int)
    straight = _column(_tracked(ordered)[0], "track")
    numpy.testing.assert_array_equal(same, straight[:, None] == straight)


@logic
def test_no_track_crosses_tiles() -> None:
    """The same place in two tiles is two cameras; numbers are given in order of time over all tiles."""
    times = numpy.arange(5) / 5
    first, second = rows_of(times, _still((0, 0)), "T1")[0], rows_of(times, _still((0, 0), (400, 0)), "T0")[0]
    names = ("start_ns", "end_ns", "label", "values")
    both = first.model_copy(update={n: numpy.concatenate([getattr(first, n), getattr(second, n)]) for n in names})
    rows, tracks = _tracked(both)
    found = _column(rows, "track")
    assert set(found[:5]) == {1.0} and set(found[5:]) == {2.0, 3.0}
    assert tracks.label.tolist() == ["T1", "T0", "T0"] and _column(tracks, "track").tolist() == [1, 2, 3]


@logic
def test_rows_without_a_box_have_no_track() -> None:
    """A tile with no face keeps its row; no rows give no tracks."""
    given = rows_of(numpy.arange(5) / 5, [])[0]
    rows, tracks = _tracked(given)
    assert numpy.isnan(_column(rows, "track")).all() and len(rows.start_ns) == 5
    assert len(tracks.start_ns) == 0 and tracks.value_names == ("track", "boxes", "longest_gap", "ended_unclear")
    assert [len(out.start_ns) for out in _tracked(_picked(given, slice(0)))] == [0, 0]


@logic
def test_a_gap_is_bridged_up_to_the_limit() -> None:
    """A box `lost_s` after the last one is of the same track, one a frame later is not; `tracks` has the gap."""
    [path] = _still((0, 0), frames=20)
    path[5:9] = numpy.nan
    times = numpy.arange(20) / 5
    _, tracks = _tracked(rows_of(times, [path])[0])
    assert _column(tracks, "track").tolist() == [1] and _column(tracks, "boxes").tolist() == [16]
    assert _column(tracks, "longest_gap") == pytest.approx([0.8])
    assert (tracks.start_ns[0], tracks.end_ns[0]) == (0, 4 * NS)
    path[9] = numpy.nan
    _, tracks = _tracked(rows_of(times, [path])[0])
    assert _column(tracks, "track").tolist() == [1, 2] and _column(tracks, "ended_unclear").tolist() == [0, 0]
    assert _column(_tracked(rows_of(times, [path])[0], lost_s=2.0)[1], "track").tolist() == [1]


@logic
def test_the_place_of_someone_lost_is_not_given_to_the_neighbor() -> None:
    """The left one is lost for 2 s and comes back while the right one, who is still followed, is missed."""
    left, right = _still((0, 0), (110, 0), frames=30)
    left[5:15] = numpy.nan
    right[13:18] = numpy.nan
    boxes, people = rows_of(numpy.arange(30) / 5, [left, right])
    assert boxes.values is not None
    swaps = []
    for remembered_s in (track.SETTINGS["remembered_s"], 0.1):
        settings = {**track.SETTINGS, "remembered_s": remembered_s}
        numbers, _ = track.follow(boxes.start_ns / NS, boxes.values[:, :4], settings)
        swaps.append(swaps_and_breaks(people, numbers)[0])
    assert swaps[0] == 0 and swaps[1] > 0


@logic
def test_two_boxes_on_one_face_end_its_track_where_they_fit_alike() -> None:
    """`tracks` says that this is why it ended. With a `margin` of 0 the track goes on with the nearer box."""
    one, two = _still((0, 0), (5, 0), frames=10)
    two[:5] = numpy.nan
    two[6:] = numpy.nan
    boxes, _ = rows_of(numpy.arange(10) / 5, [one, two])
    assert _column(_tracked(boxes)[1], "ended_unclear").tolist() == [1, 1, 1, 0]
    assert _column(_tracked(boxes, margin=0.0)[1], "ended_unclear").tolist() == [0, 0]


@logic
def test_boxes_under_the_lowest_score_have_no_track() -> None:
    """`min_score` reads the finder's score; without such a column it is refused."""
    boxes, _ = rows_of(numpy.arange(5) / 5, _still((0, 0)))
    assert boxes.values is not None
    values = boxes.values.copy()
    values[2, 4] = 0.3
    boxes = boxes.model_copy(update={"values": values})
    rows, _ = _tracked(boxes, min_score=0.5)
    assert numpy.isnan(_column(rows, "track")).tolist() == [False, False, True, False, False]
    assert not numpy.isnan(_column(_tracked(boxes)[0], "track")).any()
    names = {"value_names": ("x", "y", "width", "height"), "value_units": ("px",) * 4, "values": values[:, :4]}
    bare = boxes.model_copy(update=names)
    assert not numpy.isnan(_column(_tracked(bare)[0], "track")).any()
    assert "score" in str(_run(bare, min_score=0.5)["error"])


@logic
def test_the_box_is_named_when_there_are_two() -> None:
    """Rows with a face's box and a person's say which one is followed."""
    boxes, _ = rows_of(numpy.arange(5) / 5, _still((0, 0)))
    assert boxes.values is not None
    names = tuple(n.replace("face_", "person_") for n in boxes.value_names[:4])
    both = boxes.model_copy(
        update={
            "value_names": (*boxes.value_names, *names),
            "value_units": (*boxes.value_units, *("px",) * 4),
            "values": numpy.hstack([boxes.values, boxes.values[:, :4]]),
        }
    )
    assert "face_" in str(_run(both)["error"]) and "person_" in str(_run(both)["error"])
    assert set(_column(_tracked(both, box="person_")[0], "track")) == {1.0}


@logic
@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"value_names": ("a", "b", "c", "d", "e", "f")}, "x, y, width, height"),
        ({"value_names": (), "value_units": (), "values": None}, "x, y, width, height"),
        ({"value_units": ("px", "px", "1", "px", "1", "1")}, "unit"),
        ({"value_names": ("face_x", "face_y", "face_width", "face_height", "face_score", "track")}, "track"),
    ],
)
def test_rows_that_cannot_be_followed_are_refused(change: dict[str, Any], said: str) -> None:
    """The fault says what is missing."""
    boxes, _ = rows_of(numpy.arange(5) / 5, _still((0, 0)))
    error = _run(boxes.model_copy(update=change))["error"]
    assert isinstance(error, UnsupportedInput) and said in str(error)


@logic
@pytest.mark.parametrize(("fps", "counted"), [(10, 0), (6, 0), (4, 1)])
def test_a_low_rate_is_noted(fps: float, counted: int) -> None:
    """The record counts the tiles under the usual rate, and the tracks are given all the same."""
    result = _run(rows_of(numpy.arange(10) / fps, _still((0, 0), frames=10))[0])
    [note] = result["notes"]
    assert note["counts"] == {track.SLOW_TILES: counted} and "outputs" in result


@pytest.mark.contract
@pytest.mark.parametrize(("fps", "lines"), [(10, 0), (2, 1)])
def test_a_low_rate_is_logged(fps: float, lines: int, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture) -> None:
    """A run says it in one line for all its recordings, and so does a call, also when its result was stored."""
    rows, _ = rows_of(numpy.arange(10) / fps, _still((0, 0), frames=10))
    with sl.use(store=tmp_path / "store"):
        run = sl.video.Track().map(sl.Dataset.from_mapping({name: {"boxes": rows} for name in ("a", "b")}))
        assert not run.failures
        said = [r.getMessage() for r in caplog.records if "boxes a second" in r.getMessage()]
        assert len(said) == lines and all("2 tiles" in line and "`fps`" in line for line in said)
        caplog.clear()
        for _ in range(2):
            sl.video.track(rows)
    said = [r.getMessage() for r in caplog.records if "boxes a second" in r.getMessage()]
    assert len(said) == 2 * lines and all("1 tile " in line for line in said)


@logic
def test_the_page_states_the_packaged_settings() -> None:
    """The rate from which a tile is not counted is that of the settings."""
    said = " ".join(inspect.getdoc(track.Track).split())  # type: ignore[union-attr]
    assert f"fewer than {track.SETTINGS['usual_rate_hz']:g} boxes a second" in said and track.SLOW_TILES in said


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=n)
        for n, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if n.startswith("video.track")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()
