"""`video.track_people`: a video followed in pieces, whose people are joined where two pieces share frames."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy
import pytest
import senselab.video.tasks.track_people.transformers_backend  # noqa: F401 - declares the backend
from senselab.multimodal.frames import StubFrames
from senselab.video.tasks.track_people import transformers as worker
from senselab.video.tasks.track_people.settings import TrackPeopleSettings, packaged_settings
from senselab.video.tasks.track_people.transformers import Person, State
from senselab.video.tile_rows import BOX, rows_wire
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video

logic = pytest.mark.logic
STEP = 1_000_000_000 // AVI_FPS
SETTINGS = packaged_settings().model_dump(mode="json")
Follow = Callable[[int, int], list[Person]]
"""Returns the people of a frame, by the number of the piece and the frame's place in it."""


class _Follower:
    """Gives what `people` says for each frame of each piece, and keeps the pieces' lengths."""

    def __init__(self, people: Follow) -> None:
        self.people = people
        self.pieces: list[int] = []
        self.tracks: Intervals | None = None
        """The table `_run` got."""

    def follow(self, frames: Sequence[numpy.ndarray], prompt: str, least_part: float) -> list[list[Person]]:  # noqa: ARG002 - a Follower
        self.pieces.append(len(frames))
        return [self.people(len(self.pieces) - 1, i) for i in range(len(frames))]


def _run(
    follower: _Follower,
    frames: int,
    spans: Sequence[tuple[int, int]],
    names: Sequence[str] = (),
    places: Sequence[tuple[int, int, int, int]] = (),
    **settings: float,
) -> tuple[Intervals, dict[str, Any]]:
    """Return the rows and the note of a video of `frames` frames, followed four frames at a time, two shared."""
    video = wire_form(
        synth_video(scratch_directory() / f"people-{frames}.avi", frames=frames, seed=2, side=32, height=16)
    )
    boxes = list(places) or [(8, 4, 16, 8)] * len(spans)
    tiles = rows_wire(
        list(names) or ["T0"] * len(spans),
        [(a * STEP, b * STEP) for a, b in spans],
        dict.fromkeys(BOX, "px"),
        boxes,
        video["anchor"]["clock_id"],
        STEP,
    )
    held = {**SETTINGS, "piece_s": 4 / AVI_FPS, "shared_s": 2 / AVI_FPS, **settings}
    params = {"fps": str(AVI_FPS), "prompt": "person", "backend_params": {"settings": held}}
    [result] = worker.handle(
        State(follower, StubFrames()), [{"id": "a", "inputs": {"video": video, "tiles": tiles}}], params
    )
    if "error" in result:
        raise result["error"]
    rows = from_wire_form(result["outputs"]["people"])
    tracks = from_wire_form(result["outputs"]["tracks"])
    assert isinstance(rows, Intervals) and isinstance(tracks, Intervals)
    follower.tracks = tracks
    return rows, result["notes"][0]


def _column(rows: Intervals, name: str) -> list[float]:
    assert rows.values is not None
    column: list[float] = rows.values[:, list(rows.value_names).index(name)].tolist()
    return column


def _tracks(follower: _Follower) -> Intervals:
    assert follower.tracks is not None
    return follower.tracks


def _at(number: int, x: float, score: float = 0.5) -> Person:
    return Person(number, (x, 0.25, 0.25, 0.5), score)


@logic
def test_a_person_keeps_the_number_across_pieces_although_the_model_gives_another() -> None:
    """The second piece numbers the same two people the other way round, and finds a third."""

    def people(piece: int, _: int) -> list[Person]:
        two = [_at(0, 0.0), _at(1, 0.5)] if piece == 0 else [_at(1, 0.0), _at(0, 0.5)]
        return [*two, _at(7, 0.75)] if piece else two

    follower = _Follower(people)
    rows, note = _run(follower, 8, [(0, 8)])
    assert follower.pieces == [6, 4]
    places = _column(rows, "person_x")
    by_place = {x: {t for t, at in zip(_column(rows, "track"), places, strict=True) if at == x} for x in set(places)}
    assert {x: len(tracks) for x, tracks in by_place.items()} == {8.0: 1, 16.0: 1, 20.0: 1}
    assert len(set().union(*by_place.values())) == 3
    assert tuple(note["counts"][k] for k in ("pieces", "joined", "not_joined")) == (2, 2, 1)
    assert numpy.unique(rows.start_ns).size == 8


@logic
def test_people_who_do_not_overlap_enough_are_not_joined() -> None:
    """The same place is one person; a place moved by most of a box is another, unless the setting allows it."""

    def people(piece: int, _: int) -> list[Person]:
        return [_at(0, 0.0 if piece == 0 else 0.15)]

    apart, note = _run(_Follower(people), 8, [(0, 8)])
    assert len(set(_column(apart, "track"))) == 2 and note["counts"]["not_joined"] == 2
    joined, _ = _run(_Follower(people), 8, [(0, 8)], join_overlap=0.2)
    assert len(set(_column(joined, "track"))) == 1


@logic
def test_one_whom_the_next_piece_finds_late_keeps_the_number() -> None:
    """The next piece has the person in the last two of the five shared frames alone, in the same place."""

    def people(piece: int, i: int) -> list[Person]:
        return [] if piece and i < 3 else [_at(0, 0.0)]

    follower = _Follower(people)
    rows, _ = _run(follower, 18, [(0, 18)], piece_s=10 / AVI_FPS, shared_s=5 / AVI_FPS)
    assert {track for _, _, track in _numbers_of(rows)} == {1}
    assert _column(_tracks(follower), "lowest_join_overlap") == [1]


@logic
def test_the_table_of_tracks_says_how_each_was_joined_and_ended() -> None:
    """The first person goes on over the join with one frame missed; the second is not in the next piece."""

    def people(piece: int, i: int) -> list[Person]:
        kept = [] if (piece, i) == (0, 1) else [_at(0, 0.0)]
        return kept if piece else [*kept, _at(1, 0.5)]

    follower = _Follower(people)
    _run(follower, 8, [(0, 8)])
    tracks = _tracks(follower)
    assert _column(tracks, "track") == [1, 2] and _column(tracks, "boxes") == [7, 6]
    assert _column(tracks, "longest_gap") == [STEP / 1e9, 0] and _column(tracks, "joins") == [1, 0]
    assert _column(tracks, "ended_unclear") == [0, 1]
    numpy.testing.assert_array_equal(_column(tracks, "lowest_join_overlap"), [1, numpy.nan])
    assert tracks.start_ns.tolist() == [0, 0] and tracks.end_ns.tolist() == [8 * STEP, 6 * STEP]


def _numbers_of(rows: Intervals) -> list[tuple[int, float, int]]:
    """Return the frame, the left side of the box, and the number of each box."""
    found = zip(rows.start_ns.tolist(), _column(rows, "person_x"), _column(rows, "track"))
    return [(start // STEP, x, int(track)) for start, x, track in found]


@logic
def test_a_brief_second_track_does_not_take_the_number_of_a_long_one() -> None:
    """The long one fits worse in each frame; the other is in the last two of the five shared frames alone."""

    def people(piece: int, i: int) -> list[Person]:
        if piece:
            return [_at(0, 0.0)]
        long = Person(0, (0.0, 0.25, 0.2125, 0.5), 0.5)
        return [long, _at(1, 0.0)] if i >= 13 else [long]

    follower = _Follower(people)
    rows, _ = _run(follower, 18, [(0, 18)], piece_s=10 / AVI_FPS, shared_s=5 / AVI_FPS)
    assert {t for at, _, t in _numbers_of(rows) if at >= 15} == {1}
    assert _column(_tracks(follower), "ended_unclear") == [0, 1]
    numpy.testing.assert_allclose(_column(_tracks(follower), "lowest_join_overlap"), [0.85, numpy.nan])


@logic
def test_people_who_cross_in_the_shared_frames_keep_their_numbers() -> None:
    """They meet between the two shared frames, and the next piece numbers them the other way round."""
    lefts = [0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 0.75]

    def people(piece: int, i: int) -> list[Person]:
        left = lefts[4 * piece + i]
        return [_at(piece, left), _at(1 - piece, 0.75 - left)]

    rows, _ = _run(_Follower(people), 8, [(0, 8)])
    for at, x, track in _numbers_of(rows):
        assert x == 8 + 16 * (lefts[at] if track == 1 else 0.75 - lefts[at])


@logic
def test_one_who_leaves_as_another_enters_passes_no_number_on() -> None:
    """One is in the shared frames 4 and 5, the other in 5 and on, in the same place but for a part."""

    def people(piece: int, i: int) -> list[Person]:
        at = 4 * piece + i
        return ([_at(0, 0.0)] if at <= 4 else []) + ([_at(1, 0.1)] if at >= 5 else [])

    follower = _Follower(people)
    rows, _ = _run(follower, 8, [(0, 8)])
    assert {(at >= 5, t) for at, _, t in _numbers_of(rows)} == {(False, 1), (True, 2)}
    assert _column(_tracks(follower), "ended_unclear") == [0, 0]


@logic
def test_a_rate_with_one_frame_or_none_in_the_shared_seconds_still_shares_two_frames() -> None:
    """Who never left keeps the number."""
    follower = _Follower(lambda *_: [_at(0, 0.0)])
    rows, note = _run(follower, 6, [(0, 6)], piece_s=0.5 / AVI_FPS, shared_s=0.25 / AVI_FPS)
    assert follower.pieces == [3] * 4 and note["counts"]["joined"] == 3
    assert set(_column(rows, "track")) == {1.0} and len(rows.start_ns) == 6


@logic
def test_a_tile_that_moves_on_the_screen_starts_anew() -> None:
    """Its people before and after are not compared, as no frame shows both places."""
    follower = _Follower(lambda *_: [_at(0, 0.0)])
    _run(follower, 6, [(0, 3), (3, 6)], ["T0", "T0"], places=[(8, 4, 16, 8), (0, 0, 32, 16)])
    assert follower.pieces == [3, 3] and _column(_tracks(follower), "track") == [1, 2]


@logic
def test_two_people_never_take_one_number_at_a_join() -> None:
    """Both of the second piece fit the one of the first; the better one goes on, the other is new."""

    def people(piece: int, _: int) -> list[Person]:
        return [_at(0, 0.0)] if piece == 0 else [_at(3, 0.05), _at(4, 0.01)]

    rows, _ = _run(_Follower(people), 8, [(0, 8)])
    last = [
        (x, t) for s, x, t in zip(rows.start_ns, _column(rows, "person_x"), _column(rows, "track")) if s >= 6 * STEP
    ]
    first = _column(rows, "track")[0]
    assert {round(x, 2) for x, t in last if t == first} == {8.16}


@logic
def test_a_tile_that_leaves_the_screen_ends_its_tracks_and_tiles_share_no_number() -> None:
    """Rows of a tile at 0-3 and 5-8 are two pieces that share nothing; the other tile is followed alone."""
    follower = _Follower(lambda *_: [_at(0, 0.0)])
    rows, note = _run(follower, 8, [(0, 3), (5, 8), (0, 8)], ["T0", "T0", "T1"])
    assert sorted(follower.pieces) == [3, 3, 4, 6]
    tracks = {
        (label, start >= 4 * STEP, t) for label, start, t in zip(rows.label, rows.start_ns, _column(rows, "track"))
    }
    assert len({t for label, _, t in tracks if label == "T0"}) == 2
    assert len({t for label, _, t in tracks if label == "T1"}) == 1
    assert len({t for *_, t in tracks}) == 3
    assert note["counts"]["joined"] == 1


@logic
def test_a_frame_without_a_person_is_a_row_and_a_gap_stays_one() -> None:
    """Nobody at frame 1: one row says so, and the person has the same number before and after."""
    rows, _ = _run(_Follower(lambda _, i: [] if i == 1 else [_at(0, 0.5, 0.75)]), 4, [(0, 4)])
    assert _column(rows, "person_present") == [1, 0, 1, 1] and _column(rows, "n_people") == [1, 0, 1, 1]
    numpy.testing.assert_array_equal(_column(rows, "track"), [1, numpy.nan, 1, 1])
    numpy.testing.assert_array_equal(_column(rows, "person_score"), [0.75, numpy.nan, 0.75, 0.75])
    held = [_column(rows, f"person_{c}")[0] for c in ("x", "y", "width", "height")]
    assert held == [16, 6, 4, 4]


@logic
@pytest.mark.parametrize(("hidden", "numbers"), [((4, 5), 2), ((4,), 1)])
def test_someone_hidden_where_two_pieces_meet_keeps_the_number_only_if_seen_in_part_of_the_shared_frames(
    hidden: tuple[int, ...], numbers: int
) -> None:
    """The pieces share the frames 4 and 5 of 8."""
    follower = _Follower(lambda piece, i: [] if 4 * piece + i in hidden else [_at(0, 0.5)])
    rows, note = _run(follower, 8, [(0, 8)])
    assert len({t for t in _column(rows, "track") if not numpy.isnan(t)}) == numbers
    assert _column(_tracks(follower), "ended_unclear") == [0] * numbers
    assert note["counts"]["not_joined"] == 0


@logic
def test_a_box_without_an_area_is_no_person() -> None:
    """A mask of one column has no width: no tool could read its box."""
    flat = Person(1, (0.5, 0.25, 0.0, 0.5), 0.5)
    rows, _ = _run(_Follower(lambda *_: [_at(0, 0.0), flat]), 4, [(0, 4)])
    assert _column(rows, "n_people") == [1] * 4 and set(_column(rows, "track")) == {1.0}


@logic
def test_no_piece_holds_the_whole_video() -> None:
    """The frames held do not grow with the video."""
    follower = _Follower(lambda *_: [_at(0, 0.0)])
    rows, note = _run(follower, 22, [(0, 22)])
    assert max(follower.pieces) == 6 and note["counts"]["pieces"] == len(follower.pieces) == 5
    assert set(_column(rows, "track")) == {1.0}


@logic
def test_pieces_no_longer_than_what_they_share_are_refused() -> None:
    """They would never go forward."""
    with pytest.raises(ValueError, match="shared_s"):
        TrackPeopleSettings.model_validate({**SETTINGS, "piece_s": 1.0, "shared_s": 1.0})


@logic
def test_small_parts_are_counted_and_the_better_of_two_like_masks_is_kept() -> None:
    """What the model's code takes from a hub kernel, and leaves out in silence without it."""
    torch = pytest.importorskip("torch")
    mask = torch.zeros((1, 1, 40, 40), dtype=torch.uint8)
    mask[0, 0, 2:4, 2:4] = 1
    mask[0, 0, 4, 4] = 1  # touches the first at a corner
    mask[0, 0, 10:39:2, 5:30] = 1
    mask[0, 0, 10:38, 5] = 1  # a comb, whose far ends are many steps apart
    _, counts = worker.connected(mask)
    assert counts[0, 0, 2, 2] == counts[0, 0, 4, 4] == 5
    comb = int(mask[0, 0, 10:].sum())
    assert counts[0, 0, 10, 29] == counts[0, 0, 38, 5] == comb and counts[0, 0, 0, 0] == 0
    ious = torch.tensor([[1.0, 0.8, 0.0], [0.8, 1.0, 0.3], [0.0, 0.3, 1.0]])
    kept = worker.best(ious, torch.tensor([0.6, 0.9, 0.7]), 0.5)
    assert sorted(kept.tolist()) == [1, 2]


@logic
def test_a_speck_does_not_make_the_box_larger_and_a_person_behind_a_pole_stays_whole() -> None:
    """Two parts of 60 and 30 pixels stay; a wrong one of 4 goes."""
    torch = pytest.importorskip("torch")
    mask = torch.full((1, 1, 40, 40), -5.0)
    mask[0, 0, 5:15, 5:11], mask[0, 0, 5:15, 14:17], mask[0, 0, 35:37, 35:37] = 3.0, 3.0, 3.0

    def held(least: float) -> list[int]:
        rows, columns = torch.nonzero(worker.large_parts(mask, least)[0, 0] > 0).T
        return [int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())]

    assert held(0.1) == [5, 5, 16, 14]
    assert (held(0), held(1)) == ([5, 5, 36, 36], [5, 5, 10, 14])


@logic
def test_a_part_that_fails_is_not_lost() -> None:
    """The model's code catches the error and goes on without; the follower raises it."""
    pytest.importorskip("torch")
    parts = worker.Parts()
    with pytest.raises(AttributeError):
        parts.cc_2d(None, get_counts=True)
    assert isinstance(parts.failure, AttributeError)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if "track_people" in name
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The backend satisfies the generated contract."""
    case()
