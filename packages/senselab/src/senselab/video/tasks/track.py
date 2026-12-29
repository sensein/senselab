"""`video.track`: which boxes of a video are of one person, from their places alone.

The backend `numpy` and its worker (`load`, `handle`) are this module. It runs no model.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from operator import itemgetter
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import UnsupportedInput
from senselab_worker.notes import validation
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series
from senselab.video.tile_rows import BOX

WORKER_MODULE = "senselab.video.tasks.track"
TRACK = "track"
"""The column of the number of each box's track."""
TRACKS = {TRACK: "1", "boxes": "1", "longest_gap": "s", "ended_unclear": "1"}
"""The columns of `tracks` and their units."""
SLOW_TILES = "tiles_with_few_boxes_a_second"
"""The count in the result's note."""
_SETTINGS_FILE = "video/data/track.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(_SETTINGS_FILE), "track.yaml")
"""The packaged settings, and the tag of their file under `format`."""
FAR = 1e6  # invariant: a cost over that of any match, so that as many boxes as can be are matched


class TrackParams(TaskParams):
    """Params of `video.track`; `lost_s` and `margin` have the packaged value when None."""

    box: str | None = Field(
        default=None,
        description="What the names of the box's columns start with: `face_` for `face_x`, `face_y`, `face_width`, and "
        "`face_height`, an empty text for `x`, `y`, `width`, and `height`. None: the only box the rows have.",
        examples=["face_"],
    )
    min_score: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="The lowest score of a box that is followed, in the column `score` of the same start as the box's; "
        "a box under it has no track. None: every box the finder gave.",
        examples=[0.7],
    )
    lost_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="The most seconds from one box of a person to the next. After a longer time, whoever is there gets "
        "a new track. Longer bridges more gaps, and joins more often someone who took another's place. None: the "
        "packaged value.",
        examples=[2.0],
    )
    margin: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="How much worse than the best match the next best must be for a track to go on, in sizes of a box. "
        "Both tracks end where it is less. A lower value gives longer tracks, and in a crowd more of them go "
        "over to someone else in silence; a higher one ends more tracks. 0 always takes the best match. None: the "
        "packaged value.",
        examples=[0.5],
    )


@task(
    name="video.track",
    version="4",
    kind="transform",
    data_sources=(_SETTINGS_FILE,),
    input_forms={"boxes": "senselab.video.tasks.forms:boxed"},
    other_counts={"tiles_with_few_boxes_a_second": "tiles with too few boxes a second to follow people well"},
)
class Track:
    """Give each box a number, the same for the boxes of one person as long as that is clear, by their places alone.

    `boxes` are the rows of any tool that finds faces, people, or objects: a row per box and frame, labeled by its tile,
    with the four columns of its box. The output `boxes` has the same rows in the same order with one column more,
    `track`: whole numbers from 1 on, no two tiles having one in common. They start again in each recording, so track 1
    of one is nobody of another. A row without a box, or with a score under
    `min_score`, has none (NaN). Embeddings paired with the rows still match them. Nothing is picked, joined, or left
    out: `signal.select_rows` with `column="track"` keeps the rows of one person.

    A track is a person who is followed for as long as the places leave no doubt. Where two people could be exchanged,
    as when they meet, both tracks end and new ones begin, since pieces can be joined later and nothing shows a swap. So
    one person normally has several tracks. `tracks` has a row for each, from its first box to the end of its last, with
    the number of its `boxes`, the `longest_gap` without one in seconds, and `ended_unclear`, 1 where it ended because
    of such a doubt and 0 where nobody was found for `lost_s` or the rows end. Which tracks are one person can be asked
    of their faces, by `video.face_embeddings` and `signal.group_embeddings`.

    `margin` says how cautious this is. A lower one gives longer tracks, and in a crowd more of them go over to someone
    else, which nothing shows; a higher one ends more tracks. With 0.1, the packaged value, in 401 real videos of
    children and adults who play, with at 10 frames a second every head labeled, 867 people got 35 new tracks, and no
    track went over. Where people overlap it does worse: in 25 videos of dancers, with every body labeled, at 10 a
    second a track went over 223 times in 112,654 boxes, and 273 people got 2,330 new tracks.

    A camera that turns moves everyone at once, so that each stands where the neighbor was. Where three or more
    tracks agree on one shift, it is followed; where the boxes fit as well without it, the tracks end. In 40 made
    clips of three to five people in a row, at 10 boxes a second and a turn of 40 degrees a second, a track still
    went over 93 times in 19,280 boxes, and people got 5,729 new tracks. Two cases stay wrong, as the boxes do not
    show them: a fast turn while people enter or leave, where most tracks are of no use, and a fast turn with one or
    two people in view. Where the camera turns fast, look at the video before you use a track.

    Each tile is a camera of its own, and is followed alone. A cut, or another camera in the same tile, is not
    noticed and can join two people in one track. Of two boxes on one face the track goes on with the better one, or
    ends where they fit about alike. Someone who comes back after `lost_s` has a new track, and someone who sits
    down in another's place within it can get the other's.

    The finder's rate matters, and the packaged one of the face tools, 2 frames a second, is too low: in 1,000 boxes
    a track went over about 2 times at 6 boxes a second, 6 at 4, and 10 at 2. Set the finder's `fps` to 10 or more.
    The result's record counts the tiles with fewer than 6 boxes a second (`tiles_with_few_boxes_a_second`, under
    `senselab:validation`), and the log says how many there were; they are followed all the same. At 2 a second half
    of the tracks of the made clips were a single box. With frames further apart than `lost_s` each box is a track
    of its own.

    The time grows fast with the people in one tile: an hour at 10 frames a second takes about 20 seconds with 5 people,
    and about 20 minutes with 30.
    """

    inputs = {"boxes": Intervals}
    outputs = {"boxes": Intervals, "tracks": Intervals}
    Params = TrackParams


@series.host_backend(
    "video.track", WORKER_MODULE, version="4", requirements=("numpy", "pyyaml", "scipy"), data_sources=(_SETTINGS_FILE,)
)
class Numpy:
    """The best assignment of boxes to tracks, and none where the next best is as good."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


@dataclass
class _Followed:
    """One track that can go on, or a lost one that a new box can fit best.

    It has its number, the size of its last box, and the times in seconds and the middles of its last boxes.
    """

    number: int
    size: float = 0.0
    times: list[float] = field(default_factory=list)
    middles: list[numpy.ndarray] = field(default_factory=list)

    def since(self, now: float) -> float:
        """Return the seconds from its last box to `now`, to the nanosecond."""
        return round(now - self.times[-1], 9)

    def expected(self, now: float, fewest: int) -> numpy.ndarray:
        """Return where the middle is at `now`, had the person moved on evenly; the last one, of too few boxes."""
        last = self.middles[-1]
        if len(self.times) < fewest:
            return last
        times, middles = numpy.array(self.times), numpy.array(self.middles)
        off = times - times.mean()
        speed = (off[:, None] * (middles - middles.mean(axis=0))).sum(axis=0) / (off**2).sum()
        place: numpy.ndarray = last + speed * (now - times[-1])
        return place

    def add(self, now: float, middle: numpy.ndarray, size: float, settings: Mapping[str, float]) -> None:
        """Add a box, and forget those that say nothing of the movement any more."""
        self.times.append(now)
        self.middles.append(middle)
        self.size = size
        old = sum(t < now - settings["motion_s"] for t in self.times)
        old = max(0, min(old, len(self.times) - int(settings["motion_boxes"])))
        del self.times[:old], self.middles[:old]


def reaches(live: Sequence[_Followed], now: float, settings: Mapping[str, float]) -> numpy.ndarray:
    """Return how badly a box may fit each track: more, the longer nobody was seen there, up to `reach`."""
    gaps = numpy.array([one.since(now) for one in live])
    return numpy.minimum(settings["reach_at_once"] + settings["reach_per_s"] * gaps, settings["reach"])


def fits(off: numpy.ndarray, had: numpy.ndarray, sizes: numpy.ndarray, reach: numpy.ndarray) -> numpy.ndarray:
    """Return how badly each box fits each track, `(tracks, boxes)`, infinite out of a track's `reach`.

    It is the distance from the expected place in sizes of a box, plus the logarithm of the change of size. `off` is
    each box's place less the expected one, `(tracks, boxes, 2)`, `had` the size of each track's last box, and `sizes`
    those of the boxes.
    """
    cost = numpy.linalg.norm(off, axis=2) / numpy.sqrt(had[:, None] * sizes) + numpy.abs(
        numpy.log(sizes / had[:, None])
    )
    return numpy.where(cost <= reach[:, None], cost, numpy.inf)


def matched(cost: numpy.ndarray) -> dict[int, int]:
    """Return the box of each track in the assignment of least `cost` of as many as can be."""
    from scipy.optimize import linear_sum_assignment  # noqa: PLC0415 - loads slowly

    tracks, boxes = linear_sum_assignment(numpy.minimum(cost, FAR))
    return {int(i): int(j) for i, j in zip(tracks, boxes, strict=True) if numpy.isfinite(cost[i, j])}


def turned(  # noqa: PLR0913 - the four of `fits`, which tracks count, and the settings
    off: numpy.ndarray,
    had: numpy.ndarray,
    sizes: numpy.ndarray,
    reach: numpy.ndarray,
    seen: numpy.ndarray,
    settings: Mapping[str, float],
) -> tuple[numpy.ndarray, set[int]]:
    """Return the `fits` once the turn of the camera is taken out, and the tracks for which it is not clear.

    A turn moves all boxes by one shift, and each shift that brings a track `seen` to a box is tried. The best is the
    one with the least cost over those tracks, one without a box having its `reach`, and `turn_cost` more for each size
    of a box that it is long. Another within `turn_margin` of it, that gives as many tracks a box, leaves unclear those
    it gives another one. The best shift of fewer than `turn_tracks` is not taken out, and leaves them unclear too.
    So does one where the boxes fit without a shift as well, but for a track that has none: a box may just be missed.
    """
    cost = fits(off, had, sizes, reach)
    if seen.sum() < 2 or len(sizes) < 2:  # noqa: PLR2004 - one box alone tells no turn
        return cost, set()
    tried: list[tuple[float, numpy.ndarray, dict[int, int]]] = []
    each, usual = numpy.flatnonzero(seen).tolist(), float(numpy.median(had[seen]))
    for shift in [numpy.zeros(2), *off[seen].reshape(-1, 2)]:
        cost = fits(off - shift, had, sizes, reach)
        far = settings["turn_cost"] * float(numpy.linalg.norm(shift)) / usual
        least = numpy.minimum(cost[seen].min(axis=1), reach[seen]).sum() + far
        if tried and least >= min(tried, key=itemgetter(0))[0] + settings["turn_margin"]:
            continue
        pairs = matched(cost)
        if not tried or sum(i in pairs for i in each) > 1:
            tried.append((far + sum(cost[i, pairs[i]] if i in pairs else reach[i] for i in each), cost, pairs))
    best, cost, pairs = min(tried, key=itemgetter(0))
    count = sum(i in pairs for i in each)
    if count < settings["turn_tracks"]:
        (_, cost, pairs), count = tried[0], 0
    others = [
        found
        for total, _, found in tried
        if total < best + settings["turn_margin"] and sum(i in found for i in each) >= count
    ]
    _, still, unmoved = tried[0]
    if sum(still[i, unmoved[i]] for i in each if i in unmoved) < best + settings["turn_margin"]:
        others.append(unmoved)
    return cost, {i for i in range(len(had)) if any(found.get(i) != pairs.get(i) for found in others)}


def unclear(cost: numpy.ndarray, pairs: Mapping[int, int], reach: numpy.ndarray, margin: float) -> set[int]:
    """Return the tracks that another match, worse by less than `margin`, would give another box.

    The other match exchanges the boxes of two tracks, gives a track's box to one without any, or gives a track a box
    that no track has. A box out of a track's `reach` counts as that.
    """
    held, new = numpy.minimum(cost, reach[:, None]), set(range(cost.shape[1])) - set(pairs.values())
    found: set[int] = set()
    for i, j in pairs.items():
        for other in range(len(cost)):
            if other == i or not numpy.isfinite(cost[other, j]):
                continue
            its = pairs.get(other)
            worse = held[other, j] - held[i, j] + (0 if its is None else held[i, its] - held[other, its])
            if worse < margin:
                found |= {i, other}
        if any(numpy.isfinite(cost[i, k]) and cost[i, k] - cost[i, j] < margin for k in new):
            found.add(i)
    return found


def follow(
    times: numpy.ndarray, boxes: numpy.ndarray, settings: Mapping[str, float]
) -> tuple[numpy.ndarray, dict[int, bool]]:
    """Return the track of each of the `boxes` of one tile, from 0 on, and whether each ended in doubt.

    A box that fits a lost track best begins a new one, so that nobody else's goes on with it. `times` are in seconds,
    one for each row `x, y, width, height`, and boxes of one time are of one frame.
    """
    numbers = numpy.zeros(len(times), dtype=numpy.int64)
    ended: dict[int, bool] = {}
    live: list[_Followed] = []
    middles, sizes = boxes[:, :2] + boxes[:, 2:] / 2, numpy.sqrt(boxes[:, 2] * boxes[:, 3])
    order = numpy.argsort(times, kind="stable")
    edges = numpy.flatnonzero(numpy.diff(times[order])) + 1
    for rows in numpy.split(order, edges) if len(order) else []:
        now = float(times[rows[0]])
        live = [one for one in live if one.since(now) <= max(settings["remembered_s"], settings["lost_s"])]
        lost = {i for i, one in enumerate(live) if one.since(now) > settings["lost_s"]}
        places = numpy.array([one.expected(now, int(settings["motion_boxes"])) for one in live]).reshape(-1, 1, 2)
        had, reach = numpy.array([one.size for one in live]), reaches(live, now, settings)
        seen = numpy.array([i not in lost for i in range(len(live))], dtype=bool)
        cost, either = turned(middles[rows] - places, had, sizes[rows], reach, seen, settings)
        pairs = matched(cost)
        doubtful = either | unclear(cost, pairs, reach, settings["margin"])
        ended.update({live[i].number: True for i in doubtful - lost})
        of = {j: live[i] for i, j in pairs.items() if i not in doubtful | lost}
        live = [one for i, one in enumerate(live) if i not in doubtful | (lost & set(pairs))]
        for j, row in enumerate(rows):
            if j not in of:
                of[j] = _Followed(len(ended))
                ended[of[j].number] = False
                live.append(of[j])
            of[j].add(now, middles[row], float(sizes[row]), settings)
            numbers[row] = of[j].number
    return numbers, ended


def box_columns(rows: Intervals, start: str | None) -> tuple[str, list[int]]:
    """Return what the names of the box's columns start with, and their positions in `BOX`'s order.

    Raises:
        UnsupportedInput: the rows have no such box, or several and `start` is None, or its units differ, or they have a
            track already.
    """
    names = rows.value_names
    held = [n.removesuffix(BOX[0]) for n in names if n.endswith(BOX[0])]
    held = [s for s in held if all(s + side in names for side in BOX)]
    if TRACK in names:
        raise UnsupportedInput(f"the rows have a column {TRACK!r} already: give the rows of the finder")
    if start is None and len(held) != 1:
        choice = f"name one with `box`: {held}" if held else f"a box is the columns {', '.join(BOX)}, as in `face_x`"
        raise UnsupportedInput(f"the rows have the columns {list(names)}; {choice}")
    start = held[0] if start is None else start
    if start not in held:
        raise UnsupportedInput(f"the rows have no box whose columns start with {start!r}, only {held}")
    columns = [names.index(start + side) for side in BOX]
    if len({rows.value_units[c] for c in columns}) != 1:
        raise UnsupportedInput(f"the four columns of the box {start!r} are not of one unit")
    return start, columns


def _boxes(rows: Intervals, params: TrackParams) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return the box of every row, and which rows are followed.

    Raises:
        UnsupportedInput: as `box_columns`, or `min_score` is given and the rows have no score.
    """
    start, columns = box_columns(rows, params.box)
    values = rows.values if rows.values is not None else numpy.zeros((0, len(rows.value_names)))
    boxes = values[:, columns].astype(numpy.float64)
    use = numpy.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > 0).all(axis=1)
    if params.min_score is not None:
        if f"{start}score" not in rows.value_names:
            raise UnsupportedInput(f"`min_score` reads the column {start + 'score'!r}, and the rows have none")
        use &= values[:, rows.value_names.index(f"{start}score")] >= params.min_score
    return boxes, use


def _table(rows: Intervals, numbers: numpy.ndarray, ended: Mapping[int, bool]) -> Intervals:
    """Return one row for each of the tracks `numbers`, from 1 on and NaN for none, that the `rows` are of."""
    spans, values, first = [], [], []
    order = numpy.lexsort((rows.start_ns, numbers))
    order = order[numpy.isfinite(numbers[order])]
    for one in numpy.split(order, numpy.flatnonzero(numpy.diff(numbers[order])) + 1) if len(order) else []:
        starts, ends = rows.start_ns[one], rows.end_ns[one]
        gap = max(0, int((starts[1:] - ends[:-1]).max(initial=0)))
        number = int(numbers[one[0]])
        first.append(one[0])
        spans.append((int(starts[0]), int(ends.max())))
        values.append([number, len(one), gap / NS_PER_S, ended[number]])
    held = numpy.array(spans, dtype=numpy.int64).reshape(-1, 2)
    return Intervals(
        start_ns=held[:, 0],
        end_ns=held[:, 1],
        label=rows.label[numpy.array(first, dtype=numpy.int64)],
        clock_id=rows.clock_id,
        time_step_ns=rows.time_step_ns,
        value_names=tuple(TRACKS),
        value_units=tuple(TRACKS.values()),
        values=numpy.array(values, dtype=numpy.float64).reshape(-1, len(TRACKS)),
    )


def tracked(rows: Intervals, params: TrackParams) -> tuple[Intervals, Intervals]:
    """Return `rows` with the column `TRACK`, and the table of the tracks.

    Raises:
        UnsupportedInput: as `box_columns`, or `min_score` is given and the rows have no score.
    """
    boxes, use = _boxes(rows, params)
    given = params.model_dump(exclude={"box", "min_score"}, exclude_none=True)
    settings = {**SETTINGS, **given}
    local: list[tuple[int, int, int]] = []
    doubts: dict[tuple[int, int], bool] = {}
    for tile, name in enumerate(dict.fromkeys(rows.label.tolist())):
        held = numpy.flatnonzero(use & (rows.label == name))
        numbers, ended = follow(rows.start_ns[held] / NS_PER_S, boxes[held], settings)
        doubts.update({(tile, number): doubt for number, doubt in ended.items()})
        local += [(int(row), tile, int(number)) for row, number in zip(held, numbers, strict=True)]
    column = numpy.full(len(rows.start_ns), numpy.nan)
    whole: dict[tuple[int, int], int] = {}
    for row, tile, number in sorted(local, key=lambda one: (rows.start_ns[one[0]], one[0])):
        column[row] = whole.setdefault((tile, number), len(whole) + 1)
    values = rows.values if rows.values is not None else numpy.zeros((len(column), 0))
    with_track = rows.model_copy(
        update={
            "value_names": (*rows.value_names, TRACK),
            "value_units": (*rows.value_units, TRACKS[TRACK]),
            "values": numpy.column_stack([values, column]),
        }
    )
    return with_track, _table(rows, column, {whole[key]: doubt for key, doubt in doubts.items()})


def slow_tiles(rows: Intervals) -> int:
    """Return how many tiles have fewer frames a second than the packaged `usual_rate_hz`.

    The rate is that of the median step, to a tenth, as frames are not evenly apart.
    """
    found = 0
    for name in dict.fromkeys(rows.label.tolist()):
        steps = numpy.diff(numpy.unique(rows.start_ns[rows.label == name]))
        found += bool(len(steps)) and round(NS_PER_S / float(numpy.median(steps)), 1) < SETTINGS["usual_rate_hz"]
    return found


def _work(inputs: Mapping[str, Any], params: TrackParams) -> dict[str, Any]:
    boxes, tracks = tracked(series.series_of(inputs["boxes"]), params)
    return {"boxes": boxes, "tracks": tracks}


def _notes(inputs: Mapping[str, Any], params: TrackParams) -> list[dict[str, Any]]:  # noqa: ARG001 - a `Notes`
    return [validation("video.track", {SLOW_TILES: slow_tiles(series.series_of(inputs["boxes"]))})]


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"boxes": ..., "tracks": ...}}` per item with its note, or its error."""
    return series.run_items(items, params, TrackParams, _work, _notes)
