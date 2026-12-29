"""Made boxes of people whose tracks are known, by two sets of rules, and the count of what a tracker gets wrong."""

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy
from senselab_core.kernel.results import Intervals

SECONDS = 12
"""How long a case of the first set is."""
NS = 1_000_000_000
COLUMNS = {"face_x": "px", "face_y": "px", "face_width": "px", "face_height": "px", "face_score": "1", "n_faces": "1"}
Path = numpy.ndarray
"""`(frames, 4)`: left, top, right, and bottom of one person's box in each frame, NaN where the person has none."""


class Draw(NamedTuple):
    """What a case is drawn from: its random numbers, the frames' times, and a face's size, speed, and meeting place."""

    rng: numpy.random.Generator
    times: numpy.ndarray
    size: float
    speed: float
    middle: float

    def person(self, x: Any, y: float = 300.0, scale: float = 1.0) -> Path:  # noqa: ANN401 - a number or an array
        """Return the boxes of someone whose place is `x`, `y`: the head sways, and the finder is not exact."""
        n, size = len(self.times), self.size * scale
        kept = numpy.exp(-(self.times[1] - self.times[0]) / 0.7)
        sway = self.rng.normal(size=(n, 2))
        for i in range(1, n):
            sway[i] = kept * sway[i - 1] + numpy.sqrt(1 - kept**2) * sway[i]
        middle = numpy.stack([numpy.broadcast_to(x, n), numpy.full(n, y)], axis=1) + 0.12 * size * sway
        middle = middle + 0.03 * size * self.rng.normal(size=(n, 2))
        half = size * numpy.array([0.5, 0.625]) * (1 + 0.04 * self.rng.normal(size=(n, 2)))
        return numpy.hstack([middle - half, middle + half])

    def walk(self, way: int) -> numpy.ndarray:
        """Return the places of someone who walks through the meeting place, to the right for `way` 1."""
        return self.middle + way * (self.times - SECONDS / 2) * self.speed


def without(path: Path, gone: numpy.ndarray) -> Path:
    """Return `path` with no box in the frames `gone`."""
    return numpy.where(gone[:, None], numpy.nan, path)


def shared(one: Path, other: Path) -> numpy.ndarray:
    """Return the area that two boxes share in each frame."""
    sides = numpy.minimum(one[:, 2:], other[:, 2:]) - numpy.maximum(one[:, :2], other[:, :2])
    area: numpy.ndarray = sides.clip(0).prod(axis=1)
    return area


def area(path: Path) -> numpy.ndarray:
    """Return the area of the box in each frame."""
    found: numpy.ndarray = (path[:, 2:] - path[:, :2]).prod(axis=1)
    return found


def behind(front: Path, back: Path) -> Path:
    """Return `back` without the frames in which `front` covers more than half of it."""
    return without(back, shared(front, back) > 0.5 * area(back))


def cross_seen(d: Draw) -> list[Path]:
    """Two people cross, and the finder sees both all the time."""
    return [d.person(d.walk(1)), d.person(d.walk(-1), 300 + d.rng.uniform(-0.2, 0.2) * d.size, d.rng.uniform(0.8, 1.2))]


def cross(d: Draw) -> list[Path]:
    """Two people cross, one hidden behind the other."""
    first, second = cross_seen(d)
    return [first, behind(first, second)]


def meet_and_turn(d: Draw) -> list[Path]:
    """Two people walk up to each other and back again."""
    apart = numpy.maximum(numpy.abs(d.times - SECONDS / 2) * d.speed, 0.15 * d.size)
    first, second = d.person(d.middle - apart), d.person(d.middle + apart, scale=d.rng.uniform(0.9, 1.1))
    return [first, behind(first, second)]


def returns(d: Draw) -> list[Path]:
    """One person leaves for 4 s and comes back on the other side."""
    left, right = without(d.person(300.0), d.times >= 4), without(d.person(980.0), d.times <= 8)
    return [numpy.where(numpy.isnan(left), right, left)]


def replaced(d: Draw) -> list[Path]:
    """One person leaves, and 0.5 to 4 s later another sits down in the same place."""
    back = 5 + d.rng.uniform(0.5, 4)
    second = d.person(400.0, 300 + 0.1 * d.size, d.rng.uniform(0.75, 1.25))
    return [without(d.person(400.0), d.times >= 5), without(second, d.times <= back)]


def _missed(d: Draw, path: Path) -> Path:
    start = d.rng.uniform(3, 7)
    return without(path, (d.times >= start) & (d.times < start + d.rng.uniform(0.2, 3)))


def missed_still(d: Draw) -> list[Path]:
    """The finder misses someone who sits for 0.2 to 3 s."""
    return [_missed(d, d.person(400.0))]


def missed_walking(d: Draw) -> list[Path]:
    """The finder misses someone who walks for 0.2 to 3 s."""
    return [_missed(d, d.person(100 + 85 * d.times))]


def close(d: Draw) -> list[Path]:
    """Two faces side by side, their boxes touching."""
    beside = 500 + d.rng.uniform(0.95, 1.2) * d.size
    return [d.person(500.0), d.person(beside, 300 + d.rng.uniform(-0.15, 0.15) * d.size, d.rng.uniform(0.85, 1.15))]


def close_missed(d: Draw) -> list[Path]:
    """Two faces side by side, each missed once."""
    return [_missed(d, path) for path in close(d)]


def walk_behind(d: Draw) -> list[Path]:
    """A small face passes behind a large one that stays."""
    large = d.person(d.middle, scale=1.8)
    return [large, behind(large, d.person(d.walk(1), 300 + 0.3 * d.size, 0.7))]


def empty(d: Draw) -> list[Path]:
    """Nobody is in view."""
    return []


CASES: tuple[Callable[[Draw], list[Path]], ...] = (
    cross,
    cross_seen,
    meet_and_turn,
    returns,
    replaced,
    missed_still,
    missed_walking,
    close,
    close_missed,
    walk_behind,
    empty,
)


def rows_of(times: numpy.ndarray, paths: Sequence[Path], tile: str = "T0") -> tuple[Intervals, numpy.ndarray]:
    """Return the rows a face finder gives for `paths`, and the person each row is of, -1 for a frame without a face.

    The order of the rows of a frame changes from frame to frame.
    """
    starts = [round(t * NS) for t in times.tolist()]
    stops = [*starts[1:], 2 * starts[-1] - starts[-2]]
    spans, values, people = [], [], []
    for i in range(len(times)):
        seen = [p for p, path in enumerate(paths) if numpy.isfinite(path[i, 0])]
        for p in seen[i % max(len(seen), 1) :] + seen[: i % max(len(seen), 1)] or [-1]:
            box = numpy.full(4, numpy.nan) if p < 0 else paths[p][i]
            values.append([*box[:2], *(box[2:] - box[:2]), numpy.nan if p < 0 else 0.9, len(seen)])
            spans.append((starts[i], stops[i]))
            people.append(p)
    rows = Intervals(
        start_ns=[start for start, _ in spans],
        end_ns=[stop for _, stop in spans],
        label=[tile] * len(spans),
        clock_id="c",
        time_step_ns=1,
        value_names=tuple(COLUMNS),
        value_units=tuple(COLUMNS.values()),
        values=values,
    )
    return rows, numpy.array(people)


def drawn(case: Callable[[Draw], list[Path]], fps: float, seed: int) -> tuple[Intervals, numpy.ndarray]:
    """Return `rows_of` one draw of `case` at `fps` frames a second."""
    rng = numpy.random.default_rng([seed, CASES.index(case), round(10 * fps)])
    times = numpy.arange(0, SECONDS, 1 / fps)
    draw = Draw(rng, times, rng.uniform(70, 130), rng.uniform(120, 260), rng.uniform(580, 700))
    return rows_of(times, case(draw))


ROOM = numpy.array([1920.0, 1080.0])
"""The width and height of the picture of the second set."""


def _visit(rng: numpy.random.Generator, times: numpy.ndarray) -> Path:
    """Return the boxes of someone who stops here and there, comes closer or goes off, and may leave and return."""
    clock, size = 0.0, float(numpy.exp(rng.uniform(numpy.log(40), numpy.log(250))))
    knots, places = [0.0], [[*rng.uniform(0.05, 0.95, 2) * ROOM, numpy.log(size)]]
    while clock < times[-1]:
        stay = rng.exponential(2.0)
        goal = [*rng.uniform(-0.1, 1.1, 2) * ROOM, places[-1][2] + rng.normal(0, 0.25)]
        far = float(numpy.linalg.norm(numpy.subtract(goal, places[-1])[:2]))
        knots += [clock + stay + 1e-3, clock + stay + far / (size * rng.uniform(0.4, 3.0)) + 2e-3]
        places += [places[-1], goal]
        clock = knots[-1]
    at = numpy.searchsorted(knots, times, side="right").clip(1, len(knots) - 1)
    before, after = numpy.array(places)[at - 1], numpy.array(places)[at]
    share = (times - numpy.array(knots)[at - 1]) / (numpy.array(knots)[at] - numpy.array(knots)[at - 1])
    share = share.clip(0, 1)
    held = before + (after - before) * (share**2 * (3 - 2 * share))[:, None]
    sizes = numpy.exp(held[:, 2])
    nod = 0.1 * sizes * numpy.sin(2 * numpy.pi * rng.uniform(0.2, 0.8) * times + rng.uniform(0, 6))
    middle = held[:, :2] + numpy.stack([rng.normal() * nod, rng.normal() * nod], axis=1)
    middle = middle + 0.025 * sizes[:, None] * rng.standard_t(3, size=(len(times), 2))
    half = sizes[:, None] / 2 * numpy.array([1.0, 1.3]) * numpy.exp(0.05 * rng.standard_t(3, size=(len(times), 2)))
    out = ((middle < 0) | (middle > ROOM)).any(axis=1)
    return without(numpy.hstack([middle - half, middle + half]), out)


def _unseen(rng: numpy.random.Generator, times: numpy.ndarray) -> numpy.ndarray:
    """Return the frames in which a finder misses someone: one in 25 alone, and stretches of 0.8 s on average."""
    gone = rng.random(len(times)) < 0.04
    clock = rng.exponential(8.0)
    while clock < times[-1]:
        stop = clock + rng.exponential(0.8)
        gone |= (times >= clock) & (times < stop)
        clock = stop + rng.exponential(8.0)
    return gone


def crowd(fps: float, seed: int) -> tuple[Intervals, numpy.ndarray]:
    """Return `rows_of` 20 s of two to six people who come and go, as a finder with the errors of a real one gives them.

    The larger face hides one that it covers by 40 %, and of two that share over 0.3 of their area one is left. The
    frames' times are uneven. A box where nobody is, for one frame or for good, is a person of its own.
    """
    rng = numpy.random.default_rng([seed, round(10 * fps), 7])
    count = round(20 * fps)
    times = (numpy.arange(count) + rng.uniform(-0.2, 0.2, count)) / fps
    times = times - times[0]
    paths = [_visit(rng, times) for _ in range(rng.integers(2, 7))]
    if rng.random() < 0.3:
        corner = rng.uniform(0, 0.8, 2) * ROOM
        paths.append(numpy.array([*corner, *(corner + (90, 110))]) + rng.normal(0, 2, (count, 4)))
    paths.sort(key=lambda path: -float(numpy.nan_to_num(numpy.nanmedian(area(path)))))
    for i in range(len(paths)):
        for near in paths[:i]:
            both = numpy.nan_to_num(shared(near, paths[i]))
            hidden = (both > 0.4 * area(paths[i])) | (both > 0.3 * (area(near) + area(paths[i]) - both))
            paths[i] = without(paths[i], hidden)
    paths = [without(path, _unseen(rng, times)) for path in paths]
    for i in numpy.flatnonzero(rng.random(count) < 0.02).tolist():
        one = numpy.full((count, 4), numpy.nan)
        size, corner = rng.uniform(40, 200), rng.uniform(0, 0.9, 2) * ROOM
        one[i] = [*corner, *(corner + size)]
        paths.append(one)
    return rows_of(times, paths)


def _walk(rng: numpy.random.Generator, times: numpy.ndarray) -> numpy.ndarray:
    """Return the place of a head in meters, right, down, and away from the camera, of someone who sits or walks about.

    The speed wanders around 0, up to about 1 m/s for an adult and 1.8 for a child; a wall turns it around.
    """
    child, sits = rng.random() < 0.4, rng.random() < 0.4
    pace = 0.03 if sits else (0.9 if child else 0.5)
    place = numpy.array([rng.uniform(-2, 2), rng.uniform(1.2, 4.5)])
    speed, found = rng.normal(0, pace, 2), []
    for step in numpy.diff(times, prepend=times[0]).tolist():
        kept = numpy.exp(-step / 1.5)
        speed = kept * speed + numpy.sqrt(1 - kept**2) * rng.normal(0, pace, 2)
        place = place + speed * step
        speed = numpy.where((place < [-2.5, 0.8]) | (place > [2.5, 5.0]), -speed, speed)
        found.append(place.clip([-2.5, 0.8], [2.5, 5.0]))
    height = (0.35 if child else 0.0) + (0.25 if sits else 0.0) + 0.02 * numpy.sin(8 * times + rng.uniform(0, 6))
    return numpy.column_stack([numpy.array(found)[:, 0], height, numpy.array(found)[:, 1]])


def _turned(rng: numpy.random.Generator, times: numpy.ndarray) -> numpy.ndarray:
    """Return the frames in which someone looks away so far that no face is seen: some seconds, now and then."""
    away, state = [], False
    for step in numpy.diff(times, prepend=times[0]).tolist():
        if rng.random() < 1 - numpy.exp(-step / (1.5 if state else 5.0)):
            state = not state
        away.append(state)
    return numpy.array(away)


def home(fps: float, seed: int) -> tuple[Intervals, numpy.ndarray]:
    """Return `rows_of` 30 s of a room with one to five people, adults and children, as one camera at home sees it.

    People are placed in meters and seen through a lens 60 degrees wide in 1280 x 720 pixels. A face is found the more
    often the larger it is, not when it is turned away, and not when a nearer one covers its middle. The camera shakes.
    Some hands or toys are taken for a face for a while. Frames are dropped, and boxes are in steps of 2 pixels.
    """
    rng = numpy.random.default_rng([seed, round(10 * fps), 23])
    times = numpy.arange(round(30 * fps)) / fps
    times = times[(rng.random(len(times)) > 0.05) | (times == 0)]
    count, focus = len(times), 640 / numpy.tan(numpy.pi / 6)
    shake = numpy.cumsum(rng.normal(0, 1.5, (count, 2)), axis=0)
    shake = shake - 0.9 * shake.mean(axis=0)
    seen: list[tuple[numpy.ndarray, Path]] = []
    for _ in range(rng.integers(1, 6)):
        place = _walk(rng, times)
        middle = focus * place[:, :2] / place[:, 2:] + (640, 300) + shake
        half = focus * numpy.array([0.075, 0.1]) / place[:, 2:]
        found = rng.random(count) < 0.98 - 0.4 * numpy.exp(-half[:, 1] / 12)
        middle = middle + 0.06 * half * rng.normal(size=(count, 2))
        path = numpy.hstack([middle - half, middle + half * rng.uniform(0.95, 1.05, (count, 2))])
        off = ((middle < 0) | (middle > (1280, 720))).any(axis=1)
        seen.append((place[:, 2], without(path, off | ~found | _turned(rng, times))))
    paths = []
    for depth, path in seen:
        middle, hidden = (path[:, :2] + path[:, 2:]) / 2, numpy.zeros(count, dtype=bool)
        for other, near in seen:
            inside = (middle > near[:, :2]).all(axis=1) & (middle < near[:, 2:]).all(axis=1)
            hidden |= (other < depth) & inside
        paths.append(2 * (without(path, hidden) / 2).round())
    for _ in range(rng.poisson(1.5)):
        start, corner, size = rng.uniform(0, 28), rng.uniform(0, 0.9, 2) * (1280, 720), rng.uniform(25, 90)
        wrong = numpy.array([*corner, *(corner + size)]) + rng.normal(0, 0.05 * size, (count, 4))
        paths.append(without(wrong, (times < start) | (times > start + rng.exponential(1.0))))
    return rows_of(times, paths)


def _pan(rng: numpy.random.Generator, times: numpy.ndarray, degrees: float) -> numpy.ndarray:
    """Return where a camera points, in degrees: it rests, turns by up to 45 to a side at `degrees` a second, rests."""
    knots, ways, clock, way = [0.0], [0.0], 0.0, 0.0
    while clock < times[-1]:
        rest, goal = rng.exponential(1.0) + 0.3, rng.uniform(-45, 45)
        knots += [clock + rest, clock + rest + abs(goal - way) / degrees + 0.01]
        ways += [way, goal]
        clock, way = knots[-1], goal
    held: numpy.ndarray = numpy.interp(times, knots, ways)
    return held


def turning(fps: float, seed: int, degrees: float) -> tuple[Intervals, numpy.ndarray]:
    """Return `rows_of` 20 s of three to five people who stand or stroll in a loose row, seen by a phone that turns.

    The camera turns back and forth at `degrees` a second, with rests, and its hand trembles. The lens is 60 degrees
    wide in 1280 x 720 pixels. While it turns, faces are missed more often.
    """
    rng = numpy.random.default_rng([seed, round(10 * fps), round(degrees), 41])
    times = numpy.arange(round(20 * fps)) / fps
    count, focus, people = len(times), 640 / numpy.tan(numpy.pi / 6), int(rng.integers(3, 6))
    pan = _pan(rng, times, degrees) + 0.3 * numpy.sin(9 * times + rng.uniform(0, 6))
    moving = numpy.abs(numpy.gradient(pan, times)) > 0.5 * degrees
    tremble = numpy.cumsum(rng.normal(0, 1.0, count))
    paths = []
    for i in range(people):
        side = (i - (people - 1) / 2) * rng.uniform(0.6, 1.1) + 0.15 * numpy.sin(rng.uniform(0.2, 1.0) * times + i)
        away = rng.uniform(1.6, 3.5) + 0.1 * numpy.sin(rng.uniform(0.2, 0.8) * times)
        angle = numpy.degrees(numpy.arctan2(side, away)) - pan
        far = numpy.hypot(side, away)
        middle = numpy.stack(
            [640 + focus * numpy.tan(numpy.radians(angle.clip(-80, 80))), 330 + rng.uniform(-60, 60) + tremble], axis=1
        )
        half = focus * numpy.array([0.08, 0.105]) / far[:, None]
        middle = middle + 0.05 * half * rng.normal(size=(count, 2))
        path = numpy.hstack([middle - half, middle + half * rng.uniform(0.94, 1.06, (count, 2))])
        out = (numpy.abs(angle) > 30) | (middle[:, 1] < 0) | (middle[:, 1] > 720)
        paths.append(without(path, out | (rng.random(count) < numpy.where(moving, 0.12, 0.03))))
    for i in range(people):
        for near in paths[:i]:
            both = numpy.nan_to_num(shared(near, paths[i]))
            paths[i] = without(paths[i], both > 0.3 * (area(near) + area(paths[i]) - both))
    return rows_of(times, paths)


def seated(fps: float, seed: int, degrees: float = 0.0) -> tuple[Intervals, numpy.ndarray]:
    """Return `rows_of` 20 s of people who sit in a row, a box in twelve missed, seen by a camera that turns one way.

    At 0 `degrees` a second all three to six stay in view. Otherwise the row is so long that people leave the picture at
    one side and enter at the other.
    """
    rng = numpy.random.default_rng([seed, round(10 * fps), round(degrees), 43])
    times, size = numpy.arange(round(20 * fps)) / fps, rng.uniform(60, 110)
    step = size * rng.uniform(1.2, 2.0)
    turn = times * degrees * 1280 / 60
    people = int(rng.integers(3, 7)) if degrees == 0 else int((1280 + turn[-1]) / step)
    paths = []
    for i in range(people):
        across = (640 + (i - (people - 1) / 2) * step if degrees == 0 else (i + 0.5) * step) + rng.normal(
            0, 0.05 * size
        )
        middle = numpy.stack([across - turn, numpy.full(len(times), 300 + rng.uniform(-20, 20))], axis=1)
        middle = middle + rng.normal(0, 0.03 * size, (len(times), 2))
        half = size / 2 * numpy.array([1, 1.25]) * rng.uniform(0.96, 1.04, (len(times), 2))
        out = (middle[:, 0] < 0) | (middle[:, 0] > 1280)
        paths.append(without(numpy.hstack([middle - half, middle + half]), out | (rng.random(len(times)) < 0.08)))
    return rows_of(times, paths)


def swaps_and_breaks(people: numpy.ndarray, tracks: numpy.ndarray) -> tuple[int, int]:
    """Return how often a track goes over to another person, and how often a person gets a track that is new."""
    on: dict[float, int] = {}
    of: dict[int, float] = {}
    swaps = breaks = 0
    for person, track in zip(people.tolist(), tracks.tolist(), strict=True):
        if person < 0 or numpy.isnan(track):
            continue
        swaps += on.get(track, person) != person
        breaks += of.get(person, track) != track and track not in on
        on[track], of[person] = person, track
    return swaps, breaks
