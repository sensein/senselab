"""Count how often `video.match_boxes` gives a face the track of its own person, on made clips.

    python benchmarks/match_boxes_made.py --seeds 2000 2100

The clips are `home` (up to five people in a room) and `crowd` of
`packages/senselab/tests/video/track_cases_fixture.py`.
Two finders look at the same people: each misses a tenth of the boxes and has boxes of its own size, place, and jitter.
The second finder's boxes are of faces or of whole bodies, and have the right person as their track, so only the
matching is counted. For each pair of rates it prints, of the rows whose person the nearest frame has or has not, how
many got the right track, a wrong one, and none.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy
from senselab.video.tasks.match_boxes import MatchBoxesParams, with_tracks
from senselab_core.kernel.results import Intervals

sys.path.insert(0, str(Path(__file__).parents[1] / "packages/senselab/tests/video"))

import track_cases_fixture as made  # noqa: E402 - the tests are no package

RATES = ((10, 10), (2, 10), (8, 10))
"""The frames a second of the finder of the rows and of that of the tracks."""
MISSED = 0.1
SIZE, PLACE, JITTER = 0.2, 0.1, 0.05
"""How far one finder's face boxes are off in size and place throughout, and from box to box, in widths and heights."""
BODY = (3.2, 6.5)
"""The width and height of a body, in widths and heights of its face."""


def found(
    rng: numpy.random.Generator, clip: tuple[Intervals, numpy.ndarray], fps: float, *, body: bool
) -> tuple[Intervals, numpy.ndarray]:
    """Return a row for each box that a finder gives at `fps`, and one without a box where it has none, and whose."""
    rows, who = clip
    assert rows.values is not None
    every = numpy.unique(rows.start_ns)
    looked = every[numpy.unique(numpy.searchsorted(every, numpy.arange(0, every[-1], round(made.NS / fps))))]
    seen = (who >= 0) & numpy.isin(rows.start_ns, looked) & (rng.random(len(who)) > MISSED)
    face = rows.values[seen, :4]
    middle, size = face[:, :2] + face[:, 2:] / 2, face[:, 2:]
    if body:
        whole = size * BODY * numpy.exp(0.08 * rng.normal(size=size.shape))
        corner = middle - numpy.stack([whole[:, 0] / 2, 0.8 * size[:, 1]], 1) + 0.1 * size * rng.normal(size=size.shape)
    else:
        whole = size * numpy.exp(rng.uniform(-SIZE, SIZE, 2) + JITTER * rng.normal(size=size.shape))
        middle = middle + size * (rng.uniform(-PLACE, PLACE, 2) + JITTER * rng.normal(size=size.shape))
        corner = middle - whole / 2
    empty = numpy.setdiff1d(looked, rows.start_ns[seen])
    start = numpy.concatenate([rows.start_ns[seen], empty])
    person = numpy.concatenate([who[seen].astype(float), numpy.full(len(empty), numpy.nan)])
    boxes = numpy.vstack([numpy.hstack([corner, whole]), numpy.full((len(empty), 4), numpy.nan)])
    names = ("x", "y", "width", "height")
    kept = Intervals(
        start_ns=start,
        end_ns=start + 1,
        label=["T0"] * len(start),
        clock_id="made",
        time_step_ns=1,
        value_names=names,
        value_units=("px",) * 4,
        values=boxes,
    )
    return kept, person


def count(seed: int, which: str, rates: tuple[float, float], *, body: bool, params: MatchBoxesParams) -> numpy.ndarray:
    """Return how many rows got the right track, a wrong one, and none, where the person's box is there and not."""
    clip = getattr(made, which)(30, seed)
    rng = numpy.random.default_rng([seed, *(round(rate) for rate in rates), body])
    rows, person = found(rng, clip, rates[0], body=False)
    boxes, whose = found(rng, clip, rates[1], body=body)
    assert boxes.values is not None
    tracked = boxes.model_copy(
        update={
            "value_names": (*boxes.value_names, "track"),
            "value_units": (*boxes.value_units, "1"),
            "values": numpy.column_stack([boxes.values, whose]),
        }
    )
    given = with_tracks(rows, tracked, params)[0].values
    assert given is not None
    track, frames = given[:, -3], numpy.unique(boxes.start_ns)
    near = frames[numpy.abs(frames[:, None] - rows.start_ns[None]).argmin(axis=0)]
    there = numpy.array([p in whose[boxes.start_ns == t] for p, t in zip(person, near, strict=True)], dtype=bool)
    real = ~numpy.isnan(person)
    kinds = (track == person, ~numpy.isnan(track) & (track != person), numpy.isnan(track))
    return numpy.array([[int((kind & real & of).sum()) for kind in kinds] for of in (there, ~there)])


def main() -> None:
    """Print the counts for each clip, pair of rates, kind of box, and overlap."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs=2, default=(500, 530), help="the first seed, and the one after")
    asked = parser.parse_args()
    for body, overlap in ((False, "smaller"), (False, "union"), (True, "smaller")):
        params = MatchBoxesParams(overlap=overlap)
        for which in ("home", "crowd"):
            for rates in RATES:
                total = sum(count(s, which, rates, body=body, params=params) for s in range(*asked.seeds))
                there, gone = numpy.asarray(total).tolist()
                said = {"boxes": "body" if body else "face", "overlap": overlap, "clips": which, "rates": rates}
                names = ("right", "wrong", "none")
                said |= {"person_there": dict(zip(names, there, strict=True))}
                print(json.dumps(said | {"person_missed": dict(zip(names, gone, strict=True))}), flush=True)


if __name__ == "__main__":
    main()
