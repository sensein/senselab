"""Count swaps and breaks of `video.track` and of the known trackers on the made clips of its tests.

    uv run --with trackers==2.7.1 --with norfair==2.3.0 python benchmarks/compare_trackers.py turning --fps 10

`SET` is one of the sets of `packages/senselab/tests/video/track_cases_fixture.py`. For each rate it prints a line per
tracker: how often a track went over to another person, how often a person got a new track, and how many boxes got none.
The known trackers get the box alone, with a score of 1, are told to give a track from the first box they can, and wait
1 s for a person. Their other settings are their defaults, except as `KNOWN` says. BoT-SORT gets no pictures, so it
cannot take out the camera. `video.track` was fitted by hand on `cases`, `crowd`, and other clips and seeds of a
camera that turns; the known ones were not.
"""

import argparse
import importlib
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy
from senselab.video.tasks.track import TrackParams, tracked
from senselab_core.kernel.results import Intervals

sys.path.insert(0, str(Path(__file__).parents[1] / "packages/senselab/tests/video"))

import track_cases_fixture as made  # noqa: E402 - the tests are no package

LOST_S = 1.0
RATES = {
    "cases": (10, 5, 3, 2, 1),
    "crowd": (25, 10, 5, 3, 2, 1),
    "home": (30, 12, 6, 4, 2, 1),
    "turning": (10, 6),
    "seated": (10, 6),
}
DEGREES = {"turning": (10, 20, 30, 40, 50, 60), "seated": (0, 4, 40)}
KNOWN: dict[str, dict[str, Any]] = {
    "SORT": {"track_activation_threshold": 0.1},
    "ByteTrack": {},
    "OCSORT": {},
    "BoTSORT": {"enable_cmc": False},
    "CBIoU": {},
}
Clip = tuple[Intervals, numpy.ndarray]
Tracker = Callable[[Intervals, float], numpy.ndarray]


def clips(which: str, fps: float) -> Iterator[tuple[str, list[Clip]]]:
    """Yield the clips of a set at `fps`, those of a camera that turns for each of its speeds."""
    if which == "cases":
        yield "", [made.drawn(case, fps, 1000 + seed) for case in made.CASES for seed in range(40)]
    elif which in DEGREES:
        for speed in DEGREES[which]:
            yield f", {speed} degrees a second", [getattr(made, which)(fps, seed, speed) for seed in range(200, 240)]
    else:
        yield "", [getattr(made, which)(fps, seed) for seed in range(100)]


def frames(rows: Intervals) -> Iterator[tuple[float, numpy.ndarray, numpy.ndarray]]:
    """Yield each frame's time in seconds, the positions of its rows with a box, and their corners."""
    values = rows.values
    assert values is not None
    for time in numpy.unique(rows.start_ns):
        at = numpy.flatnonzero((rows.start_ns == time) & numpy.isfinite(values[:, 0]))
        yield time / 1e9, at, numpy.hstack([values[at, :2], values[at, :2] + values[at, 2:4]])


def of_trackers(name: str, settings: dict[str, Any]) -> Tracker:
    """Return a tracker of the package `trackers`."""

    def run(rows: Intervals, fps: float) -> numpy.ndarray:
        detections = importlib.import_module("supervision").Detections
        tracker = getattr(importlib.import_module("trackers"), f"{name}Tracker")(
            frame_rate=fps, lost_track_buffer=round(30 * LOST_S), minimum_consecutive_frames=1, **settings
        )
        found = numpy.full(len(rows.start_ns), numpy.nan)
        for time, at, corners in frames(rows):
            seen = detections(xyxy=corners, confidence=numpy.ones(len(at)), data={"row": at})
            given = tracker.update(seen, timestamp=time)
            if len(given):
                found[given.data["row"]] = numpy.where(given.tracker_id < 0, numpy.nan, given.tracker_id)
        return found

    return run


def norfair(rows: Intervals, fps: float) -> numpy.ndarray:
    """Return the tracks of Norfair, by the overlap of the boxes."""
    package = importlib.import_module("norfair")
    tracker = package.Tracker("iou", 0.7, hit_counter_max=max(1, round(LOST_S * fps)), initialization_delay=0)
    found = numpy.full(len(rows.start_ns), numpy.nan)
    for _, at, corners in frames(rows):
        seen = [package.Detection(box.reshape(2, 2), data=row) for row, box in zip(at, corners, strict=True)]
        for one in tracker.update(seen or None):
            if any(one.last_detection is new for new in seen):
                found[one.last_detection.data] = one.id
    return found


def ours(margin: float) -> Tracker:
    """Return `video.track` with a `margin`."""

    def run(rows: Intervals, fps: float) -> numpy.ndarray:  # noqa: ARG001 - a `Tracker`
        values = tracked(rows, TrackParams(margin=margin))[0].values
        assert values is not None
        column: numpy.ndarray = values[:, -1]
        return column

    return run


def main() -> None:
    """Print the counts of each tracker."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("set", choices=RATES)
    parser.add_argument("--fps", type=float, nargs="+", help="frames a second; by default those of the written tables")
    asked = parser.parse_args()
    every: dict[str, Tracker] = {name: of_trackers(name, settings) for name, settings in KNOWN.items()}
    every |= {"Norfair": norfair} | {f"video.track, margin {m}": ours(m) for m in (0.0, 0.1, 0.25, 0.5)}
    for fps in asked.fps or RATES[asked.set]:
        for what, held in clips(asked.set, fps):
            print(f"{asked.set}, {fps:g} fps{what}: {sum(int((who >= 0).sum()) for _, who in held)} boxes")
            for name, run in every.items():
                count = numpy.zeros(3, dtype=int)
                for rows, who in held:
                    found = run(rows, fps)
                    count += [*made.swaps_and_breaks(who, found), int(numpy.isnan(found[who >= 0]).sum())]
                print(f"  {name:24} swaps {count[0]:6} breaks {count[1]:6} without a track {count[2]:6}", flush=True)


if __name__ == "__main__":
    main()
