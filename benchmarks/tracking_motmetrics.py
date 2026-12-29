"""Compare the counts of `metrics.tracking` with those of motmetrics on the videos of `compare_trackers_recorded.py`.

    uv run --with trackers==2.7.1 --with motmetrics==1.4.0 python benchmarks/tracking_motmetrics.py FOLDER dancetrack

At two overlaps it prints for each tracker, as both count them: the boxes right by IDF1's one track for each person, the
breaks (`num_ascend` of motmetrics), and the swaps (`num_transfer`). motmetrics takes a track that comes back to a
person who had it before as no transfer, so its swaps are as many or fewer. It is no dependency of senselab.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import motmetrics
import numpy
from compare_trackers_recorded import ITSELF, SAME, SETS, Clip, labels, overlaps, rows_at, trackers, tracks
from senselab.metrics.tasks._boxes import column
from senselab.metrics.tasks.tracking import NAME, TrackingParams, counts
from senselab_core.kernel.results import Intervals


def by_motmetrics(labeled: Intervals, found: Intervals, least: float) -> list[int]:
    """Return the right boxes, the breaks, and the swaps."""
    person, track = column(labeled, "person", NAME), column(found, "track", NAME)
    held = motmetrics.MOTAccumulator(auto_id=True)
    for time in numpy.unique(labeled.start_ns):
        ours = numpy.flatnonzero((labeled.start_ns == time) & numpy.isfinite(person))
        theirs = numpy.flatnonzero((found.start_ns == time) & numpy.isfinite(track))
        share = overlaps(labeled.values[ours, :4], found.values[theirs, :4])
        held.update(person[ours].tolist(), track[theirs].tolist(), numpy.where(share < least, numpy.nan, 1 - share))
    asked = ["idtp", "num_ascend", "num_transfer"]
    return [int(n) for n in motmetrics.metrics.create().compute(held, metrics=asked, name="one").iloc[0]]


def both(job: tuple[str, float, Clip, float]) -> numpy.ndarray:
    """Return the three counts of senselab, and those of motmetrics, for one tracker on one clip."""
    name, want, clip, least = job
    labeled, found = labels(*rows_at(clip, want)[:2]), tracks((name, want, clip))[0]
    ours = counts({"reference": labeled, "hypothesis": found}, TrackingParams(measure="idf1", min_overlap=least))
    return numpy.array([[ours.right, ours.breaks, ours.swaps], by_motmetrics(labeled, found, least)])


def main() -> None:
    """Print both counts of each tracker."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("set", choices=[name for name in SETS if name != "mot17"])
    parser.add_argument("--fps", type=float, default=10.0, help="about how many frames a second")
    parser.add_argument("--processes", type=int, default=1)
    asked = parser.parse_args()
    clips = list(SETS[asked.set](asked.folder))
    with ProcessPoolExecutor(asked.processes) as pool:
        for least in (ITSELF, SAME):
            for name in trackers():
                ours, theirs = sum(pool.map(both, [(name, asked.fps, clip, least) for clip in clips])).tolist()
                said = {"set": asked.set, "overlap": least, "tracker": name}
                print(json.dumps(said | {"senselab": ours, "motmetrics": theirs}), flush=True)


if __name__ == "__main__":
    main()
