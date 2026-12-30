"""Count swaps and breaks of `video.track` and of known trackers on recorded videos whose people are labeled.

    uv run --with trackers==2.7.1 python benchmarks/compare_trackers_recorded.py FOLDER childplay --fps 30 10 5

With one rate, `--save FILE` keeps the numbers for `scripts/record_comparison.py`.

FOLDER gets the labels at the first run, from where each set is published; none of them is part of this repository.
They describe people, children among them, and are for research only: read each set's terms, and delete FOLDER when you
are done. No picture is read.

`childplay`: the labeled heads of ChildPlay-gaze, 401 clips of children and adults who play.
`mot17`: the boxes of the detector FRCNN on the seven training videos of MOT17, pedestrians.
`dancetrack`: the labeled bodies of the 25 validation videos of DanceTrack (CC BY 4.0), dancers who overlap.
`personpath22`: the labeled bodies of the 98 test videos of PersonPath22 (CC BY-NC 4.0), at the labels' own 5 a second.

For each rate it compares the trackers with `sl.evaluation.compare`, and prints a line for each: how often a track went
over to another person, how often a person got a new track, how many boxes got none, and IDF1, the share of boxes that
are right when each person has one track. The trackers are set as in `compare_trackers.py`.
"""

import argparse
import csv
import io
import json
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, NamedTuple

import compare_trackers
import numpy
from scipy.optimize import linear_sum_assignment
from senselab.metrics.tasks._boxes import column
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals

import senselab as sl

NS = 1_000_000_000
HUB = "https://huggingface.co/datasets/"
PERSONPATH = f"{HUB}trackbench/personpath22/resolve/4a499f9d715322f6c5e71c1b79af3a8fea56039a"
FILES = {
    "childplay.tgz": "https://zenodo.org/api/records/8252535/files/ChildPlay-gaze.tar.gz/content",
    "mot17.zip": "https://motchallenge.net/data/MOT17Labels.zip",
    "dancetrack.zip": f"{HUB}noahcao/dancetrack/resolve/a0ba42ac690c41e9850a20e76a0b9450a6fb6a47/val.zip",
    "boxes.parquet": f"{PERSONPATH}/annotations/boxes.parquet",
    "splits.parquet": f"{PERSONPATH}/splits.parquet",
}
COLUMNS = {"x": "px", "y": "px", "width": "px", "height": "px", "score": "1"}
ITSELF = 0.99
"""The least overlap of a tracker's box with a labeled one: the trackers are given the labeled boxes themselves."""
SAME = 0.5
"""The least overlap of a detector's box with a labeled one for it to be that person's, as MOT17 counts."""
NOBODY, UNKNOWN = -1, -2
"""Whose box it is, where it is nobody's, and where it lies on somebody the labels leave out: counted nowhere."""
MARGINS = (0.0, 0.1, 0.5)


class Clip(NamedTuple):
    """One video: its frames a second, and for each frame its boxes, and whose they are."""

    fps: float
    frames: list[tuple[numpy.ndarray, numpy.ndarray]]
    seconds: numpy.ndarray | None = None
    """The time of each frame, of a video whose labels are not evenly apart."""


def held(folder: Path, name: str) -> Path:
    """Return the file `name` of `folder`, downloaded if it is not there."""
    path = folder / name
    if not path.exists():
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(FILES[name], part)  # noqa: S310 - pinned https addresses
        part.rename(path)
    return path


def overlaps(some: numpy.ndarray, others: numpy.ndarray) -> numpy.ndarray:
    """Return the intersection over the union of each two boxes `x, y, width, height`."""
    low = numpy.maximum(some[:, None, :2], others[None, :, :2])
    high = numpy.minimum((some[:, :2] + some[:, 2:])[:, None], (others[:, :2] + others[:, 2:])[None])
    both = (high - low).clip(0).prod(-1)
    whole: numpy.ndarray = some[:, 2:].prod(-1)[:, None] + others[:, 2:].prod(-1)[None] - both
    return both / whole


def childplay(folder: Path) -> Iterator[Clip]:
    """Yield the clips of ChildPlay-gaze, with the heads as labeled."""
    with tarfile.open(held(folder, "childplay.tgz")) as packed:

        def rows_of(name: str) -> list[dict[str, str]]:
            file = packed.extractfile(name)
            assert file is not None
            return list(csv.DictReader(io.StringIO(file.read().decode())))

        rates = {row["clip"]: float(row["fps"]) for row in rows_of("ChildPlay-gaze/clips.csv")}
        for name in packed.getnames():
            if "/annotations/" not in name or not name.endswith(".csv") or ".ipynb" in name:
                continue
            frames = defaultdict(list)
            rows = rows_of(name)
            for row in rows:
                box = [float(row[f"bbox_{side}"]) for side in ("x", "y", "width", "height")]
                if min(box[2:]) > 0:
                    frames[int(row["frame"])].append((*box, float(row["person_id"])))
            if rows and rows[0]["clip"] in rates:
                last = max(int(row["frame"]) for row in rows)
                found = [numpy.array(frames[k]).reshape(-1, 5) for k in range(1, last + 1)]
                yield Clip(rates[rows[0]["clip"]], [(f[:, :4], f[:, 4]) for f in found])


def of_challenge(folder: Path, name: str) -> Iterator[tuple[float, int, numpy.ndarray, numpy.ndarray]]:
    """Yield the rate, the length, the labels, and the detector's boxes of the videos of a file of MOTChallenge."""
    with zipfile.ZipFile(held(folder, name)) as packed:
        for path in sorted(n for n in packed.namelist() if n.endswith("/gt/gt.txt")):
            where = path.removesuffix("/gt/gt.txt")
            if name == "mot17.zip" and not (path.startswith("train/") and where.endswith("FRCNN")):
                continue
            about = dict(
                line.split("=") for line in packed.read(f"{where}/seqinfo.ini").decode().split() if "=" in line
            )
            labels = numpy.loadtxt(io.BytesIO(packed.read(path)), delimiter=",")
            boxes = labels
            if name == "mot17.zip":
                boxes = numpy.loadtxt(io.BytesIO(packed.read(f"{where}/det/det.txt")), delimiter=",")
            yield float(about["frameRate"]), int(about["seqLength"]), labels, boxes


def mot17(folder: Path) -> Iterator[Clip]:
    """Yield the clips of MOT17 with the boxes of its detector."""
    for fps, length, labels, boxes in of_challenge(folder, "mot17.zip"):
        real = (labels[:, 6] == 1) & (labels[:, 7] == 1)
        frames = []
        for k in range(1, length + 1):
            given = boxes[boxes[:, 0] == k][:, 2:6]
            people, left_out = (labels[(labels[:, 0] == k) & which] for which in (real, ~real))
            who = numpy.full(len(given), NOBODY, dtype=float)
            if len(given) and len(people):
                share = overlaps(given, people[:, 2:6])
                rows, columns = linear_sum_assignment(-share)
                same = share[rows, columns] >= SAME
                who[rows[same]] = people[columns[same], 1]
            if len(given) and len(left_out):
                who[(who == NOBODY) & (overlaps(given, left_out[:, 2:6]).max(1) >= SAME)] = UNKNOWN
            frames.append((given, who))
        yield Clip(fps, frames)


def dancetrack(folder: Path) -> Iterator[Clip]:
    """Yield the clips of DanceTrack, with the bodies as labeled."""
    for fps, length, labels, _ in of_challenge(folder, "dancetrack.zip"):
        found = [labels[labels[:, 0] == k] for k in range(1, length + 1)]
        yield Clip(fps, [(f[:, 2:6], f[:, 1]) for f in found])


def personpath22(folder: Path) -> Iterator[Clip]:
    """Yield the test clips of PersonPath22, with the bodies as labeled at the labels' own rate."""
    from pyarrow.parquet import read_table  # noqa: PLC0415 - one set alone needs it

    names = ["sequence", "timestamp", "track_id", "ignore", "category", "x", "y", "w", "h"]
    table = {k: numpy.array(v) for k, v in read_table(held(folder, "boxes.parquet"), columns=names).to_pydict().items()}
    parts = read_table(held(folder, "splits.parquet")).to_pylist()
    for sequence in sorted(p["sequence"] for p in parts if p["split"] == "test"):
        rows = (table["sequence"] == sequence) & (table["category"] == "person") & ~table["ignore"].astype(bool)
        if rows.any():
            boxes, who = numpy.stack([table[side][rows] for side in "xywh"], 1).astype(float), table["track_id"][rows]
            seconds, frame = numpy.unique(table["timestamp"][rows].astype(float), return_inverse=True)
            found = [(boxes[frame == k], who[frame == k].astype(float)) for k in range(len(seconds))]
            yield Clip(1 / float(numpy.median(numpy.diff(seconds))), found, seconds)


SETS: dict[str, Callable[[Path], Iterator[Clip]]] = {
    f.__name__: f for f in (childplay, mot17, dancetrack, personpath22)
}


def rows_at(clip: Clip, want: float) -> tuple[Intervals, numpy.ndarray, float]:
    """Return a row for each box of the frames nearest to `want` a second, whose it is, and the rate they have."""
    step = max(1, round(clip.fps / want))
    rate, values, starts, who = clip.fps / step, [], [], []
    seconds = numpy.arange(len(clip.frames)) / clip.fps if clip.seconds is None else clip.seconds
    for time, (boxes, people) in zip(seconds[::step], clip.frames[::step], strict=True):
        values += [[*box, 1.0] for box in boxes] or [[numpy.nan] * len(COLUMNS)]
        who += people.tolist() or [NOBODY]
        starts += [round(time * NS)] * max(1, len(boxes))
    start = numpy.array(starts, dtype=numpy.int64)
    names = {"value_names": tuple(COLUMNS), "value_units": tuple(COLUMNS.values())}
    ends = {"end_ns": start + round(NS / rate), "label": ["camera"] * len(start), "clock_id": "c", "time_step_ns": 1}
    return Intervals(start_ns=start, **ends, values=numpy.array(values, dtype=float), **names), numpy.array(who), rate


def with_column(rows: Intervals, name: str, values: numpy.ndarray) -> Intervals:
    """Return `rows` with one more column."""
    names = {"value_names": (*rows.value_names, name), "value_units": (*rows.value_units, "1")}
    return rows.model_copy(update=names | {"values": numpy.column_stack([rows.values, values])})


def labels(rows: Intervals, who: numpy.ndarray) -> Intervals:
    """Return the boxes that are somebody's, with whose they are, and which of them are to be ignored."""
    boxes = numpy.where((who == NOBODY)[:, None], numpy.nan, rows.values)
    known = with_column(rows.model_copy(update={"values": boxes}), "person", numpy.where(who > NOBODY, who, numpy.nan))
    return with_column(known, "ignore", (who == UNKNOWN).astype(float))


def trackers() -> dict[str, compare_trackers.Tracker]:
    """Return the trackers compared."""
    known = {
        name: compare_trackers.of_trackers(name, compare_trackers.KNOWN[name])
        for name in ("SORT", "OCSORT", "ByteTrack", "CBIoU")
    }
    return known | {f"video.track, margin {m}": compare_trackers.ours(m) for m in MARGINS}


def tracks(job: tuple[str, float, Clip]) -> tuple[Intervals, float]:
    """Return the boxes of one clip with the tracks of one tracker, and the seconds it took."""
    name, want, clip = job
    rows, _, rate = rows_at(clip, want)
    tracker, begun = trackers()[name], perf_counter()
    found = tracker(rows, rate)
    spent = perf_counter() - begun
    return with_column(rows, "track", found), spent


def scored(known: list[Intervals], found: dict[str, list[Intervals]]) -> dict[str, list[float]]:
    """Return for each tracker its swaps, its breaks, the boxes without a track, and IDF1 in percent."""
    ids = [f"clip {k}" for k in range(len(known))]
    recordings = sl.Dataset.from_records([{"id": i, "inputs": {"payload": i}} for i in ids])
    tools = {name: dict(zip(ids, given, strict=True)) for name, given in found.items()}
    boxes = sum(int(numpy.isfinite(column(one, "person", "the count")).sum()) for one in known)
    values: dict[str, list[float]] = {name: [] for name in found}
    for measure in ("swaps", "breaks", "without_track", "idf1"):
        metric = sl.metrics.Tracking(measure=measure, min_overlap=ITSELF)
        references = dict(zip(ids, known, strict=True))
        for row in sl.evaluation.compare(tools, recordings, metric=metric, references=references).scores:
            values[row.tool].append(100 * row.own.value if measure == "idf1" else round(row.own.value * boxes))
    return values


def ran(name: str) -> dict[str, Any]:
    """Return how a tracker was run, as the record of a comparison has it."""
    ours, _, margin = name.partition(", margin ")
    if not margin:
        return {"tool": name}
    [backend] = REGISTRY.backends(ours)
    spec = next(s for s in REGISTRY.tasks() if s.name == ours)
    versions = {"task_version": spec.version, "backend": backend.name, "backend_version": backend.version}
    return {"tool": name, "task": ours, **versions, "settings": {"margin": float(margin)}}


def saved(clips: list[Clip], scores_of: dict[str, list[float]], seconds: dict[str, float]) -> dict[str, Any]:
    """Return the counts of one rate as `scripts/record_comparison.py` reads them."""
    lower = ("tracks that went over to another person", "times a person got a new track", "boxes without a track")
    measures = [{"name": name, "better": "lower"} for name in lower] + [{"name": "IDF1, in %", "better": "higher"}]
    people = sum(len({who for _, found in clip.frames for who in found if who > NOBODY}) for clip in clips)
    scores = [
        {
            "tool": name,
            "values": [{"value": float(value), "reason": "none was computed"} for value in values],
            "ended": {"scored": len(clips)},
            "compute_s": seconds[name],
            "computed": len(clips),
        }
        for name, values in scores_of.items()
    ]
    table = {"recordings": len(clips), "people": people, "measures": measures, "scores": scores}
    return {"senselab": version("senselab"), "tools": [ran(name) for name in scores_of], "table": table}


def main() -> None:
    """Print the counts of each tracker."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("set", choices=SETS)
    parser.add_argument(
        "--fps", type=float, nargs="+", default=[30.0, 10.0, 5.0], help="about how many frames a second"
    )
    parser.add_argument("--only", nargs="+", choices=list(trackers()), default=list(trackers()))
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--save", type=Path, metavar="FILE")
    asked = parser.parse_args()
    if asked.save and len(asked.fps) > 1:
        parser.error("--save keeps the numbers of one rate: give one with --fps")
    asked.folder.mkdir(parents=True, exist_ok=True)
    clips = list(SETS[asked.set](asked.folder))
    with ProcessPoolExecutor(asked.processes) as pool:
        for want in asked.fps:
            print(f"{asked.set}, about {want:g} a second, {len(clips)} videos", flush=True)
            found, seconds = {}, {}
            for name in asked.only:
                made = list(pool.map(tracks, [(name, want, clip) for clip in clips]))
                found[name], seconds[name] = [rows for rows, _ in made], sum(spent for _, spent in made)
            values = scored([labels(*rows_at(clip, want)[:2]) for clip in clips], found)
            for name, (swaps, breaks, without, idf1) in values.items():
                said = {"swaps": swaps, "breaks": breaks, "without_a_track": without, "idf1": round(idf1, 1)}
                print(json.dumps({"tracker": name} | said), flush=True)
            if asked.save:
                asked.save.write_text(json.dumps(saved(clips, values, seconds)), encoding="utf-8")


if __name__ == "__main__":
    main()
