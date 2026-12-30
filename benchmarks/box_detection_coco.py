"""Compare the counts of `metrics.box_detection` with those of COCO's own counter, on labels and boxes you have.

    uv run --with pycocotools==2.0.10 python benchmarks/box_detection_coco.py LABELS.json BOXES.json [BOXES.json ...]

LABELS is a file of COCO's annotations, BOXES one of COCO's results (`image_id`, `bbox`, `score`). An annotation with
`iscrowd` is one to ignore. All categories count as one. For each file, at three overlaps, with and without a lowest
score and a lowest height, it prints the labeled boxes and those found, false, and ignored, as both count them, and how
many of the comparisons differ. Then it prints the average precision of `senselab.evaluation.box_report` at each overlap
and COCO's, which reads the precision at 101 places of the curve (`coco`), and at 100,001 (`coco_fine`).
`pycocotools` is no dependency of senselab.
"""

import argparse
import contextlib
import io
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from senselab.evaluation import box_report
from senselab.metrics.tasks.box_detection import BoxDetectionParams, counts
from senselab_core.kernel.results import Intervals

OVERLAPS = (0.3, 0.5, 0.75)
FEWER: tuple[dict[str, float], ...] = ({}, {"min_score": 0.5}, {"min_height": 64})
"""What is left out of a comparison: nothing, boxes of a low score, and low boxes."""
Found = dict[int, list[list[float]]]
"""The boxes of each picture: `x, y, width, height`, and whether to ignore it, or its score."""


def rows(pictures: list[int], found: Found, column: str) -> Intervals:
    """Return the boxes as the metric takes them, a picture being a frame."""
    held = [(k, box) for k, one in enumerate(pictures) for box in found[one] or [[numpy.nan] * 4 + [0.0]]]
    start = numpy.array([k for k, _ in held], dtype=numpy.int64) * 1_000_000_000
    return Intervals(
        start_ns=start,
        end_ns=start + 1,
        label=["picture"] * len(start),
        clock_id="pictures",
        time_step_ns=1,
        value_names=("x", "y", "width", "height", column),
        value_units=("px",) * 4 + ("1",),
        values=numpy.array([box for _, box in held], dtype=float),
    )


def coco_counter(
    pictures: list[int], labels: Found, boxes: Found, overlaps: Sequence[float], fewer: dict[str, float]
) -> COCOeval:
    """Return COCO's counter after it has judged each picture at `overlaps`, sizes being heights."""
    made: list[dict[str, Any]] = []
    for picture in pictures:
        for *box, ignore in labels[picture]:
            one = {"id": len(made) + 1, "image_id": picture, "category_id": 1, "bbox": box}
            made.append(one | {"area": box[3], "iscrowd": int(ignore)})
    low = fewer.get("min_score", -numpy.inf)
    given = [
        {"image_id": picture, "category_id": 1, "bbox": box, "score": score}
        for picture in pictures
        for *box, score in boxes[picture]
        if score >= low
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        held = COCO()
        held.dataset = {"images": [{"id": p} for p in pictures], "annotations": made, "categories": [{"id": 1}]}
        held.dataset["info"] = {}
        held.createIndex()
        results = held.loadRes(given)
        for one in results.dataset["annotations"]:
            one["area"] = one["bbox"][3]
        counter = COCOeval(held, results, "bbox")
        counter.params.iouThrs, counter.params.maxDets = numpy.array(overlaps), [len(given)]
        counter.params.areaRng, counter.params.areaRngLbl = [[fewer.get("min_height", 0), numpy.inf]], ["all"]
        counter.evaluate()
    return counter


def by_coco(pictures: list[int], labels: Found, boxes: Found, least: float, fewer: dict[str, float]) -> list[int]:
    """Return the labeled, the found, the false, and the ignored boxes as COCO counts them."""
    counter = coco_counter(pictures, labels, boxes, [least], fewer)
    total = numpy.zeros(4, dtype=int)
    for one in filter(None, counter.evalImgs):
        apart, right = one["dtIgnore"][0].astype(bool), one["dtMatches"][0] > 0
        labeled = (numpy.array(one["gtIgnore"]) == 0).sum()
        total += [labeled, (right & ~apart).sum(), (~right & ~apart).sum(), apart.sum()]
    return [int(n) for n in total]


def coco_ap(counter: COCOeval, places: int) -> list[float]:
    """Return COCO's average precision at each overlap, the precision being read at `places` of the curve."""
    counter.params.recThrs = numpy.linspace(0, 1, places)
    with contextlib.redirect_stdout(io.StringIO()):
        counter.accumulate(counter.params)
    ap: list[float] = counter.eval["precision"][:, :, 0, 0, 0].mean(axis=1).tolist()
    return ap


def main() -> None:
    """Print both counts for each file of boxes and setting."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", type=Path)
    parser.add_argument("boxes", type=Path, nargs="+")
    asked = parser.parse_args()
    known = json.loads(asked.labels.read_text())
    pictures = sorted(one["id"] for one in known["images"])
    labels: Found = defaultdict(list)
    for one in known["annotations"]:
        if min(one["bbox"][2:]) > 0:
            labels[one["image_id"]].append([*one["bbox"], float(one.get("iscrowd", 0))])
    compared = different = 0
    for path in asked.boxes:
        boxes: Found = defaultdict(list)
        for one in json.loads(path.read_text()):
            if min(one["bbox"][2:]) > 0:
                boxes[one["image_id"]].append([*one["bbox"], one["score"]])
        sides = {"reference": rows(pictures, labels, "ignore"), "hypothesis": rows(pictures, boxes, "score")}
        for least in OVERLAPS:
            for fewer in FEWER:
                params = BoxDetectionParams.model_validate({"measure": "f1", "min_overlap": least} | fewer)
                held = counts(sides, params)
                ours = [held.labeled, held.found, held.false, held.ignored]
                theirs = by_coco(pictures, labels, boxes, least, fewer)
                compared, different = compared + 1, different + (ours != theirs)
                said = {"boxes": path.name, "overlap": least, **fewer, "senselab": ours, "coco": theirs}
                print(json.dumps(said | {"equal": ours == theirs}), flush=True)
        report = box_report({"all": sides["hypothesis"]}, {"all": sides["reference"]})
        counter = coco_counter(pictures, labels, boxes, report.settings["thresholds"], {})
        ap = {"senselab": report.ap or (), "coco": coco_ap(counter, 101), "coco_fine": coco_ap(counter, 100_001)}
        mean = {side: round(float(numpy.mean(values)), 5) for side, values in ap.items()}
        apart = {
            side: float(numpy.abs(numpy.subtract(ap["senselab"], ap[side])).max()) for side in ("coco", "coco_fine")
        }
        at = {
            f"ap_{round(100 * overlap)}": {
                side: round(values[report.settings["thresholds"].index(overlap)], 5) for side, values in ap.items()
            }
            for overlap in (0.5, 0.75)
        }
        print(json.dumps({"boxes": path.name, "mean_ap": mean, **at, "most_apart": apart}), flush=True)
    print(json.dumps({"compared": compared, "different": different}))


if __name__ == "__main__":
    main()
