"""Compare `metrics.pose_similarity` with COCO's own counter, on labels and poses you have.

    uv run --with pycocotools==2.0.10 python benchmarks/pose_similarity_coco.py LABELS.json POSES.json [POSES.json ...]

LABELS is a file of COCO's annotations of body points, POSES one of COCO's results (`image_id`, `keypoints`, `score`),
where a point that the tool leaves out is NaN. Annotations with `iscrowd` or without a labeled point are left out. For
each file it prints the largest difference between the two likenesses of a person and a pose, over all pairs in a
picture, and the people found at two likenesses, as both count them: COCO gives the poses out by their score, senselab
so that all together fit best. `pycocotools` is no dependency of senselab.
"""

import argparse
import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from senselab.metrics.tasks.pose_similarity import SETTINGS, PoseSimilarityParams, alike, likenesses, metric
from senselab_core.kernel.results import Intervals

LEAST = (0.5, 0.75)
POINTS = tuple(SETTINGS["spread"])
SPREAD = numpy.array(list(SETTINGS["spread"].values()))
FAR = 1e7
"""Where a point that is left out is put for COCO, which has no such point: too far to be alike."""


def places(one: dict[str, Any]) -> numpy.ndarray:
    """Return the points of an annotation or a result, `(17, 2)`, NaN where one has no label."""
    given = numpy.array(one["keypoints"], dtype=float).reshape(-1, 3)
    if "num_keypoints" in one:
        given[given[:, 2] == 0] = numpy.nan
    return given[:, :2]


def rows(pictures: list[int], people: dict[int, list[dict[str, Any]]], *, labeled: bool) -> Intervals:
    """Return the points as the metric takes them, a picture being a frame."""
    values, start = [], []
    for k, picture in enumerate(pictures):
        for one in people[picture] or [None]:
            here = numpy.full((len(POINTS), 2), numpy.nan) if one is None else places(one)
            values.append([*here.ravel(), *([numpy.nan if one is None else one["area"]] if labeled else [])])
            start.append(k * 1_000_000_000)
    names = [f"{point}_{axis}" for point in POINTS for axis in "xy"]
    return Intervals(
        start_ns=start,
        end_ns=[k + 1 for k in start],
        label=["picture"] * len(start),
        clock_id="pictures",
        time_step_ns=1,
        value_names=(*names, *(["area"] if labeled else [])),
        value_units=("px",) * len(names) + (("px^2",) if labeled else ()),
        values=values,
    )


def by_coco(
    pictures: list[int], people: dict[int, list[dict[str, Any]]], poses: dict[int, list[dict[str, Any]]]
) -> COCOeval:
    """Return COCO's counter, with the likeness of all pairs and the pairs it makes."""
    labels = [one | {"category_id": 1, "id": i + 1} for i, one in enumerate(o for p in pictures for o in people[p])]
    given = [
        {**one, "category_id": 1, "keypoints": numpy.nan_to_num(one["keypoints"], nan=FAR).tolist()}
        for picture in pictures
        for one in poses[picture]
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        held = COCO()
        held.dataset = {"images": [{"id": p} for p in pictures], "annotations": labels, "categories": [{"id": 1}]}
        held.dataset["info"] = {}
        held.createIndex()
        counter = COCOeval(held, held.loadRes(given), "keypoints")
        counter.params.iouThrs, counter.params.maxDets = numpy.array(LEAST), [len(given)]
        counter.params.areaRng, counter.params.areaRngLbl = [[0, numpy.inf]], ["all"]
        counter.evaluate()
    return counter


def main() -> None:
    """Print the differences for each file of poses."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", type=Path)
    parser.add_argument("poses", type=Path, nargs="+")
    asked = parser.parse_args()
    people: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for one in json.loads(asked.labels.read_text())["annotations"]:
        if one["num_keypoints"] and not one["iscrowd"]:
            people[one["image_id"]].append(one)
    pictures = sorted(people)
    for path in asked.poses:
        poses: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for one in json.loads(path.read_text()):
            poses[one["image_id"]].append(one)
        counter = by_coco(pictures, people, poses)
        largest, pairs = 0.0, 0
        for picture in pictures:
            if poses[picture]:
                best_first = sorted(poses[picture], key=lambda one: -one["score"])
                ours, theirs = (numpy.array([places(one) for one in side]) for side in (people[picture], best_first))
                mine = alike(ours, theirs, numpy.array([one["area"] for one in people[picture]]), SPREAD)
                largest = max(largest, float(numpy.abs(mine.T - counter.ious[picture, 1]).max()))
                pairs += mine.size
        sides = {"reference": rows(pictures, people, labeled=True), "hypothesis": rows(pictures, poses, labeled=False)}
        found = []
        for least in LEAST:
            params = PoseSimilarityParams(measure="recall", min_oks=least)
            found.append(int(metric(likenesses(sides, params), params).numerator or 0))
        theirs_found = [
            sum(int((numpy.array(one["gtMatches"][k]) > 0).sum()) for one in filter(None, counter.evalImgs))
            for k in range(len(LEAST))
        ]
        said = {"poses": path.name, "people": sum(map(len, people.values())), "pairs": pairs}
        print(json.dumps(said | {"largest_difference": largest, "senselab": found, "coco": theirs_found}), flush=True)


if __name__ == "__main__":
    main()
