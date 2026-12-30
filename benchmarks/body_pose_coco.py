r"""Compare the backends of `video.body_pose` with the labeled people of COCO val2017, from their labeled boxes.

    python benchmarks/body_pose_coco.py mediapipe --commit SHA --images val2017.zip --labels wholebody_val.json \
        --set box_scale=1.25 --set looks=2

Runs in the env `body-pose` with `packages/senselab/src` and `packages/senselab-worker/src` on the path. The labels are
those of COCO-WholeBody, which are for research and non-commercial use only. `--set` gives every setting of
the backend; the packaged ones are in `video/data/body_pose.yaml`. `movenet` also needs `--model` with the URL of its
file. It prints numbers, and keeps the poses with `--keep`:

- OKS, COCO's likeness of two poses, of the 17 points of the body, 0 to 1, over all people and by group. The size is
  the root of the labeled area, `overlap` the largest overlap of the box with another person's, as intersection over
  union, `lying` a trunk more than 45 degrees from upright, and `low` a box less than 100 pixels high.
- `another's`: of people with 5 labeled points or more, the share whose pose is more like another person's.
- The distance from the labels, in percent of the longer side of the box, of the points in view, the labeled ones that
  are hidden, and the feet, face, and hands; with the median score of the first two.
- `shaken`: the OKS when each edge of the box is moved at random by up to 10 % of its width or height, and `moved`, how
  far that moves the points, in the same unit.
"""

import argparse
import importlib
import json
import multiprocessing
import os
import resource
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy

SPREAD = numpy.array([26, 25, 25, 35, 35, 79, 79, 72, 72, 62, 62, 107, 107, 87, 87, 89, 89]) / 1000
"""COCO's constant of each of the 17 points of the body."""
PARTS = {
    "feet": ("foot", 17, 23),
    "face": ("face", 23, 91),
    "left hand": ("lefthand", 91, 112),
    "right hand": ("righthand", 112, 133),
}
SHOULDERS, HIPS = (5, 6), (11, 12)
ENOUGH = 5
LIKE = 0.5
SHAKE = 0.1
LOW = 100
Held: dict[str, Any] = {}


def start(backend: str, settings: dict[str, float], images: Path) -> None:
    """Load the backend in a process of its own, on one CPU where the system lets it choose."""
    if hasattr(os, "sched_setaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {allowed[multiprocessing.current_process()._identity[0] % len(allowed)]})
    import cv2  # noqa: PLC0415 - `body_pose_compare.py` reads this module without it

    cv2.setNumThreads(1)
    module = importlib.import_module(f"senselab.video.tasks.body_pose.{backend}")
    names = module.POINTS
    whole = importlib.import_module("senselab.video.tasks.body_pose.rtmw").POINTS
    name = Held.get("model") or module.MODEL_ID
    model = {"source": "url" if "://" in name else "hf", "id": name, "identity": Held["commit"]}
    state = module.load({"model": model, "device": "cpu", "dtype": "float32"})
    first = 1 if "pose_score" in module.COLUMNS else 0
    Held.update(module=module, state=state, settings=settings, images=zipfile.ZipFile(images), first=first)
    Held["at"] = [names.index(name) if name in names else -1 for name in whole]


def points(pixels: numpy.ndarray, box: numpy.ndarray) -> numpy.ndarray:
    """Return the x, y and score of COCO-WholeBody's 133 points, NaN for those the backend has not."""
    values = Held["module"].pose_in(Held["state"].model, pixels, box, Held["settings"])
    held = numpy.array(values[Held["first"] :]).reshape(len(Held["module"].POINTS), -1)[:, :3]
    return numpy.vstack([held, numpy.full(3, numpy.nan)])[Held["at"]]


def shaken(box: numpy.ndarray, seed: int) -> numpy.ndarray:
    """Return `box` with each of its edges moved at random by up to `SHAKE` of its width or height."""
    left, top, right, bottom = numpy.random.default_rng(seed).uniform(-SHAKE, SHAKE, 4) * numpy.tile(box[2:], 2)
    return box + [left, top, right - left, bottom - top]


def measure(job: tuple[str, list[dict[str, Any]]]) -> list[tuple[numpy.ndarray, numpy.ndarray, float]]:
    """Return the points of each person of a picture, those from the moved box, and the seconds the first took."""
    import cv2  # noqa: PLC0415 - as above

    data = numpy.frombuffer(Held["images"].read(f"val2017/{job[0]}"), numpy.uint8)
    pixels = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    found = []
    for person in job[1]:
        box = numpy.array(person["bbox"], dtype=float)
        begun = time.perf_counter()
        seen = points(pixels, box)
        took = time.perf_counter() - begun
        found.append((seen, points(pixels, shaken(box, person["id"])), took))
    return found


def likeness(found: numpy.ndarray, person: dict[str, Any]) -> float:
    """Return the OKS of the body in `found` and the labels of `person`."""
    labels = numpy.array(person["keypoints"], dtype=float).reshape(-1, 3)
    use = labels[:, 2] > 0
    off = ((found[:17, :2] - labels[:, :2])[use] ** 2).sum(axis=1)
    return float(numpy.exp(-off / (8 * SPREAD[use] ** 2 * person["area"])).mean())


def overlap(one: list[float], other: list[float]) -> float:
    """Return the intersection over union of two boxes."""
    low, high = (
        numpy.maximum(one[:2], other[:2]),
        numpy.minimum(numpy.add(one[:2], one[2:]), numpy.add(other[:2], other[2:])),
    )
    both = float(numpy.prod(numpy.clip(high - low, 0, None)))
    return both / (one[2] * one[3] + other[2] * other[3] - both)


def lying(person: dict[str, Any]) -> bool:
    """Return whether the trunk is more than 45 degrees from upright; False where a shoulder or hip has no label."""
    labels = numpy.array(person["keypoints"], dtype=float).reshape(-1, 3)
    if (labels[[*SHOULDERS, *HIPS], 2] == 0).any():
        return False
    across, down = labels[list(HIPS), :2].mean(axis=0) - labels[list(SHOULDERS), :2].mean(axis=0)
    return bool(down < abs(across))


def middle(values: list[numpy.ndarray]) -> str:
    """Return the median and the 90th percentile of `values`."""
    held = numpy.concatenate(values) if values else numpy.array([numpy.nan])
    held = held[numpy.isfinite(held)]
    return (
        "none" if not held.size else f"{numpy.median(held):.2f} (90 %: {numpy.percentile(held, 90):.2f}, n={held.size})"
    )


def people_of(
    labels: Path, half: int | None
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Return the people of each picture, and those of them with a labeled point, by the picture's name."""
    held = json.loads(labels.read_text())
    names = {one["id"]: one["file_name"] for one in held["images"]}
    everyone, labeled = defaultdict(list), defaultdict(list)
    for person in held["annotations"]:
        if person["iscrowd"] or (half is not None and person["image_id"] % 2 != half):
            continue
        everyone[names[person["image_id"]]].append(person)
        if person["num_keypoints"] and min(person["bbox"][2:]) > 1:
            labeled[names[person["image_id"]]].append(person)
    return everyone, labeled


def groups_of(person: dict[str, Any], rest: list[dict[str, Any]]) -> list[str]:
    """Return the groups that `person`, in a picture with `rest`, is counted in."""
    size, shared = person["area"] ** 0.5, max((overlap(person["bbox"], o["bbox"]) for o in rest), default=0.0)
    return [
        "all",
        "size under 64" if size < 64 else "size 64 to 128" if size < 128 else "size over 128",  # noqa: PLR2004 - the groups' names
        "alone" if not shared else "overlap to 0.2" if shared <= 0.2 else "overlap over 0.2",  # noqa: PLR2004 - as above
        *["lying"] * lying(person),
        *["low"] * (person["bbox"][3] < LOW),
    ]


def distances(found: numpy.ndarray, person: dict[str, Any]) -> dict[str, tuple[numpy.ndarray, numpy.ndarray]]:
    """Return how far the points are from the labels, in percent of the box's longer side, and their scores."""
    body = numpy.array(person["keypoints"], dtype=float).reshape(-1, 3)
    parts = {"in view": (body, 0, 17, 2), "hidden": (body, 0, 17, 1)}
    for name, (key, first, stop) in PARTS.items():
        if person[f"{key}_valid"]:
            labels = numpy.array(person[f"{key}_kpts"], dtype=float).reshape(-1, 3)
            labels[labels[:, 2] > 0, 2] = 1
            parts[name] = (labels, first, stop, 1)
    held = {}
    for name, (labels, first, stop, state) in parts.items():
        use, side = labels[:, 2] == state, max(person["bbox"][2:])
        seen = found[first:stop][use]
        held[name] = 100 * numpy.linalg.norm(seen[:, :2] - labels[use, :2], axis=1) / side, seen[:, 2]
    return held


def main() -> None:
    """Run the comparison of one backend and print it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("backend", choices=["movenet", "mediapipe", "rtmw"])
    parser.add_argument(
        "--commit", required=True, help="the backend's model: its 40-hex commit, or the sha256 of a file at a URL"
    )
    parser.add_argument("--model", help="the model's id or URL; `movenet` needs it, the others name their own")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--set", action="append", required=True, metavar="KEY=VALUE", help="a setting")
    parser.add_argument(
        "--half", type=int, choices=[0, 1], help="the pictures with an even (0) or odd (1) number alone"
    )
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--keep", type=Path, help="a file for the poses, which `body_pose_compare.py` reads")
    args = parser.parse_args()
    settings = {key: json.loads(value) for key, value in (one.split("=") for one in args.set)}
    Held["commit"] = args.commit
    Held["model"] = args.model
    everyone, labeled = people_of(args.labels, args.half)
    given = (args.backend, settings, args.images)
    with ProcessPoolExecutor(args.processes, initializer=start, initargs=given) as pool:
        results = list(pool.map(measure, labeled.items(), chunksize=4))
    if args.keep:
        ids = [person["id"] for people in labeled.values() for person in people]
        seen, moved = (numpy.array([one[at] for found in results for one in found]) for at in (0, 1))
        numpy.savez_compressed(args.keep, ids=ids, seen=seen[:, :17], shaken=moved[:, :17])

    likes, others, off, took = defaultdict(list), defaultdict(list), defaultdict(list), []
    for (image, people), found in zip(labeled.items(), results, strict=True):
        for person, (seen, moved, seconds) in zip(people, found, strict=True):
            took.append(seconds)
            rest = [other for other in everyone[image] if other is not person]
            like = likeness(seen, person)
            nearer = any(likeness(seen, o) > max(like, LIKE) for o in rest if o["num_keypoints"])
            for group in groups_of(person, rest):
                likes[group].append((like, likeness(moved, person)))
                others[group] += [nearer] * (person["num_keypoints"] >= ENOUGH)
            for name, held in distances(seen, person).items():
                off[name].append(held)
            far = 100 * numpy.linalg.norm((moved - seen)[:17, :2], axis=1) / max(person["bbox"][2:])
            off["moved"].append((far, seen[:17, 2]))
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    print(f"{args.backend} {settings}: {len(took)} people, {1000 * numpy.median(took):.0f} ms each, {peak:.1f} GiB")
    for group, held in likes.items():
        like, shaking = numpy.mean(held, axis=0)
        wrong = 100 * numpy.mean(others[group])
        print(f"  {group} ({len(held)}): OKS {like:.3f}, shaken {shaking:.3f}, another's {wrong:.1f} %")
    for name, both in off.items():
        far, score = (middle(list(values)) for values in zip(*both, strict=True))
        print(f"  {name}: {far} % of the box, score {score}")


if __name__ == "__main__":
    main()
