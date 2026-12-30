"""Compare the backends of `video.face_boxes` on labeled pictures of Open Images V7: found, missed, and wrong faces.

    uv run python benchmarks/compare_face_detectors.py FOLDER                 # every entry of `RUNS`
    uv run python benchmarks/compare_face_detectors.py FOLDER --runs yunet    # one of them

FOLDER gets the labels and the pictures (about 1.5 GB) at the first run, straight from Open Images; they are not part of
this repository. They show people, children among them: delete FOLDER when you are done. `--each` pictures of each
kind are drawn at random, always the same ones: with the face of a child, with faces of adults alone, and checked by
people to have no face. The annotations are CC BY 4.0, the pictures are listed as CC BY 2.0.

To compare a further model, declare it as a backend of `video.face_boxes`, whose worker has `load`, and `find` as
`senselab.video.tasks.face_boxes.mediapipe` does, and add a line to `RUNS`. A model that asks for a permission is
measured without one here.
"""

import argparse
import csv
import io
import json
import random
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import numpy

TASK = "video.face_boxes"
RUNS: dict[str, tuple[str, dict[str, Any]]] = {
    "metrika": ("metrika", {}),
    "retinaface": ("retinaface", {}),
    "mediapipe": ("mediapipe", {}),
    "mediapipe whole": ("mediapipe", {"parts": 1}),
    "mediapipe 3 x 3": ("mediapipe", {"parts": 3, "part_share": 0.45}),
    "yunet": ("yunet", {}),
    "yunet 0.8": ("yunet", {"score_threshold": 0.8}),
}
"""What is compared: a backend, and the settings that differ from its packaged ones."""
LABELS = "https://storage.googleapis.com/openimages/v5/"
PICTURES = "https://open-images-dataset.s3.amazonaws.com/"
FACE, CHILDREN, ADULTS = "/m/0dzct", {"/m/01bl7v", "/m/05r655"}, {"/m/04yx4", "/m/03bt1vf"}
HEIGHTS = (32, 64, 128, 256)
"""The heights of a face, in pixels of the picture, between which it is counted."""
FOUND_FROM = 0.3
"""The share of the area that a box and a labeled face cover together from which the face is found."""
TOUCHES_FROM = 0.1
"""The share from which a box touches a labeled face, so that it is not counted as wrong."""
Box = tuple[float, float, float, float]
"""Left, top, right, and bottom."""


class Marked(NamedTuple):
    """A labeled face."""

    box: Box
    child: bool
    cut: bool
    drawn: bool


def _rows(name: str) -> Iterator[dict[str, str]]:
    with urllib.request.urlopen(LABELS + name, timeout=300) as answer:
        yield from csv.DictReader(io.StringIO(answer.read().decode()))


def _inside(face: Box, body: Box) -> bool:
    across, down = (face[0] + face[2]) / 2, (face[1] + face[3]) / 2
    return body[0] <= across <= body[2] and body[1] <= down <= body[3]


def _area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def overlap(one: Box, other: Box) -> float:
    """Return the intersection of two boxes over their union."""
    left, top, right, bottom = zip(one, other, strict=True)
    shared = _area((max(left), max(top), min(right), min(bottom)))
    return shared / (_area(one) + _area(other) - shared) if shared else 0.0


def labels() -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Return the labeled faces of each picture that has any, by its path, and the pictures without a face."""
    held: dict[str, dict[str, Any]] = defaultdict(lambda: {"faces": [], "child": [], "adult": [], "group": False})
    seen, none = set(), set()
    for part in ("validation", "test"):
        for row in _rows(f"{part}-annotations-human-imagelabels-boxable.csv"):
            if row["LabelName"] == FACE:
                (seen if float(row["Confidence"]) == 1 else none).add(f"{part}/{row['ImageID']}")
        for row in _rows(f"{part}-annotations-bbox.csv"):
            picture = held[f"{part}/{row['ImageID']}"]
            box = [float(row[side]) for side in ("XMin", "YMin", "XMax", "YMax")]
            if row["LabelName"] == FACE:
                picture["group"] |= row["IsGroupOf"] == "1"
                picture["faces"].append([box, row["IsTruncated"] == "1", row["IsDepiction"] == "1"])
            elif row["LabelName"] in CHILDREN | ADULTS:
                picture["child" if row["LabelName"] in CHILDREN else "adult"].append(box)
    whole = {name: p for name, p in held.items() if p["faces"] and not p["group"] and name in seen}
    return whole, sorted(none)


def fetch(folder: Path, each: int) -> None:
    """Draw the pictures and write them and their labels to `folder`."""
    whole, none = labels()
    draw = random.Random(0)
    of = [[n for n, p in whole.items() if bool(p["child"]) is child] for child in (True, False)]
    kinds = [sorted(names, key=lambda n: n.partition("/")[2]) for names in of] + [none]
    names = [name for kind in kinds for name in draw.sample(kind, min(each, len(kind)))]
    (folder / "pictures").mkdir(parents=True, exist_ok=True)

    def get(name: str) -> str | None:
        try:
            with urllib.request.urlopen(f"{PICTURES}{name}.jpg", timeout=120) as answer:
                (folder / "pictures" / f"{name.replace('/', '-')}.jpg").write_bytes(answer.read())
        except OSError as error:
            print(f"left out: {name}: {error}")
            return None
        return name

    with ThreadPoolExecutor(32) as pool:
        got = [name for name in pool.map(get, names) if name is not None]
    kept = {name.replace("/", "-"): whole.get(name, {"faces": [], "child": [], "adult": []}) for name in got}
    (folder / "labels.json").write_text(json.dumps(kept))


def marked(picture: dict[str, Any], size: tuple[int, int]) -> list[Marked]:
    """Return the labeled faces of a picture of `size`, each a child's when the smallest person around it is one."""
    sides = (*size, *size)
    found = []
    for box, cut, drawn in picture["faces"]:
        bodies = [(_area(b), kind == "child") for kind in ("child", "adult") for b in picture[kind] if _inside(box, b)]
        pixels = tuple(share * side for share, side in zip(box, sides, strict=True))
        found.append(Marked(pixels, bool(bodies) and min(bodies)[1], cut, drawn))
    return found


def detect(folder: Path, name: str, profile: str) -> None:
    """Run one of `RUNS` in the environment of its backend, and write its boxes to `folder`."""
    from senselab_core.kernel.declare import REGISTRY  # noqa: PLC0415 - the environment of a backend has no senselab
    from senselab_core.runtime.call import packaged  # noqa: PLC0415 - as above
    from senselab_core.runtime.profiles import ExecutionProfile  # noqa: PLC0415 - as above

    import senselab  # noqa: F401, PLC0415 - declares the backends

    backend, given = RUNS[name]
    [spec] = [b for b in REGISTRY.backends(TASK) if b.name == backend]
    settings = {**spec.params().model_dump(mode="json")["settings"], **given}
    entry = packaged().catalogue.backend_entry(spec)
    model = {"source": "hf", "id": entry.id, "identity": entry.revision}
    python = packaged().open_env(spec, ExecutionProfile.load(profile), "cpu").python
    asked = json.dumps({"worker": spec.worker, "model": model, "settings": settings, "path": sys.path})
    subprocess.run([str(python), __file__, str(folder), "--inside", name, "--asked", asked], check=True)


def inside(folder: Path, name: str, asked: dict[str, Any]) -> None:
    """Find the faces of each picture with the worker's own `load` and `find`."""
    import importlib  # noqa: PLC0415 - only this process needs them
    import types  # noqa: PLC0415 - as above

    import cv2  # noqa: PLC0415 - in the backend's environment

    root = next(p for p in map(Path, asked["path"]) if (p / "senselab" / "video").is_dir())
    package = types.ModuleType("senselab")
    package.__path__ = [str(root / "senselab")]
    sys.modules["senselab"] = package
    sys.path += [p for p in asked["path"] if (Path(p) / "senselab_worker").is_dir()]
    worker, settings = importlib.import_module(asked["worker"]), asked["settings"]
    state = worker.load({"model": asked["model"], "device": "cpu", "dtype": "float32"})
    boxes, took = {}, []
    for path in sorted((folder / "pictures").glob("*.jpg")):
        pixels = cv2.imread(str(path))
        if pixels is None:
            continue
        height, width = pixels.shape[:2]
        scale = min(1.0, settings["tile_width"] / width)
        size = (round(width * scale), round(height * scale))
        read = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)[..., ::-1] if scale < 1 else pixels[..., ::-1]
        began = time.perf_counter()
        found = worker.find(state.detector, read, settings)
        took.append(time.perf_counter() - began)
        placed = [(f.score, *(f.placed[:4] / scale).tolist()) for f in found]
        boxes[path.stem] = [(width, height), [(s, x, y, x + w, y + h) for s, x, y, w, h in placed]]
    held = {"boxes": boxes, "ms": 1000 * float(numpy.median(took))}
    (folder / f"{name}.json").write_text(json.dumps(held))


def count(folder: Path, name: str) -> str:
    """Return the line of the table for one of `RUNS`."""
    truth, held = (json.loads((folder / f"{n}.json").read_text()) for n in ("labels", name))
    total, hit = defaultdict(int), defaultdict(int)
    wrong = 0
    for picture, (size, boxes) in held["boxes"].items():
        faces = marked(truth[picture], size)
        used: set[int] = set()
        for _, *box in sorted(boxes, reverse=True):
            shares = {n: overlap(box, face.box) for n, face in enumerate(faces)}
            free = {n: share for n, share in shares.items() if n not in used}
            best = max(free, key=free.__getitem__, default=None)
            if best is not None and free[best] >= FOUND_FROM:
                used.add(best)
            else:
                touched = any(share > TOUCHES_FROM or _inside(faces[n].box, box) for n, share in shares.items())
                wrong += not touched
        for n, face in enumerate(faces):
            if not face.drawn:
                height = face.box[3] - face.box[1]
                size_class = int(numpy.searchsorted(HEIGHTS, height, side="right"))
                groups = [("all", size_class)] + [("child", size_class)] * face.child
                groups += [("cut", 0)] * (face.cut and height >= HEIGHTS[1])
                for group in groups:
                    total[group] += 1
                    hit[group] += n in used

    def shares_of(group: str) -> str:
        return " ".join(f"{100 * hit[group, n] / max(1, total[group, n]):3.0f}" for n in range(len(HEIGHTS) + 1))

    cut = 100 * hit["cut", 0] / max(1, total["cut", 0])
    return f"{name:16} | {shares_of('all')} | {shares_of('child')} | {cut:3.0f} | {wrong:5} | {held['ms']:5.0f}"


def main() -> None:
    """Fetch what is missing, detect, and print the table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
    parser.add_argument("--each", type=int, default=1500, help="pictures of each kind")
    parser.add_argument("--profile", default="laptop:1", help="the execution profile, a name or a file")
    parser.add_argument("--inside", help=argparse.SUPPRESS)
    parser.add_argument("--asked", type=json.loads, help=argparse.SUPPRESS)
    given = parser.parse_args()
    if given.inside:
        inside(given.folder, given.inside, given.asked)
        return
    if not (given.folder / "labels.json").is_file():
        fetch(given.folder, given.each)
    for name in given.runs:
        detect(given.folder, name, given.profile)
    bounds = f"<{HEIGHTS[0]}, to {', '.join(map(str, HEIGHTS[1:]))}, and above"
    print(f"Faces found, in %, by height in pixels ({bounds}): all | children | cut, from 64 | wrong boxes | ms")
    for name in given.runs:
        print(count(given.folder, name))


if __name__ == "__main__":
    main()
