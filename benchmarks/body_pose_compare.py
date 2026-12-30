"""Compare the poses that `body_pose_coco.py --keep` wrote with the labels, by `senselab.evaluation.compare`.

    uv run python benchmarks/body_pose_compare.py --labels wholebody_val.json mediapipe=mp.npz rtmw=rtmw.npz

Each labeled person is a recording, and the picture is the group: intervals draw whole pictures, or with `--clips` whole
clips, whose name is that of the picture up to the last `_`. The metric is the OKS
of COCO. It prints a table for all people and one for each part of them, and with `--shaken` those of the moved boxes.
"""

import argparse
import json
from pathlib import Path

import numpy
from body_pose_coco import groups_of, likeness, people_of
from senselab.evaluation import compare
from senselab_core.kernel.results import Intervals

import senselab as sl

PARTS = ("all", "alone", "overlap over 0.2", "low")


def pose(values: numpy.ndarray, area: float = 0.0) -> Intervals:
    """Return the 17 points of one person, `(17, 3)`, and the area of the person as the columns of one row."""
    names = [f"{number}_{field}" for number in range(17) for field in ("x", "y", "score")]
    return Intervals(
        start_ns=[0],
        end_ns=[1],
        label=["person"],
        clock_id="picture",
        time_step_ns=1,
        value_names=(*names, "area"),
        value_units=(*("px", "px", "1") * 17, "px^2"),
        values=[[*values.ravel().tolist(), area]],
    )


def oks(reference: Intervals, output: Intervals) -> float:
    """Return COCO's likeness of the pose `output` to the labels `reference`, 0 to 1; higher is better."""
    assert reference.values is not None and output.values is not None  # noqa: S101 - `pose` gave both
    labels, found = reference.values[0], output.values[0, :-1].reshape(17, 3)
    return likeness(found, {"keypoints": labels[:-1].tolist(), "area": float(labels[-1])})


def main() -> None:
    """Print the comparisons."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("poses", nargs="+", metavar="NAME=FILE")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--shaken", action="store_true")
    parser.add_argument("--clips", action="store_true", help="the pictures are frames of clips")
    parser.add_argument("--save", type=Path, help="where to write the comparisons, as JSON")
    args = parser.parse_args()
    saved = {}
    everyone, labeled = people_of(args.labels, None)
    tools = {}
    for name, path in (one.split("=", 1) for one in args.poses):
        held = numpy.load(path)
        poses = held["shaken" if args.shaken else "seen"]
        tools[name] = {str(i): pose(numpy.array(p)) for i, p in zip(held["ids"].tolist(), poses, strict=True)}
    truth, parts, records = {}, {}, {}
    for image, people in labeled.items():
        source = image.rpartition("_")[0] if args.clips else image
        for person in people:
            key = str(person["id"])
            truth[key] = pose(numpy.array(person["keypoints"], dtype=float), person["area"])
            parts[key] = groups_of(person, [other for other in everyone[image] if other is not person])
            inputs = {
                side: float(value) for side, value in zip(("x", "y", "width", "height"), person["bbox"], strict=True)
            }
            records[key] = {"id": key, "entities": {"source": source}, "inputs": inputs}
    for part in PARTS:
        ids = [key for key, held in parts.items() if part in held]
        if not ids:
            continue
        given = {name: {key: poses[key] for key in ids if key in poses} for name, poses in tools.items()}
        dataset = sl.Dataset.from_records([records[key] for key in ids])
        print(f"== {part}: {len(ids)} people")
        compared = compare(given, dataset, oks, {key: truth[key] for key in ids}, group="source")
        print(compared)
        saved[part] = compared.to_dict()
    if args.save:
        args.save.write_text(json.dumps(saved, indent=1) + "\n")


if __name__ == "__main__":
    main()
