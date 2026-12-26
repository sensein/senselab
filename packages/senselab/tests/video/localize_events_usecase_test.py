"""The `localize_events` pipeline on #636's synthetic clips, scored by `metrics.interval_detection` at tIoU 0.5.

`LOCALIZE_CLIPS` names a directory written by `benchmarks/localize_events_clips.py` (its `manifest.json`), and
`LOCALIZE_RESULTS` the JSON file the run's counts are written to; unset, the test skips (the ORCD step sets both). The
pipeline runs once per label asked and frame rate (the run config's `labels` and `fps`) over the clips of the kinds
that ask it, under the site profile with `signal.windows` and `signal.crop` on `pyav`. A condition is a clip kind and
the label asked; its matched count is the references matched at the tIoU of `tests/data/localize_events_usecase.yaml`.
The test asserts that every clip ran and that each condition matches at least its minimum there; `cc-square` has none
(it measures the model on real footage and guards nothing).
"""

import json
import os
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy
import pytest
import yaml
from senselab.metrics.tasks.event_detection import EventDetectionParams
from senselab.metrics.tasks.event_detection import score as score_events
from senselab.metrics.tasks.interval_detection import IntervalDetectionParams, score
from senselab.pipelines import localize_events
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import Events, Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.hardware import GpuInfo, probe_hardware
from senselab_core.runtime.layers import load_profile
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_worker.units import NS_PER_S

import senselab as sl

CLIPS, RESULTS = "LOCALIZE_CLIPS", "LOCALIZE_RESULTS"
THRESHOLDS = Path(__file__).resolve().parents[1] / "data" / "localize_events_usecase.yaml"
"""The tIoU a reference is matched at and each condition's least matched count; derivations in config-derivations.md."""


def thresholds() -> tuple[str, float, float, set[str], dict[str, int]]:
    """Return the GPU type, tIoU, point tolerance, conditions with no minimum and other conditions' minimums."""
    raw = yaml.safe_load(THRESHOLDS.read_text("utf-8"))
    assert raw.get("format") == "localize-events-usecase@1.0", raw.get("format")
    least = {str(k): int(v) for k, v in raw["min_matched"].items()}
    gpu, unguarded = str(raw["measured_on"]), {str(c) for c in raw["unguarded"]}
    return gpu, float(raw["tiou"]), float(raw["point_tolerance_s"]), unguarded, least


MEASURED_ON, TIOU, POINT_TOLERANCE_S, UNGUARDED, MIN_MATCHED = thresholds()


def on_measured_gpu(cards: tuple[GpuInfo, ...], gpu: str) -> bool:
    """Whether the first of `cards`, the one the run uses, is of GPU type `gpu`, a word of its name."""
    return bool(cards) and gpu in cards[0].name.split()


POINT_STEP_NS = NS_PER_S // 10
"""The time step of a reference point: the 0.1 s the prompt asks reply times in."""
INSTRUCTION = "List every interval in which one of the labels below occurs."
ASKED = {
    "red square": "a red square is on the screen",
    "tone": "a pure beep is heard in the soundtrack",
    "red square appears": "the moment a red square appears on the screen",
}
POINTS = frozenset({"red square appears"})
"""The labels asked as instants (`point_labels`): their references are the events' starts."""
CONDITIONS = {
    "square": ("red square", "red square appears"),
    "square-tone": ("red square", "tone"),
    "tone": ("tone",),
    "cc-square": ("red square",),
    "square-noaudio": ("red square",),
}
"""The labels asked of each clip kind, one condition each."""
FPS = {25: "5/2", 30: "2"}
"""The sampling rate of each clip rate: 2 fps, the model card's evaluation rate, where it divides, else 2.5."""
PYAV = {"signal.windows": ["pyav"], "signal.crop": ["pyav"]}
"""The stack preferences under which windows and crop cut a video."""


def _reference(clock: str, rows: list[list[float]], label: str) -> Intervals:
    return Intervals(
        start_ns=numpy.array([round(a * NS_PER_S) for a, _ in rows], dtype=numpy.int64),
        end_ns=numpy.array([round(b * NS_PER_S) for _, b in rows], dtype=numpy.int64),
        label=numpy.array([label] * len(rows), dtype=str),
        clock_id=clock,
        time_step_ns=NS_PER_S // 1000,
    )


def _pipeline(asked: str, fps: str) -> sl.Pipeline:
    """Return the pipeline over a list of records' videos, asked for `asked` at `fps`."""
    settings = {
        "instruction": INSTRUCTION,
        "labels": {asked: ASKED[asked]},
        "fps": fps,
        "point_labels": [asked] if asked in POINTS else [],
    }
    config = load_profile("run", "default", overrides={"pipelines": {localize_events.NAME: settings}})
    outer = sl.Pipeline("localized_clips")
    found = outer.add(localize_events.build(config), video=outer.map(outer.input("video", "list[Video]")))
    outer.output(segments=found.out.segments, points=found.out.points)
    return outer


def _points(clock: str, times: list[float], label: str) -> Events:
    return Events(
        time_ns=numpy.array([round(t * NS_PER_S) for t in times], dtype=numpy.int64),
        label=numpy.array([label] * len(times), dtype=str),
        value=None,
        clock_id=clock,
        time_step_ns=POINT_STEP_NS,
    )


def _matched(entry: dict[str, Any], asked: str, form: Mapping[str, Any], clock: str) -> tuple[int, int]:
    """Return the references of `entry` matched by its output `form` for `asked`, and how many were predicted."""
    found = from_wire_form(form)
    if asked in POINTS:
        assert isinstance(found, Events | Absent), (entry["file"], found)
        hyp = found if isinstance(found, Events) else _points(clock, [], asked)
        tolerance = round(POINT_TOLERANCE_S * NS_PER_S / POINT_STEP_NS)
        tp = score_events(
            {"reference": _points(clock, [a for a, _ in entry["events"]], asked), "hypothesis": hyp},
            EventDetectionParams(measure="precision", tolerance_frames=tolerance),
        ).numerator
        assert tp is not None
        return int(tp), len(hyp.time_ns)
    assert isinstance(found, Intervals | Absent), (entry["file"], found)
    hypothesis = found if isinstance(found, Intervals) else _reference(clock, [], asked)
    tp = score(
        {"reference": _reference(clock, entry["events"], asked), "hypothesis": hypothesis},
        IntervalDetectionParams(measure="precision", tiou=TIOU),
    ).numerator
    assert tp is not None
    return int(tp), len(hypothesis.start_ns)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("names", "measured"),
    [
        (["NVIDIA H100 80GB HBM3"], True),
        (["NVIDIA H200"], False),
        (["NVIDIA B200", "NVIDIA H100 PCIe"], False),
        ([], False),
    ],
)
def test_the_minimums_hold_only_on_the_gpu_type_they_were_measured_on(names: list[str], measured: bool) -> None:
    """The first visible card must be of the GPU type the minimums name; any other card, or none, is not."""
    cards = tuple(GpuInfo(name=n, memory_bytes=1, driver=None) for n in names)
    assert on_measured_gpu(cards, MEASURED_ON) is measured


@pytest.mark.usecase
@pytest.mark.model
def test_localize_events_pipeline_on_the_synthetic_clips(
    tmp_path: Path, site_profile: Callable[..., ExecutionProfile]
) -> None:
    """Every clip runs through the pipeline; the matched counts per condition are written out."""
    where, out = os.environ.get(CLIPS), os.environ.get(RESULTS)
    if not where or not out:
        pytest.skip(f"set {CLIPS} and {RESULTS}; the ORCD step does")
    manifest = json.loads((Path(where) / "manifest.json").read_text())
    table: dict[str, dict[str, Any]] = defaultdict(lambda: {"matched": 0, "references": 0, "predicted": 0, "clips": 0})
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for entry in manifest:
        for asked in CONDITIONS[entry["kind"]]:
            groups[(asked, entry["rate"])].append(entry)
    execution = site_profile({"devices": ["cuda", "cpu"], "stack_preferences": PYAV})
    with sl.use(execution=execution, store=tmp_path / "store"):
        for (asked, rate), entries in sorted(groups.items()):
            rows = [{"id": e["file"], "inputs": {"video": str(Path(where) / e["file"])}} for e in entries]
            results = sl.run(_pipeline(asked, FPS[rate]), sl.Dataset.from_records(rows))
            assert not results.failures, results.failures
            found = results.outputs("points" if asked in POINTS else "segments")
            for entry in entries:
                clock = video_io.open_video(Path(where) / entry["file"]).anchor.clock_id
                form = found[entry["file"]]
                assert isinstance(form, Mapping), (entry["file"], form)
                tp, predicted = _matched(entry, asked, form, clock)
                row = table[f"{entry['kind']}{' + clock' if entry['clock'] else ''}, asked {asked}"]
                row["matched"] += tp
                row["references"] += len(entry["events"])
                row["predicted"] += predicted
                row["clips"] += 1
    Path(out).write_text(json.dumps({"conditions": table}, indent=1, sort_keys=True))
    assert sum(r["clips"] for r in table.values()) == sum(len(CONDITIONS[m["kind"]]) for m in manifest)
    assert set(MIN_MATCHED) == set(table) - UNGUARDED, sorted(set(MIN_MATCHED) ^ (set(table) - UNGUARDED))
    hardware = probe_hardware()
    cards = hardware.visible if hardware.visible is not None else hardware.gpus
    if not on_measured_gpu(cards, MEASURED_ON):
        card = cards[0].name if cards else "no GPU"
        pytest.skip(f"minimums measured on {MEASURED_ON}, this run is on {card}: counts written to {out}, not asserted")
    short = {c: (table[c]["matched"], least) for c, least in MIN_MATCHED.items() if table[c]["matched"] < least}
    assert not short, f"conditions below their least matched count (matched, least): {short}"
