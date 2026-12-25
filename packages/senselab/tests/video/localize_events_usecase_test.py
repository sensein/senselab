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
from senselab.metrics.tasks.interval_detection import IntervalDetectionParams, score
from senselab.pipelines import localize_events
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.layers import load_profile
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_worker.units import NS_PER_S

import senselab as sl

CLIPS, RESULTS = "LOCALIZE_CLIPS", "LOCALIZE_RESULTS"
THRESHOLDS = Path(__file__).resolve().parents[1] / "data" / "localize_events_usecase.yaml"
"""The tIoU a reference is matched at and each condition's least matched count; derivations in config-derivations.md."""
UNGUARDED = {"cc-square, asked red square"}
"""Conditions that are measured and reported, with no minimum."""


def thresholds() -> tuple[float, dict[str, int]]:
    """Return the tIoU and the least matched count of each condition, from `THRESHOLDS`."""
    raw = yaml.safe_load(THRESHOLDS.read_text("utf-8"))
    assert raw.get("format") == "localize-events-usecase@1.0", raw.get("format")
    return float(raw["tiou"]), {str(k): int(v) for k, v in raw["min_matched"].items()}


TIOU, MIN_MATCHED = thresholds()
INSTRUCTION = "List every interval in which one of the labels below occurs."
ASKED = {
    "red square": "a red square is on the screen",
    "tone": "a pure beep is heard in the soundtrack",
}
CONDITIONS = {
    "square": ("red square",),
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
    settings = {"instruction": INSTRUCTION, "labels": {asked: ASKED[asked]}, "fps": fps}
    config = load_profile("run", "default", overrides={"pipelines": {localize_events.NAME: settings}})
    outer = sl.Pipeline("localized_clips")
    found = outer.add(localize_events.build(config), video=outer.map(outer.input("video", "list[Video]")))
    outer.output(segments=found.out.segments)
    return outer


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
            found = results.outputs("segments")
            for entry in entries:
                clock = video_io.open_video(Path(where) / entry["file"]).anchor.clock_id
                form = found[entry["file"]]
                assert isinstance(form, Mapping), (entry["file"], form)
                merged = from_wire_form(form)
                hypothesis = merged if isinstance(merged, Intervals) else _reference(clock, [], asked)
                assert isinstance(merged, Intervals | Absent), (entry["file"], merged)
                tp = score(
                    {"reference": _reference(clock, entry["events"], asked), "hypothesis": hypothesis},
                    IntervalDetectionParams(measure="precision", tiou=TIOU),
                ).numerator
                assert tp is not None
                row = table[f"{entry['kind']}{' + clock' if entry['clock'] else ''}, asked {asked}"]
                row["matched"] += int(tp)
                row["references"] += len(entry["events"])
                row["predicted"] += len(hypothesis.start_ns)
                row["clips"] += 1
    Path(out).write_text(json.dumps({"conditions": table}, indent=1, sort_keys=True))
    assert sum(r["clips"] for r in table.values()) == sum(len(CONDITIONS[m["kind"]]) for m in manifest)
    assert set(MIN_MATCHED) == set(table) - UNGUARDED, sorted(set(MIN_MATCHED) ^ (set(table) - UNGUARDED))
    short = {c: (table[c]["matched"], least) for c, least in MIN_MATCHED.items() if table[c]["matched"] < least}
    assert not short, f"conditions below their least matched count (matched, least): {short}"
