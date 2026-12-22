"""The windows, crop, localize and merge composition on #636's synthetic clips, scored by `metrics.interval_detection`.

`LOCALIZE_CLIPS` names a directory written by `benchmarks/localize_events_clips.py` (its `manifest.json`), and
`LOCALIZE_RESULTS` the JSON file the run's counts are written to; unset, the test skips (the ORCD step sets both). Each
clip is windowed and cut (`pyav`), its audio demuxed and cut by the same windows (`numpy`), each window's clip and
audio localized by the catalogue's model (`vllm`), and the windows' segments merged on the clip's clock. A condition
is a clip kind and the label asked for; its matched count is the references matched at tIoU 0.5, as #636's table
counts them. The test asserts that every clip ran; the counts are evidence, not asserted.
"""

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.metrics.tasks.interval_detection import IntervalDetectionParams, score
from senselab.signal.tasks import crop
from senselab.signal.tasks.merge_windows import merge
from senselab.video.tasks.localize_events.api import packaged_settings
from senselab.video.tasks.localize_events.vllm_backend import packaged_engine
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.testing.workers import RealWorkers
from senselab_worker.units import NS_PER_S

CLIPS, RESULTS = "LOCALIZE_CLIPS", "LOCALIZE_RESULTS"
TIOU = 0.5
"""The tIoU at which #636's table counts a reference matched."""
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
}
"""The labels asked of each clip kind, one condition each."""
FPS = {25: "5/2", 30: "2"}
"""The sampling rate of each clip rate: 2 fps, the model card's evaluation rate, where it divides, else 2.5."""


def _ok(result: dict[str, Any]) -> dict[str, Any]:
    assert "outputs" in result, result.get("error")
    outputs: dict[str, Any] = result["outputs"]
    return outputs


def _stamped(form: dict[str, Any]) -> dict[str, Any]:
    """Return a worker's clip as the host binds it: stamped over its source file as it is now."""
    clip = from_wire_form(form)
    assert isinstance(clip, Video), clip
    return wire_form(clip.model_copy(update={"stamp": video_io.stamp(clip.source)}))


def _reference(clip: Video, rows: list[list[float]], label: str) -> Intervals:
    return Intervals(
        start_ns=numpy.array([round(a * NS_PER_S) for a, _ in rows], dtype=numpy.int64),
        end_ns=numpy.array([round(b * NS_PER_S) for _, b in rows], dtype=numpy.int64),
        label=numpy.array([label] * len(rows)),
        clock_id=clip.anchor.clock_id,
        time_step_ns=NS_PER_S // 1000,
    )


def _cut(real_worker: RealWorkers, videos: dict[str, Video], settings: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return each clip's windows, video clips and extents, demuxed audio and audio clips, by file name."""
    window = {"length_s": settings.window.length_s, "hop_s": settings.window.hop_s, "tail": "pin", "min_tail_s": 0.0}
    cut: dict[str, Any] = {}
    worker = real_worker("signal.windows", "pyav")
    for name, video in videos.items():
        params = {**window, "align": "time", "backend_params": {}}
        cut[name] = {"windows": _ok(worker.run([{"id": name, "inputs": {"series": wire_form(video)}}], params)[0])}
    worker = real_worker("signal.crop", "pyav")
    for name, video in videos.items():
        item = {"id": name, "inputs": {"series": wire_form(video), "spans": cut[name]["windows"]["windows"]}}
        found = _ok(worker.run([item], {"pad_s": 0.0, "backend_params": {}})[0])
        cut[name]["video"] = {**found, "clips": [_stamped(c) for c in found["clips"]]}
    worker = real_worker("multimodal.demux", "pyav")
    for name, video in videos.items():
        cut[name]["audio"] = _ok(
            worker.run([{"id": name, "inputs": {"video": wire_form(video)}}], {"backend_params": {}})[0]
        )
    for name in videos:
        item = {"id": name, "inputs": {"series": cut[name]["audio"]["audio"], "spans": cut[name]["windows"]["windows"]}}
        cut[name]["sound"] = _ok(crop.handle(None, [item], {"pad_s": 0.0, "backend_params": {}})[0])
    return cut


@pytest.mark.usecase
def test_localize_events_on_the_synthetic_clips(real_worker: RealWorkers) -> None:
    """Every clip is windowed, cut, localized and merged; the matched counts per condition are written out."""
    where, out = os.environ.get(CLIPS), os.environ.get(RESULTS)
    if not where or not out:
        pytest.skip(f"set {CLIPS} and {RESULTS}; the ORCD step does")
    manifest = json.loads((Path(where) / "manifest.json").read_text())
    videos = {m["file"]: video_io.open_video(Path(where) / m["file"]) for m in manifest}
    settings = packaged_settings()
    cut = _cut(real_worker, videos, settings)
    worker = real_worker("video.localize_events", "vllm")
    table: dict[str, dict[str, Any]] = defaultdict(lambda: {"matched": 0, "references": 0, "predicted": 0, "clips": 0})
    counts: dict[str, int] = defaultdict(int)
    for entry in manifest:
        name, clip = entry["file"], videos[entry["file"]]
        clips, sounds = cut[name]["video"]["clips"], cut[name]["sound"]["clips"]
        extents = from_wire_form(cut[name]["video"]["extents"])
        assert isinstance(extents, Intervals)
        for asked in CONDITIONS[entry["kind"]]:
            params = {
                "instruction": INSTRUCTION,
                "labels": [{"name": asked, "definition": ASKED[asked]}],
                "point_labels": [],
                "strict": False,
                "fps": FPS[entry["rate"]],
                "prompt": settings.prompt.model_dump(mode="json"),
                "reply_resolution_s": settings.reply_resolution_s,
                "min_window_s": settings.min_window_s,
                "max_new_tokens": settings.max_new_tokens,
                "backend_params": {"settings": packaged_engine().model_dump(mode="json")},
            }
            items = [
                {"id": f"{name}-{i}", "inputs": {"video": c, "audio": s}}
                for i, (c, s) in enumerate(zip(clips, sounds, strict=True))
            ]
            found = [worker.run([item], params)[0] for item in items]
            for result in found:
                for note in result.get("notes", []):
                    for key, n in note["counts"].items():
                        counts[key] += n
            segments = [s for r in found if isinstance(s := from_wire_form(_ok(r)["segments"]), Intervals | Absent)]
            assert len(segments) == len(found)
            merged = (
                merge(segments, extents, round(settings.gap_s * NS_PER_S), 0)
                if any(isinstance(s, Intervals) for s in segments)
                else None
            )
            hypothesis = merged if merged is not None else _reference(clip, [], asked)
            reference = _reference(clip, entry["events"], asked)
            tp = score(
                {"reference": reference, "hypothesis": hypothesis},
                IntervalDetectionParams(measure="precision", tiou=TIOU),
            ).numerator
            assert tp is not None
            condition = f"{entry['kind']}{' + clock' if entry['clock'] else ''}, asked {asked}"
            row = table[condition]
            row["matched"] += int(tp)
            row["references"] += len(entry["events"])
            row["predicted"] += len(hypothesis.start_ns)
            row["clips"] += 1
    Path(out).write_text(json.dumps({"conditions": table, "validation": counts}, indent=1, sort_keys=True))
    assert sum(r["clips"] for r in table.values()) == sum(len(CONDITIONS[m["kind"]]) for m in manifest)
