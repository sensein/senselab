"""`video.localize_events` on the model, over videos with a gap in their frame times and events after it.

Each uneven video has a twin at a constant rate with the same picture, so the model's own misses show in both. The
background moves, so the uneven one is still through its gap and the twin is not. `LOCALIZE_UNEVEN_RESULTS` names a JSON
file the replies and counts are written to, when set.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE  # noqa: F401 - fills the registry
from senselab.metrics.tasks.interval_detection import IntervalDetectionParams, score
from senselab.video.tasks.localize_events import vllm as worker
from senselab.video.tasks.localize_events.api import LocalizeEventsParams, packaged_settings
from senselab.video.tasks.localize_events.vllm_backend import VllmParams
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.call import packaged
from senselab_core.testing.workers import RealWorkers

pytestmark = [pytest.mark.env, pytest.mark.model, pytest.mark.gpu]

NS = 1_000_000_000
RESULTS = "LOCALIZE_UNEVEN_RESULTS"
LENGTH_S, GAP_S, EVENT_S = 14, (3.0, 7.0), 3.0
"""Each video's length, the span without frames, and how long its event lasts, after the gap."""
STARTS_S = (7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0)
FPS = "2"
HELD = 8  # invariant: the instants of FPS within GAP_S
TIOU = 0.5  # invariant: an event moved by the gap's 4 s overlaps its 3 s reference nowhere
SLACK = 2
"""How many fewer events than the twins the uneven videos may match: the margin of the usecase's minimums."""
CONDITIONS = {
    "square, silent": ("red square", "a red square is on the screen", False),
    "square, with audio": ("red square", "a red square is on the screen", True),
    "tone, with audio": ("tone", "a pure beep is heard in the soundtrack", True),
}
MAKE = """
import json
import sys
from fractions import Fraction

import av
import numpy

where, length, gap, event, starts = sys.argv[1], *json.loads(sys.argv[2])
rate, height, width = 25, 240, 320
for start in starts:
    for name, skipped in (("constant", (0, 0)), ("uneven", gap)):
        out = av.open(f"{where}/{name}-{start}.mkv", "w")
        stream = out.add_stream("libx264", rate=rate)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for i in range(length * rate):
            t = i / rate
            if skipped[0] <= t < skipped[1]:
                continue
            image = numpy.full((height, width, 3), 90, dtype=numpy.uint8)
            left = (i * 4) % (width - 20)
            image[200:220, left : left + 20] = 230
            if start <= t < start + event:
                image[60:160, 110:210] = (220, 20, 20)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = round(t * 1000), Fraction(1, 1000)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
        out.close()
"""


def _audio(start_s: float, rate: int) -> dict[str, Any]:
    t = numpy.arange(LENGTH_S * rate) / rate
    beep = 0.3 * numpy.sin(2 * numpy.pi * 880 * t) * ((t >= start_s) & (t < start_s + EVENT_S))
    return {
        "format": "audio@3.0",
        "groups": {"audio": {"sampling_rate": float(rate), "data": beep.astype(numpy.float32)[None, :]}},
        "anchor": {"clock_id": "audio-clock", "absolute_start_ns": None},
    }


def _matched(found: Intervals, start_s: float) -> bool:
    reference = Intervals(
        start_ns=numpy.array([round(start_s * NS)]),
        end_ns=numpy.array([round((start_s + EVENT_S) * NS)]),
        label=found.label[:1] if len(found.label) else numpy.array(["-"]),
        clock_id=found.clock_id,
        time_step_ns=found.time_step_ns,
    )
    if not len(found.label):
        return False
    params = IntervalDetectionParams(measure="precision", tiou=TIOU)
    return bool(score({"reference": reference, "hypothesis": found}, params).numerator)


@pytest.mark.timeout(3600)
def test_events_after_a_gap_are_found_at_their_own_times(real_worker: RealWorkers, tmp_path: Path) -> None:
    """Events after a gap match where they are, about as often as in the twins, and never where the gap cut out is."""
    [backend] = [b for b in REGISTRY.backends("video.localize_events") if b.name == "vllm"]
    python = packaged().open_env(backend, real_worker.profile, real_worker.device).python
    given = json.dumps([LENGTH_S, GAP_S, EVENT_S, STARTS_S])
    made = subprocess.run(
        [str(python), "-I", "-c", MAKE, str(tmp_path), given], capture_output=True, text=True, check=False, timeout=1800
    )
    assert made.returncode == 0, made.stderr[-4000:]
    rate = packaged_settings().audio_rate
    absent = {"format": "absent@1.0", "cause_class": "content", "cause": "no-audio", "source": None}
    engine = {"backend_params": {"settings": VllmParams().settings.model_dump(mode="json")}}
    table: dict[str, dict[str, Any]] = {}
    for condition, (label, definition, heard) in CONDITIONS.items():
        params = LocalizeEventsParams.model_validate(
            {"instruction": "List every interval in which one of the labels below occurs.",
             "labels": {label: definition}, "fps": FPS}
        ).model_dump(mode="json")  # fmt: skip
        rows: dict[str, Any] = {"uneven": 0, "constant": 0, "uneven_moved_by_the_gap": 0, "replies": {}}
        for kind in ("uneven", "constant"):
            items = []
            for start in STARTS_S:
                video = video_io.open_video(tmp_path / f"{kind}-{start}.mkv")
                video = video.model_copy(update={"stamp": video_io.stamp(video.source)})
                audio = _audio(start, rate) if heard else absent
                items.append({"id": str(start), "inputs": {"video": wire_form(video), "audio": audio}})
            results = real_worker("video.localize_events", "vllm").run(items, {**params, **engine})
            for start, result in zip(STARTS_S, results, strict=True):
                assert "outputs" in result, result.get("error")
                [note] = result["notes"]
                spans = [[round(edge * NS) for edge in GAP_S]]
                assert note["counts"][worker.HELD_FRAMES] == (HELD if kind == "uneven" else 0)
                assert note.get("spans_ns") == ({worker.HELD_FRAMES: spans} if kind == "uneven" else None)
                found = from_wire_form(result["outputs"]["segments"])
                assert isinstance(found, Intervals)
                rows["replies"][f"{kind} {start}"] = (numpy.stack([found.start_ns, found.end_ns], 1) / NS).tolist()
                rows[kind] += _matched(found, start)
                if kind == "uneven":
                    rows["uneven_moved_by_the_gap"] += _matched(found, start - (GAP_S[1] - GAP_S[0]))
        table[condition] = rows
        print(condition, rows)
    if os.environ.get(RESULTS):
        Path(os.environ[RESULTS]).write_text(json.dumps(table, indent=1))
    for condition, rows in table.items():
        assert rows["constant"] > SLACK, f"{condition}: the model finds too few events in the twins to compare"
        assert rows["uneven"] >= rows["constant"] - SLACK and rows["uneven_moved_by_the_gap"] == 0, condition
