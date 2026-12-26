"""`video.localize_events` on the model, over videos too long for one request: each is split and answered in halves.

The engine runs with its packaged settings, and its own refusal causes the split (`localize_split_fixture`). Each video
has an event at, across, or within one period of its frames sent of the cut. `LOCALIZE_SPLIT_RESULTS` names a JSON file
the replies and counts are written to, when set.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import localize_split_fixture as split
import numpy
import pytest
from senselab._api.packaged import CATALOGUE  # noqa: F401 - fills the registry
from senselab.video.tasks.localize_events.api import LocalizeEventsParams, packaged_settings
from senselab.video.tasks.localize_events.vllm_backend import VllmParams
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.call import packaged
from senselab_core.testing.workers import RealWorkers
from senselab_worker.files import clip_wire

pytestmark = [pytest.mark.env, pytest.mark.model, pytest.mark.gpu]

NS = 1_000_000_000
RESULTS = "LOCALIZE_SPLIT_RESULTS"
CUT, END = float(split.CUT_S), float(split.END_S)
CUT_NS, END_NS = round(split.CUT_S * NS), round(split.END_S * NS)
NEAR = {"after": (20.75, 23.75), "at": (20.5, 23.5), "before": (17.25, 20.25), "across": (19.0, 22.0)}
"""Each video's event near the cut."""
FAR = ((2.5, 5.5), (10.0, 13.0), (27.0, 30.0), (34.5, 37.5))
"""The other events of the first video, two in each half; those of the `n`th are `n / 2` s later."""
SLACK = 2
"""How many events of a group the model may miss: the margin of the usecase's minimums."""
CONDITIONS = {
    "square, silent": ("red square", "a red square is on the screen", False),
    "tone, with audio": ("tone", "a pure beep is heard in the soundtrack", True),
}
MAKE = """
import json
import sys
from fractions import Fraction

import av
import numpy

path, (width, height), rate, frames, events = sys.argv[1], *json.loads(sys.argv[2])
out = av.open(path, "w")
stream = out.add_stream("libx264", rate=rate)
stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
for i in range(frames):
    image = numpy.full((height, width, 3), 90, dtype=numpy.uint8)
    left = (i * 8) % (width - 60)
    image[620:680, left : left + 60] = 230
    if any(a <= i / rate < b for a, b in events):
        image[180:480, 490:790] = (220, 20, 20)
    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
    frame.pts, frame.time_base = round(i * 1000 / rate), Fraction(1, 1000)
    out.mux(stream.encode(frame))
out.mux(stream.encode())
out.close()
"""
ROOTS = """
import json
import sys

from senselab.multimodal.frames import PyAvFrames

video, spans = json.loads(sys.argv[1])
print(json.dumps([root for _, root in PyAvFrames().roots(video, spans)]))
"""


def _env(python: str | Path, script: str, *given: object) -> str:
    args = [g if isinstance(g, str) else json.dumps(g) for g in given]
    done = subprocess.run(
        [str(python), "-I", "-c", script, *args], capture_output=True, text=True, check=False, timeout=1800
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""


def _audio(events: list[tuple[float, float]], rate: int) -> dict[str, Any]:
    t = numpy.arange(round(split.END_S * rate)) / rate
    beep = 0.3 * numpy.sin(2 * numpy.pi * 880 * t) * sum(((t >= a) & (t < b)) for a, b in events)
    return {
        "format": "audio@3.0",
        "groups": {"audio": {"sampling_rate": float(rate), "data": beep.astype(numpy.float32)[None, :]}},
        "anchor": {"clock_id": "audio-clock", "absolute_start_ns": None},
    }


def _rows(result: dict[str, Any], start_ns: int = 0) -> list[list[int]]:
    """Return the intervals of a result in ns, moved by `start_ns`; the model's time step is one second."""
    assert "outputs" in result, result.get("error")
    found = from_wire_form(result["outputs"]["segments"])
    assert isinstance(found, Intervals) and found.time_step_ns == NS, found
    edges = zip(found.start_ns.tolist(), found.end_ns.tolist(), strict=True)
    return [[a + start_ns, b + start_ns] for a, b in edges]


def _halves(event: tuple[float, float]) -> list[tuple[float, float]]:
    """Return the parts of `event` before and after the cut."""
    parts = [(max(event[0], a), min(event[1], b)) for a, b in ((0.0, CUT), (CUT, END))]
    return [(a, b) for a, b in parts if a < b]


def _found(event: tuple[float, float], rows: list[list[int]]) -> bool:
    """Whether a row in the half of `event` has both edges within one step of the model's time grid of it."""
    half = [r for r in rows if (r[0] >= CUT_NS) == (event[0] >= CUT)]
    return any(all(abs(got - want * NS) <= NS for got, want in zip(r, event, strict=True)) for r in half)


@pytest.mark.timeout(3600)
def test_a_video_too_long_for_one_request_is_split_and_its_events_keep_their_times(
    real_worker: RealWorkers, tmp_path: Path
) -> None:
    """The engine refuses each video once; the reply is that of its two halves as clips, at the recording's times."""
    [backend] = REGISTRY.backends("video.localize_events")
    python = packaged().open_env(backend, real_worker.profile, real_worker.device).python
    videos, events = {}, {}
    for n, (name, near) in enumerate(NEAR.items()):
        events[name] = [*((a + n / 2, b + n / 2) for a, b in FAR), near]
        path = tmp_path / f"{name}.mkv"
        _env(python, MAKE, str(path), [split.SIZE, split.RATE, split.FRAMES, events[name]])
        video = video_io.open_video(path)
        whole = wire_form(video.model_copy(update={"stamp": video_io.stamp(video.source)}))
        spans = [(0, CUT_NS), (CUT_NS, END_NS)]
        roots = json.loads(_env(python, ROOTS, [whole, spans]))
        halves = [{**clip_wire(whole, s, r, None), "stamp": whole["stamp"]} for s, r in zip(spans, roots, strict=True)]
        videos[name] = [whole, *halves]
    absent = {"format": "absent@1.0", "cause_class": "content", "cause": "no-audio", "source": None}
    engine = {"backend_params": {"settings": VllmParams().settings.model_dump(mode="json")}}
    client = real_worker("video.localize_events", "vllm")
    table: dict[str, dict[str, Any]] = {}
    for condition, (label, definition, heard) in CONDITIONS.items():
        params = LocalizeEventsParams.model_validate(
            {"instruction": "List every interval in which one of the labels below occurs.",
             "labels": {label: definition}, "fps": split.FPS}
        ).model_dump(mode="json")  # fmt: skip
        groups: dict[str, list[bool]] = {"first half": [], "second half": [], "near the cut": []}
        replies: dict[str, Any] = {}
        for name, forms in videos.items():
            audio = _audio(events[name], packaged_settings().audio_rate) if heard else absent
            items = [{"id": str(i), "inputs": {"video": form, "audio": audio}} for i, form in enumerate(forms)]
            whole, first, second = client.run(items, {**params, **engine})
            rows, apart = _rows(whole), [_rows(first), _rows(second, CUT_NS)]
            refused = [r["notes"][0]["counts"]["refused"] for r in (whole, first, second)]
            replies[name] = {"split": rows, "halves as clips": apart, "refused": refused, "events": events[name]}
            for event in events[name][:-1]:
                groups["first half" if event[0] < CUT else "second half"].append(_found(event, rows))
            groups["near the cut"] += [_found(part, rows) for part in _halves(events[name][-1])]
        table[condition] = {"found": {g: [sum(f), len(f)] for g, f in groups.items()}, "replies": replies}
        print(condition, table[condition])
    if os.environ.get(RESULTS):
        Path(os.environ[RESULTS]).write_text(json.dumps(table, indent=1))
    for condition, found in table.items():
        for name, reply in found["replies"].items():
            assert reply["refused"] == [1, 0, 0], f"{condition}, {name}: the video was not split once"
            assert reply["split"] == sorted(sum(reply["halves as clips"], [])), f"{condition}, {name}"
        for group, (matched, of) in found["found"].items():
            assert matched >= of - SLACK, f"{condition}, {group}: {matched} of {of} events at their times"
