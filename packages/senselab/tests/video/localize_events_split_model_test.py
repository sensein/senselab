"""`video.localize_events` on the model, over videos too long for one request: each is split and answered in halves.

The engine runs with its packaged settings, and its own refusal causes the split (`localize_split_fixture`). Each video
has an event at, across, or within one period of its frames sent of the cut. The model does not place what is seen in
large frames, so the silent videos of 1280x720 show the split alone; their events are counted, not judged.
A reply's extra events are ignored: the test shows that splitting works, not how accurate the task is.
`LOCALIZE_SPLIT_RESULTS` names a JSON file the replies and counts are written to, when set.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import localize_split_fixture as split
import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.video.tasks.localize_events.api import LocalizeEventsParams, packaged_settings
from senselab.video.tasks.localize_events.vllm import QWEN3_OMNI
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
TOLERANCE_NS = NS
"""How far each edge of a reply may be from its event's: the model's time step at 2 fps."""
SLACK = 2
"""How many events of a group the model may miss: the margin of the usecase's minimums."""
SQUARE = ("red square", "a red square is on the screen")
CONDITIONS = {
    "square, silent": (split.MIDDLE, SQUARE, False),
    "tone, with audio": (split.LARGE, ("tone", "a pure beep is heard in the soundtrack"), True),
    "square, silent, 1280x720": (split.LARGE, SQUARE, False),
}
COUNTED_ONLY = {"square, silent, 1280x720"}
"""The conditions whose events are not judged: a known failure of the model on large frames."""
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
side, top, across, tall = height * 5 // 12, height // 4, width * 3 // 64, height // 12
for i in range(frames):
    image = numpy.full((height, width, 3), 90, dtype=numpy.uint8)
    left = (i * width // 160) % (width - across)
    image[-2 * tall : -tall, left : left + across] = 230
    if any(a <= i / rate < b for a, b in events):
        image[top : top + side, (width - side) // 2 : (width + side) // 2] = (220, 20, 20)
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


LARGEST_VIDEO = """
import json
import sys

from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY

name, revision, length, limits = json.loads(sys.argv[1])
config = ModelConfig(
    model=name, revision=revision, tokenizer_revision=revision, max_model_len=length, limit_mm_per_prompt=limits
)
items = {kind: 1 for kind, limit in limits.items() if limit}
info = MULTIMODAL_REGISTRY.get_processing_info(config)
print(info.get_mm_max_tokens_per_item(seq_len=length, mm_counts=items)["video"])
"""
"""Prints the tokens of the largest video the engine makes room for, by the rule it sizes its encoder cache with."""


def _env(python: str | Path, script: str, *given: object) -> str:
    args = [g if isinstance(g, str) else json.dumps(g) for g in given]
    done = subprocess.run(
        [str(python), "-I", "-c", script, *args], capture_output=True, text=True, check=False, timeout=1800
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""


def _audio(events: list[tuple[float, float]], end_s: float, rate: int) -> dict[str, Any]:
    t = numpy.arange(round(end_s * rate)) / rate
    beep = 0.3 * numpy.sin(2 * numpy.pi * 880 * t) * sum(((t >= a) & (t < b)) for a, b in events)
    return {
        "format": "audio@5.0",
        "groups": {"audio": {"sampling_rate": float(rate), "data": beep.astype(numpy.float32)[None, :]}},
        "anchor": {"clock_id": "audio-clock", "absolute_start_ns": None},
    }


def _rows(result: dict[str, Any], start_ns: int = 0) -> list[list[int]]:
    """Return the intervals of a result in ns, moved by `start_ns`."""
    assert "outputs" in result, result.get("error")
    found = from_wire_form(result["outputs"]["segments"])
    assert isinstance(found, Intervals), found
    edges = zip(found.start_ns.tolist(), found.end_ns.tolist(), strict=True)
    return [[a + start_ns, b + start_ns] for a, b in edges]


def _halves(event: tuple[float, float], cut_s: float) -> list[tuple[float, float]]:
    """Return the parts of `event` before and after the cut."""
    parts = [(max(event[0], a), min(event[1], b)) for a, b in ((0.0, cut_s), (cut_s, event[1]))]
    return [(a, b) for a, b in parts if a < b]


def _found(event: tuple[float, float], rows: list[list[int]], cut_s: float) -> bool:
    """Whether a row in the half of `event` has both edges within `TOLERANCE_NS` of it."""
    half = [r for r in rows if (r[0] >= cut_s * NS) == (event[0] >= cut_s)]
    return any(all(abs(got - want * NS) <= TOLERANCE_NS for got, want in zip(r, event, strict=True)) for r in half)


def _videos(python: str | Path, where: Path, case: split.Case) -> dict[str, list[dict[str, Any]]]:
    """Return each video of `case` and its two halves as clips, in wire form."""
    forms = {}
    spans = [(0, round(case.cut_s * NS)), (round(case.cut_s * NS), round(case.end_s * NS))]
    for name, events in case.events().items():
        path = where / f"{case.size[1]}-{name}.mkv"
        _env(python, MAKE, str(path), [case.size, split.RATE, case.frames, events])
        video = video_io.open_video(path)
        whole = wire_form(video.model_copy(update={"stamp": video_io.stamp(video.source)}))
        roots = json.loads(_env(python, ROOTS, [whole, spans]))
        halves = [{**clip_wire(whole, s, r, None), "stamp": whole["stamp"]} for s, r in zip(spans, roots, strict=True)]
        forms[name] = [whole, *halves]
    return forms


@pytest.mark.timeout(1800)
def test_a_whole_video_is_over_the_engines_own_limit_and_its_halves_are_not(real_worker: RealWorkers) -> None:
    """The engine's encoder cache holds fewer video tokens than a whole video has, and as many as each half's."""
    [backend] = [b for b in REGISTRY.backends("video.localize_events") if b.name == "vllm"]
    python = packaged().open_env(backend, real_worker.profile, real_worker.device).python
    settings, entry = VllmParams().settings, CATALOGUE.entry(QWEN3_OMNI)
    limits = settings.limit_mm_per_prompt.model_dump(mode="json")
    largest = int(_env(python, LARGEST_VIDEO, [entry.id, entry.revision, settings.max_model_len, limits]))
    print("largest video:", largest, "tokens")
    for case in (split.MIDDLE, split.LARGE):
        whole, *halves = case.video_tokens
        assert whole > largest >= max(halves), case.size


@pytest.mark.timeout(3600)
def test_a_video_too_long_for_one_request_is_split_and_its_events_keep_their_times(
    real_worker: RealWorkers, tmp_path: Path
) -> None:
    """The engine refuses each video once; the reply is that of its two halves as clips, at the recording's times."""
    [backend] = [b for b in REGISTRY.backends("video.localize_events") if b.name == "vllm"]
    python = packaged().open_env(backend, real_worker.profile, real_worker.device).python
    videos = {case: _videos(python, tmp_path, case) for case in (split.MIDDLE, split.LARGE)}
    absent = {"format": "absent@1.0", "cause_class": "content", "cause": "no-audio", "source": None}
    engine = {"backend_params": {"settings": VllmParams().settings.model_dump(mode="json")}}
    client = real_worker("video.localize_events", "vllm")
    table: dict[str, dict[str, Any]] = {}
    for condition, (case, (label, definition), heard) in CONDITIONS.items():
        cut = float(case.cut_s)
        params = LocalizeEventsParams.model_validate(
            {"instruction": "List every interval in which one of the labels below occurs.",
             "labels": {label: definition}, "fps": case.fps}
        ).model_dump(mode="json")  # fmt: skip
        groups: dict[str, list[bool]] = {"first half": [], "second half": [], "near the cut": []}
        replies: dict[str, Any] = {}
        for name, events in case.events().items():
            audio = _audio(events, float(case.end_s), packaged_settings().audio_rate) if heard else absent
            items = [{"id": str(i), "inputs": {"video": v, "audio": audio}} for i, v in enumerate(videos[case][name])]
            whole, first, second = client.run(items, {**params, **engine})
            rows, apart = _rows(whole), [_rows(first), _rows(second, round(case.cut_s * NS))]
            refused = [r["notes"][0]["counts"]["refused"] for r in (whole, first, second)]
            replies[name] = {"split": rows, "halves as clips": apart, "refused": refused, "events": events}
            for event in events[:-1]:
                groups["first half" if event[0] < cut else "second half"].append(_found(event, rows, cut))
            groups["near the cut"] += [_found(part, rows, cut) for part in _halves(events[-1], cut)]
        table[condition] = {"found": {g: [sum(f), len(f)] for g, f in groups.items()}, "replies": replies}
        print(condition, table[condition])
    if os.environ.get(RESULTS):
        Path(os.environ[RESULTS]).write_text(json.dumps(table, indent=1))
    for condition, found in table.items():
        for name, reply in found["replies"].items():
            assert reply["refused"] == [1, 0, 0], f"{condition}, {name}: the video was not split once"
            assert reply["split"] == sorted(sum(reply["halves as clips"], [])), f"{condition}, {name}"
    for condition in CONDITIONS.keys() - COUNTED_ONLY:
        for group, (matched, of) in table[condition]["found"].items():
            assert matched >= of - SLACK, f"{condition}, {group}: {matched} of {of} events at their times"
