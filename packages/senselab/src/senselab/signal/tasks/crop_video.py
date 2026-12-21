"""Worker of backend `pyav` of `signal.crop`: the clips of a `video@1.1` item and their extents, or its typed fault.

`load` takes `{"stub": True}` for the stub engine or `{}` for PyAV. A clip is the frames of a span re-encoded as H.264
in an MP4 with the backend's `settings`, named by the root of the frames it decodes to. Imports are stdlib, numpy,
`senselab_worker`, and `senselab.item_faults`, `senselab.multimodal.frames` and `senselab.signal.tasks.windowing`;
`av` loads when a container is first read.
"""

import hashlib
from collections.abc import Sequence
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.files import keep_fresh, output_dir, video_frames_identity, video_wire

from senselab.item_faults import per_item
from senselab.multimodal.frames import PyAvFrames, Range, StubFrames, Timeline, load
from senselab.signal.tasks.windowing import intervals_wire, seconds_ns

__all__ = ["WORKER_MODULE", "handle", "load", "plan_cut"]
WORKER_MODULE = "senselab.signal.tasks.crop_video"
ENCODER = "libx264"


def plan_cut(
    line: Timeline, starts_ns: Sequence[int] | numpy.ndarray, ends_ns: Sequence[int] | numpy.ndarray, pad_ns: int
) -> tuple[list[Range], list[int], list[int]]:
    """Return, for each span widened by `pad_ns` and stopped at the video's start, its frames and its extent.

    A clip holds the frames at or after the widened start and before its end. Its extent runs from its first frame's
    time to the time of the frame after its last, or the video's end.

    Raises:
        ContentFault: if a span starts before the video, ends after it, or leaves no frame.
    """
    times = line.times_ns
    ranges: list[Range] = []
    extent_starts, extent_ends = [], []
    for i, (start, end) in enumerate(zip(starts_ns, ends_ns, strict=True)):
        if start < 0:
            raise ContentFault(f"span {i} starts before the video, at {start} ns")
        if end > line.end_ns:
            raise ContentFault(f"span {i} ends after the video, at {end} ns of {line.end_ns}")
        first = int(numpy.searchsorted(times, max(0, start - pad_ns), side="left"))
        stop = int(numpy.searchsorted(times, end + pad_ns, side="left"))
        if stop <= first:
            raise ContentFault(f"span {i}, [{start}, {end}) ns, holds no frame at a step of {line.step_ns} ns")
        ranges.append((first, stop))
        extent_starts.append(int(times[first]))
        extent_ends.append(int(times[stop]) if stop < times.size else line.end_ns)
    return ranges, extent_starts, extent_ends


def handle(state: StubFrames | PyAvFrames, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"clips": [<video@1.1>, ...], "extents": <intervals@3.0>}, "notes": [...]}` per item.

    `params` holds the task's `pad_s`, `backend_params["settings"]` the encode settings and `_output_dir` the directory
    the clips are written into; the result's note names the encoder. An item that fails is its typed fault.

    Raises:
        ValueError: on a backend param other than `settings`.
    """
    given = params.get("backend_params", {})
    if set(given) - {"settings"}:
        raise ValueError(f"pyav takes only `settings` as a backend param, got {sorted(given)}")
    settings = dict(given["settings"]["encode"])
    pad_ns = seconds_ns(params["pad_s"])
    cut: set[str] = set()

    def crop(item: dict[str, Any]) -> dict[str, Any]:
        video, spans = item["inputs"]["series"], item["inputs"]["spans"]
        clocks = {video["anchor"]["clock_id"], video["identity"]}
        if spans["clock_id"] not in clocks:
            raise ContentFault(f"spans are on clock {spans['clock_id']!r}, the video on {sorted(clocks)}")
        line = state.timeline(video)
        ranges, starts, ends = plan_cut(line, numpy.asarray(spans["start_ns"]), numpy.asarray(spans["end_ns"]), pad_ns)
        extents = intervals_wire(starts, ends, spans["label"], spans["clock_id"], line.step_ns)
        if not ranges:
            return {"clips": [], "extents": extents}
        name = hashlib.sha256(str(item["id"]).encode()).hexdigest()[:16]
        paths = [output_dir(params) / f"{name}-{i}.mp4" for i in range(len(ranges))]
        with keep_fresh(params):
            roots = state.cut(video, ranges, paths, settings, line)
        absolute = video["anchor"]["absolute_start_ns"]
        clips = [
            video_wire(
                path,
                {
                    "clock_id": video_frames_identity(root),
                    "absolute_start_ns": None if absolute is None else absolute + start,
                },
                root,
            )
            for path, root, start in zip(paths, roots, starts, strict=True)
        ]
        cut.add(str(item["id"]))
        return {"clips": clips, "extents": extents}

    results = per_item(items, injected(params), crop)
    for item, result in zip(items, results, strict=True):
        if "outputs" in result and str(item["id"]) in cut:
            result["notes"] = [{"mode": "encode", "encoder": ENCODER}]
    return results
