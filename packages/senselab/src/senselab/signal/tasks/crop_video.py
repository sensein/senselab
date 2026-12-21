"""Worker of backend `pyav` of `signal.crop`: the clips of a `video@3.0` item and their extents, or its typed fault.

`load` takes `{"stub": True}` for the stub engine or `{}` for PyAV. A clip is a span of the item's source, named by
the root of its frames and audio packets; nothing is written. Imports are stdlib, numpy, `senselab_worker`, and
`senselab.item_faults`, `senselab.multimodal.frames` and `senselab.signal.tasks.windowing`; `av` loads when a container
is first read.
"""

from collections.abc import Sequence
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.files import clip_wire

from senselab.item_faults import per_item
from senselab.multimodal.frames import PyAvFrames, Range, StubFrames, Timeline, load, require_grid, require_video
from senselab.signal.tasks.windowing import intervals_wire, seconds_ns

__all__ = ["WORKER_MODULE", "handle", "load", "plan_cut"]
WORKER_MODULE = "senselab.signal.tasks.crop_video"
ABSENT = {"format": "absent@1.0", "cause_class": "content", "cause": "no-frames", "source": None}
"""The clip of a span that holds no frame."""


def plan_cut(
    line: Timeline, starts_ns: Sequence[int] | numpy.ndarray, ends_ns: Sequence[int] | numpy.ndarray, pad_ns: int
) -> tuple[list[Range | None], list[int], list[int]]:
    """Return, for each span widened by `pad_ns` and stopped at the video's start, its frames and its extent.

    A clip holds the frames at or after the widened start and before its end; a span with none has no frames (None) and
    its extent is the span. An extent runs from the clip's first frame's time to the time of the frame after its last,
    or the video's end.

    Raises:
        ContentFault: if a span starts before the video or ends after it.
    """
    times = line.times_ns
    ranges: list[Range | None] = []
    extent_starts, extent_ends = [], []
    for i, (start, end) in enumerate(zip(starts_ns, ends_ns, strict=True)):
        if start < 0:
            raise ContentFault(f"span {i} starts before the video, at {start} ns")
        if end > line.end_ns:
            raise ContentFault(f"span {i} ends after the video, at {end} ns of {line.end_ns}")
        first = int(numpy.searchsorted(times, max(0, start - pad_ns), side="left"))
        stop = int(numpy.searchsorted(times, end + pad_ns, side="left"))
        if stop <= first:
            ranges.append(None)
            extent_starts.append(int(start))
            extent_ends.append(int(end))
            continue
        ranges.append((first, stop))
        extent_starts.append(int(times[first]))
        extent_ends.append(int(times[stop]) if stop < times.size else line.end_ns)
    return ranges, extent_starts, extent_ends


def on_source(line: Timeline, found: Range) -> tuple[int, int]:
    """Return the span on the source container's clock of the frames `found` of `line`."""
    times, (_, end) = line.on_source()
    first, stop = found
    return int(times[first]), int(times[stop]) if stop < times.size else end


def handle(state: StubFrames | PyAvFrames, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"clips": [<video@3.0>, ...], "extents": <intervals@3.0>}}` per item.

    `params` holds the task's `pad_s`; the backend takes no param. An item that fails is its typed fault.

    Raises:
        ValueError: on a backend param.
    """
    if params.get("backend_params"):
        raise ValueError(f"pyav takes no backend params, got {sorted(params['backend_params'])}")
    pad_ns = seconds_ns(params["pad_s"])

    def crop(item: dict[str, Any]) -> dict[str, Any]:
        video, spans = item["inputs"]["series"], item["inputs"]["spans"]
        require_video(video)
        clocks = {video["anchor"]["clock_id"], video["identity"]}
        if spans["clock_id"] not in clocks:
            raise ContentFault(f"spans are on clock {spans['clock_id']!r}, the video on {sorted(clocks)}")
        line = state.timeline(video)
        require_grid(line)
        ranges, starts, ends = plan_cut(line, numpy.asarray(spans["start_ns"]), numpy.asarray(spans["end_ns"]), pad_ns)
        extents = intervals_wire(starts, ends, spans["label"], spans["clock_id"], line.step_ns)
        found = [r for r in ranges if r is not None]
        if not found:
            return {"clips": [ABSENT for _ in ranges], "extents": extents}
        cut = [on_source(line, r) for r in found]
        times, (zero, _) = line.on_source()
        made = state.roots(video, cut)
        for (first, stop), (held, _) in zip(found, made, strict=True):
            if held != times[first:stop].tolist():
                raise ContentFault(f"frames {first} to {stop} decode at other times than the video's timeline lists")
        absolute = video["anchor"]["absolute_start_ns"]
        clips = iter(
            clip_wire(video, span, str(root), None if absolute is None else absolute + span[0] - zero)
            for span, (_, root) in zip(cut, made, strict=True)
        )
        return {"clips": [ABSENT if r is None else next(clips) for r in ranges], "extents": extents}

    return per_item(items, injected(params), crop)
