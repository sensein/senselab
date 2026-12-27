"""Worker of backend `pyav` of `signal.windows`: one `intervals@3.0` wire form per `video@3.0` item, or its typed fault.

`load` takes `{"stub": True}` for the stub engine or `{}` for PyAV. Imports are stdlib, numpy, `senselab_worker`, and
`senselab.item_faults`, `senselab.multimodal.frames` and `senselab.signal.tasks.windowing`; `av` loads when a container
is first read.
"""

from typing import Any

import numpy
from senselab_worker.fake import injected

from senselab.item_faults import per_item
from senselab.multimodal.frames import PyAvFrames, StubFrames, load, require_video
from senselab.signal.tasks.windowing import intervals_wire, plan, seconds_ns, snap_to_frames

__all__ = ["WORKER_MODULE", "handle", "load"]
WORKER_MODULE = "senselab.signal.tasks.windows_video"


def handle(state: StubFrames | PyAvFrames, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"windows": <intervals@3.0 wire form>}}` per item, or its typed fault.

    `params` holds the task's `length_s`, `hop_s`, `tail`, `min_tail_s` and `align`; the backend takes no param.

    Raises:
        ValueError: on a backend param.
    """
    if params.get("backend_params"):
        raise ValueError(f"pyav takes no backend params, got {sorted(params['backend_params'])}")

    def windows(item: dict[str, Any]) -> dict[str, Any]:
        video = item["inputs"]["series"]
        require_video(video)
        line = state.timeline(video)
        hop = params["hop_s"]
        starts, ends = plan(
            line.end_ns,
            seconds_ns(params["length_s"]),
            None if hop is None else seconds_ns(hop),
            params["tail"],
            seconds_ns(params["min_tail_s"]),
        )
        if params["align"] == "frames":
            starts = snap_to_frames(starts, line.times_ns, line.end_ns)
            ends = snap_to_frames(ends, line.times_ns, line.end_ns)
        wire = intervals_wire(
            starts, ends, numpy.arange(len(starts), dtype=numpy.int64), video["anchor"]["clock_id"], line.step_ns
        )
        return {"windows": wire}

    return per_item(items, injected(params), windows, ("windows",))
