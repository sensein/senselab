"""A host backend that does with each payload what its `do` says.

`refuse`, `break`, `untyped` and `leave` are raised; `once` is an answer until its process has given one; `nothing`,
`few` and `mistyped` are wrong answers; `die` ends the process, `hang` never returns, `lack` and `half` are absent,
`roll` is random, `say` is an answer. `full` and `lost` are a full disk and a lack of memory.
"""

import errno
import os
import time
from typing import Any

import numpy
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import Intervals, Transcript, TranscriptNode
from senselab_core.kernel.wire import wire_form
from senselab_worker.faults import ContentFault

answered = 0
"""How many items this process was asked for `once`."""
RAISED: dict[str, BaseException] = {
    "refuse": ContentFault("two channels are needed"),
    "break": ValueError("list index out of range"),
    "untyped": RuntimeError("stereo unsupported"),
    "leave": SystemExit("bye"),
    "full": OSError(errno.ENOSPC, os.strerror(errno.ENOSPC)),
    "lost": MemoryError("Unable to allocate 4 GiB"),
}
ABSENT = Absent(cause_class="content", cause="no-speech")


def load(init: dict[str, Any]) -> None:  # noqa: ARG001 - a worker load
    """Load nothing, or break when the environment says so."""
    if os.environ.get("FICKLE_START"):
        raise RuntimeError("no weights")


def _given(payload: dict[str, Any]) -> dict[str, Any]:
    do = payload["do"]
    if do in RAISED:
        raise RAISED[do]
    if do == "die":
        os._exit(3)
    if do == "mistyped":
        return {"spans": 7, "words": wire_form(ABSENT)}
    if do == "hang":
        while True:
            time.sleep(1)
    if do == "lack":
        return {"spans": wire_form(ABSENT), "words": wire_form(ABSENT)}
    value = numpy.random.default_rng().random() if do == "roll" else float(payload.get("value", 0.5))
    end_ns = round(payload.get("end_s", 1) * 1e9)
    spans = Intervals.model_validate(
        {
            "start_ns": [0],
            "end_ns": [end_ns],
            "label": ["a"],
            "clock_id": "recording",
            "time_step_ns": 10_000_000,
            "value_names": ["sure"],
            "value_units": ["probability"],
            "values": [[value]],
        }
    )
    words = Transcript(segments=(TranscriptNode(text=payload.get("text", "oak")),))
    return {"spans": wire_form(spans), "words": wire_form(ABSENT if do == "half" else words)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001 - a worker handle
    """Return, per item, what its payload asks for."""
    global answered  # noqa: PLW0603 - the state of a tool that works once
    asked = {item["inputs"]["payload"]["do"] for item in items}
    answered += len(items) * ("once" in asked)
    if answered > 1:
        raise RuntimeError("stereo unsupported")
    if "nothing" in asked:
        return None  # type: ignore[return-value]
    if "few" in asked:
        return []
    out: list[dict[str, Any]] = []
    for item in items:
        try:
            out.append({"outputs": _given(item["inputs"]["payload"])})
        except (ContentFault, ValueError) as error:
            out.append({"error": error})
    return out
