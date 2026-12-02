"""A host backend with a list output, a reader of its elements and a `bool` output.

By the item's input ports: `spans` (`"a,b,a"`) gives on `segments` one recording per letter, its samples the letter's
and its anchor its position on one parent clock, so equal letters are equal samples at different spans; `audio` gives
the sum of its samples on `value`; `answer` gives `yes` as true, `no` as false and anything else as an absence on `ok`.
"""

from typing import Any

import numpy
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor

RATE = 8000
SAMPLES = 80
NS_PER_SPAN = 10**9


def segment(letter: str, position: int) -> Audio:
    """Return the recording of `letter` at `position`: samples of the letter, anchored at the position's start."""
    held = Audio.from_array(numpy.arange(SAMPLES, dtype=numpy.float32) * (ord(letter) - ord("a") + 1) / SAMPLES, RATE)
    return Audio(groups=held.groups, anchor=TimeAnchor(clock_id="parent", absolute_start_ns=position * NS_PER_SPAN))


def load(init: dict[str, Any]) -> object:
    """Return `init` as the state."""
    return init


def _outputs(inputs: dict[str, Any]) -> dict[str, object]:
    if "spans" in inputs:
        return {"segments": [segment(letter, i) for i, letter in enumerate(str(inputs["spans"]).split(","))]}
    if "audio" in inputs:
        return {"value": repr(round(float(sum(g.data.sum() for g in inputs["audio"].groups.values())), 3))}
    answer = inputs["answer"]
    return {"ok": answer == "yes" if answer in ("yes", "no") else Absent(cause_class="content", cause="unfitted")}


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return each item's outputs from its inputs."""
    return [{"outputs": _outputs(item["inputs"])} for item in items]
