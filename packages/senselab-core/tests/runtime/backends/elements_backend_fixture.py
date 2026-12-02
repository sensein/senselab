"""A host backend with list outputs, a reader of their elements and a `bool` output.

By the item's input ports: `spans` (`"a,b,a"`) gives on `segments` one recording per letter, its samples the letter's
and its anchor its position on one parent clock, so equal letters are equal samples at different spans; `recording`
gives itself twice on `segments`, on its own clock; `audio` (or `clip`) gives the sum of its samples on `value`;
`fragile` fails the recording of letter `a` and gives any other's sum; `answer` gives `yes` as true, `no` as false,
`missing` no output and anything else an absence on `ok`.
"""

from typing import Any

import numpy
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor
from senselab_worker.faults import ContentFault

RATE = 8000
SAMPLES = 80
NS_PER_SPAN = 10**9
COPIES = 2


def samples(letter: str) -> numpy.ndarray:
    """Return the samples of `letter`: a ramp whose slope is the letter's position in the alphabet."""
    return numpy.arange(SAMPLES, dtype=numpy.float32) * (ord(letter) - ord("a") + 1) / SAMPLES


def segment(letter: str, position: int) -> Audio:
    """Return the recording of `letter` at `position`: samples of the letter, anchored at the position's start."""
    held = Audio.from_array(samples(letter), RATE)
    return Audio(groups=held.groups, anchor=TimeAnchor(clock_id="parent", absolute_start_ns=position * NS_PER_SPAN))


def load(init: dict[str, Any]) -> object:
    """Return `init` as the state."""
    return init


def _outputs(inputs: dict[str, Any]) -> dict[str, object]:
    if "spans" in inputs:
        return {"segments": [segment(letter, i) for i, letter in enumerate(str(inputs["spans"]).split(","))]}
    if "recording" in inputs:
        return {"segments": [inputs["recording"]] * COPIES}
    if "audio" in inputs or "clip" in inputs:
        audio = inputs["audio"] if "audio" in inputs else inputs["clip"]
        return {"value": repr(round(float(sum(g.data.sum() for g in audio.groups.values())), 3))}
    answer = inputs["answer"]
    if answer == "missing":
        return {}
    return {"ok": answer == "yes" if answer in ("yes", "no") else Absent(cause_class="content", cause="unfitted")}


class Unhearable(ContentFault):
    """The recording of letter `a`, which `fragile` refuses."""


def _letter(audio: Audio) -> str:
    """Return the letter whose samples `audio` holds (`samples`)."""
    data = next(iter(audio.groups.values())).data
    assert data is not None
    return chr(ord("a") + round(float(data.ravel()[1]) * SAMPLES) - 1)


def _entry(inputs: dict[str, Any]) -> dict[str, Any]:
    if "fragile" in inputs and _letter(inputs["fragile"]) == "a":
        return {"error": Unhearable("the recording of letter a is not read")}
    return {"outputs": _outputs({"audio": inputs["fragile"]} if "fragile" in inputs else inputs)}


def handle(state: object, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return each item's outputs from its inputs, or its error."""
    return [_entry(item["inputs"]) for item in items]
