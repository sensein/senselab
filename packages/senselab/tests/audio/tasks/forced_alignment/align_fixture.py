"""Items of `audio.align` for the backend tests: a tone, a transcript wire form and the item holding both."""

from typing import Any

import numpy
from senselab_core.kernel.results import Transcript
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form

PARAMS: dict[str, Any] = {"language": None, "backend_params": {}}
NS = 1_000_000_000


def tone(seconds: float = 2.0, rate: int = 16000, channels: int = 1, gain: float = 0.3) -> Audio:
    """Return a sine of `seconds` at `rate` in `channels` channels."""
    t = numpy.arange(max(1, round(seconds * rate))) / rate
    x = (gain * numpy.sin(2 * numpy.pi * 220 * t)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def segment(text: str, span: tuple[int, int] | None = None, clock_id: str = "") -> dict[str, Any]:
    """Return a transcript segment wire form of `text`; `span` in ns, on `clock_id` (the audio's when empty)."""
    placed = None if span is None else {"start_ns": span[0], "end_ns": span[1], "clock_id": clock_id}
    return {"text": text, "span": placed, "confidence": None, "children": []}


def transcript(*segments: dict[str, Any]) -> dict[str, Any]:
    """Return a `transcript@3.0` wire form of `segments`, with no extent and no grid."""
    return {"format": "transcript@3.0", "segments": list(segments), "extent": None, "time_step_ns": None}


def item(name: str, audio: Audio, *segments: dict[str, Any]) -> dict[str, Any]:
    """Return the item `name` of `audio` and a transcript of `segments`, a spanless segment of "one two" by default.

    A segment whose span names no clock gets the audio's.
    """
    wire = wire_form(audio)
    clock = wire["anchor"]["clock_id"]
    fixed = [
        {**s, "span": None if s["span"] is None else {**s["span"], "clock_id": s["span"]["clock_id"] or clock}}
        for s in (segments or (segment("one two"),))
    ]
    return {"id": name, "inputs": {"audio": wire, "transcript": transcript(*fixed)}}


def outputs_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Return whether two results hold the same transcript."""
    return bool(a["outputs"]["transcript"] == b["outputs"]["transcript"])


def read(result: dict[str, Any]) -> Transcript:
    """Return the transcript of a successful result."""
    out = from_wire_form(result["outputs"]["transcript"])
    assert isinstance(out, Transcript)
    return out
