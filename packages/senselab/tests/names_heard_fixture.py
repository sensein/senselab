"""Host workers for `audio.speech_to_text` and `text.pii_spans`: each model hears one word, and names are found."""

from collections.abc import Mapping
from typing import Any

import numpy
from senselab_core.kernel.results import TextSpans, Transcript, TranscriptNode
from senselab_core.kernel.signals import Text
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.audio_io import SoundFileReader

HEARD = {"openai/whisper-large-v3-turbo": ("Ann", 0.2), "Qwen/Qwen3-ASR-1.7B": ("Bob", 1.0)}
"""The word each model hears, and the second it starts at; it lasts `LASTS_S`."""
LASTS_S = 0.4


def load(init: Mapping[str, Any]) -> str:
    """Return the id of the model, which is empty for a stub that is told none."""
    return str(init)


def state_bytes(state: str) -> int:  # noqa: ARG001 - there is no model
    """Return the size of the state."""
    return 0


def _heard(state: str, clock: str) -> Transcript:
    [(word, at)] = [heard for model, heard in HEARD.items() if model.rsplit("/", 1)[-1] in state]
    span = Span(start_ns=int(at * 1e9), end_ns=int((at + LASTS_S) * 1e9), clock_id=clock)
    said = TranscriptNode(text=word, span=span)
    return Transcript(segments=(said,), extent=span, time_step_ns=1)


def _found(text: Text) -> TextSpans:
    size = len(text.content)
    columns = {"start": numpy.array([0]), "end": numpy.array([size]), "label": numpy.array(["name"])}
    return TextSpans(text=text.identity, length=size, **columns)


def handle(state: str, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:  # noqa: ARG001
    """Return the transcript of each item that has audio, and the span of the word of each that has text."""
    given = [item["inputs"] for item in items]
    return [
        {"outputs": {"transcript": wire_form(_heard(state, i["audio"].anchor.clock_id), SoundFileReader())}}
        if "audio" in i
        else {"outputs": {"spans": wire_form(_found(i["text"]), SoundFileReader())}}
        for i in given
    ]
