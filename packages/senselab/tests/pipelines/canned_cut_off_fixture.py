"""One host worker for every step of `speech_pii`; its recognizer is cut off on a video of more than `MOST` bytes."""

from collections.abc import Mapping
from typing import Any

import numpy
import stub_crop_fixture
from limited_whisper_fixture import Limited
from senselab.audio.tasks.forced_alignment import qwen_aligner
from senselab.audio.tasks.redact import mask
from senselab.audio.tasks.speech_to_text import huggingface as hf
from senselab.multimodal.tasks.demux.pyav import audio_wire
from senselab.signal.tasks import channels, resample
from senselab.text.tasks.pii_spans import transformers as pii

MOST = 100_000
RATE = 16_000
STUB = {"stub": True, "device": "cpu"}


def load(init: Mapping[str, Any]) -> None:  # noqa: ARG001 - each step loads its own stub
    """Hold nothing."""


def tone(size: int) -> numpy.ndarray:
    """Return the `size` samples of the canned soundtrack, a tone that fades to half."""
    return (numpy.sin(numpy.arange(size) / 7.0) * numpy.linspace(1, 0.5, size)).astype(numpy.float32)


def _sound(video: Mapping[str, Any]) -> dict[str, Any]:
    """Return a tone of a sample per byte of the video's file, on the video's clock."""
    samples = tone(video["stamp"]["size"])
    return {"outputs": {"audio": audio_wire(samples[None], float(RATE), video["anchor"])}}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Do the step whose inputs the items have, with that step's own worker."""
    items, params = stub_crop_fixture.wired(items), {**params, "backend_params": {}}
    ports = frozenset(items[0]["inputs"])
    if ports == {"video"}:
        return [_sound(item["inputs"]["video"]) for item in items]
    if ports == {"series"}:
        done: list[dict[str, Any]] = (channels if "op" in params else resample).handle(state, items, params)
        return done
    if ports == {"audio"}:
        return hf.handle(hf.State(Limited(MOST), RATE, 20_000_000), items, params)
    if ports == {"audio", "transcript"}:
        return qwen_aligner.handle(qwen_aligner.load(STUB), items, params)
    if ports == {"text"}:
        return pii.handle(pii.load(STUB), items, params)
    return mask.handle(state, items, params)


def state_bytes(state: None) -> int:  # noqa: ARG001 - nothing is held
    """Return 0."""
    return 0
