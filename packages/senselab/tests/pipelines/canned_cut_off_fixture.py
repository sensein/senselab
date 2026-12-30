"""One host worker for every step of `speech_pii`; its recognizer is cut off on a video of more than `MOST` bytes."""

from collections.abc import Mapping
from typing import Any

import numpy
import stub_crop_fixture
from limited_whisper_fixture import Limited
from senselab.audio.tasks import unwritten_speech
from senselab.audio.tasks.forced_alignment import qwen_aligner
from senselab.audio.tasks.redact import mask, mask_spans
from senselab.audio.tasks.speaker_diarization import pyannote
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
    worker, held = _step(state, ports, params)
    done: list[dict[str, Any]] = worker.handle(held, items, params)
    return done


def _step(state: None, ports: frozenset[str], params: Mapping[str, Any]) -> tuple[Any, Any]:
    """Return the worker of the step with these `ports` and `params`, and the state it takes."""
    if ports == {"series"}:
        return (channels if "op" in params else resample), state
    if ports == {"audio"}:
        if "num_speakers" in params:
            return pyannote, pyannote.load({"stub": True})
        return hf, hf.State(Limited(MOST), RATE, 20_000_000)
    models: dict[frozenset[str], Any] = {frozenset({"audio", "transcript"}): qwen_aligner, frozenset({"text"}): pii}
    if ports in models:
        return models[ports], models[ports].load(STUB)
    rules = {frozenset({"turns", "transcript"}): unwritten_speech, frozenset({"audio", "spans"}): mask_spans}
    return rules.get(ports, mask), state


def state_bytes(state: None) -> int:  # noqa: ARG001 - nothing is held
    """Return 0."""
    return 0
