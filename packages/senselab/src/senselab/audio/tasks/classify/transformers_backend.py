"""Backend `transformers` of `audio.classify`: a transformers audio classifier in the host env."""

from typing import Any

from senselab_core.kernel.declare import backend

from senselab.audio.tasks.classify.transformers import (
    AST_MODEL,
    EMOTION_MODEL,
    EXPECTED_RATE,
    MIN_INPUT_NS,
    WORKER_MODULE,
    TransformersParams,
)
from senselab.text.tasks.pii_spans.profile import SLICE_SOURCE
from senselab.transformers_host import TRANSFORMERS_HOST

SPEECH_HOST: dict[str, Any] = {
    "min_input_ns": MIN_INPUT_NS,
    "audio_channels": 1,
    "audio_rate": EXPECTED_RATE,
    "data_sources": (SLICE_SOURCE, "data/catalogue.yaml"),
    **TRANSFORMERS_HOST,
}
"""The fields of a transformers backend on the host that scores windows of mono speech at `EXPECTED_RATE`."""


@backend(
    task="audio.classify",
    models=(AST_MODEL, EMOTION_MODEL),
    params=TransformersParams,
    worker=WORKER_MODULE,
    **SPEECH_HOST,
)
class Transformers:
    """A transformers audio classifier over the pinned catalogue model it is called with; windows are scored alone."""
