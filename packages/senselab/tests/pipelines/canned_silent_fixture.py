"""`canned_cut_off_fixture`'s worker with a recognizer and a diarizer that hear nothing."""

from collections.abc import Mapping, Sequence
from typing import Any

import canned_cut_off_fixture as canned
import stub_crop_fixture
from canned_cut_off_fixture import load, state_bytes  # noqa: F401 - the worker's entry points
from senselab.audio.tasks.speaker_diarization import pyannote
from senselab.audio.tasks.speech_to_text import huggingface as hf


class Silent(hf.StubPipeline):
    """The stub recognizer, with no text for any recording."""

    def __call__(self, inputs: Sequence[Mapping[str, Any]], **kwargs: Any) -> list[dict[str, Any]]:  # noqa: ANN401
        """Return an empty text per input."""
        return [{"text": "", "chunks": []} for _ in inputs]


class NoVoice(pyannote.StubModel):
    """The stub diarizer, with no turn in any recording."""

    def diarize(self, *_: object) -> tuple[list[tuple[str, float, float]], dict[str, int]]:
        """Return no turn."""
        return [], {}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Recognize nothing; do every other step as `canned_cut_off_fixture` does."""
    if "num_speakers" in params:
        heard = stub_crop_fixture.wired(items)
        return pyannote.handle(pyannote.State(NoVoice()), heard, {**params, "backend_params": {}})
    if set(items[0]["inputs"]) == {"audio"}:
        return hf.handle(hf.State(Silent(), canned.RATE, 20_000_000), items, {**params, "backend_params": {}})
    return canned.handle(state, items, params)
