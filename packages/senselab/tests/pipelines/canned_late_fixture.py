"""The host worker of `canned_cut_off_fixture`, with a recognizer whose times cannot be right."""

from typing import Any

import canned_cut_off_fixture
import stub_crop_fixture
from canned_cut_off_fixture import RATE, load, state_bytes
from limited_whisper_fixture import Late
from senselab.audio.tasks.speech_to_text import huggingface as hf

__all__ = ["handle", "load", "state_bytes"]


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Do the step whose inputs the items have."""
    if frozenset(items[0]["inputs"]) != {"audio"} or "num_speakers" in params:
        return canned_cut_off_fixture.handle(state, items, params)
    heard = hf.State(Late(30 * RATE), RATE, 20_000_000)
    return hf.handle(heard, stub_crop_fixture.wired(items), {**params, "backend_params": {}})
