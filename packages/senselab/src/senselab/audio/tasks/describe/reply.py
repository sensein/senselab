"""What the backends of `audio.describe` share: the longest input, the stub model, and one item's answer.

Imports are numpy, `senselab_worker`, and `senselab.item_faults`.
"""

import hashlib
from collections.abc import Callable, Mapping
from typing import Any, Final, NamedTuple, Protocol

import numpy
from senselab_worker.canonical import canonical_text
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.notes import validation
from senselab_worker.units import NS_PER_S

from senselab.item_faults import absent, in_seconds, per_item

__all__ = ["EXPECTED_RATE", "MAX_AUDIO_SECONDS", "MAX_SAMPLES", "Describer", "Reply", "StubModel", "describe_items"]

EXPECTED_RATE: Final = 16_000  # invariant: the rate both models' feature extractors take
MAX_AUDIO_SECONDS: Final = 600  # invariant: derivation in config-derivations.md, under audio/tasks/describe
"""The longest recording of the task, for every backend."""
MAX_SAMPLES: Final = MAX_AUDIO_SECONDS * EXPECTED_RATE


class Reply(NamedTuple):
    """A model's answer to one prompt: its text, and whether it ended at the token limit."""

    text: str
    cut_off: bool


class Describer(Protocol):
    """A loaded model or engine that answers a prompt about mono 16 kHz samples."""

    def describe(self, samples: numpy.ndarray, prompt: str, max_new_tokens: int) -> Reply:
        """Return the greedy reply to `prompt` about `samples`."""


class StubModel:
    """The fake stack's model: a text derived from the samples."""

    def describe(self, samples: numpy.ndarray, prompt: str, max_new_tokens: int) -> Reply:  # noqa: ARG002
        """Return a description naming the samples' digest."""
        digest = hashlib.sha256(samples.astype(numpy.float32).tobytes()).hexdigest()[:8]
        return Reply(f"stub description {digest}", False)


def describe_items(
    backend: str,
    model: Describer,
    read: Callable[[dict[str, Any]], numpy.ndarray],
    items: list[dict[str, Any]],
    params: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"description"}, "notes": [<validation>]}` per item, or its typed fault.

    `read` gives an item's mono 16 kHz samples, and `params` holds the task's `prompt` and `max_new_tokens`. Audio
    longer than `MAX_AUDIO_SECONDS` is a content fault before the model is asked. A reply cut off
    at `max_new_tokens` is `Absent` (`cut-off`) in `description` and counted in its note. An empty reply is a fault.
    """
    prompt, limit = str(params["prompt"]), int(params["max_new_tokens"])
    cut: dict[str, int] = {}

    def describe(item: dict[str, Any]) -> dict[str, Any]:
        samples = read(item)
        if samples.size > MAX_SAMPLES:
            raise ContentFault(
                f"{backend} takes at most {MAX_AUDIO_SECONDS} s of audio, got "
                f"{in_seconds(samples.size * NS_PER_S / EXPECTED_RATE)}; cut it first, for example with signal.windows"
            )
        reply = model.describe(samples, prompt, limit)
        cut[str(item["id"])] = int(reply.cut_off)
        if reply.cut_off:
            return {"description": absent("cut-off")}
        if not reply.text.strip():
            raise ContentFault("the model returned no text for the prompt")
        return {"description": {"format": "text@1.0", "content": canonical_text(reply.text.strip())}}

    results = per_item(items, injected(dict(params)), describe)
    for item, result in zip(items, results, strict=True):
        if "outputs" in result:
            result["notes"] = [validation(backend, {"cut_off": cut[str(item["id"])]})]
    return results
