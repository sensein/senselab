"""What every `audio.embeddings` worker shares: its loaded state, the stub model and the per-item `handle`."""

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_worker.fake import injected

from senselab.item_faults import mono_samples

STUB_DIMENSION = 192


class StubModel:
    """The fake stack's model: a vector derived from the samples, so different audio gives different vectors."""

    def embed(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return a finite `STUB_DIMENSION` vector seeded by the digest of `samples`."""
        seed = int.from_bytes(hashlib.sha256(samples.tobytes()).digest()[:8], "big")
        return numpy.random.default_rng(seed).standard_normal(STUB_DIMENSION).astype(numpy.float32)


@dataclass(frozen=True)
class State:
    """A loaded backend: the model (a stub or an encoder with `embed`) and the space its vectors live in."""

    model: Any  # noqa: ANN401 - a StubModel or an encoder
    space: str


def handle_items(  # noqa: PLR0913 - the loaded state, the request, and the audio contract the backend takes
    state: State, items: list[dict[str, Any]], params: dict[str, Any], who: str, rate: int, min_input_ns: int
) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"embedding": <embedding@1.0 wire form>}}` per item, or its typed fault.

    Each item is embedded alone, so no item is padded to another's length. `who` names the backend in a fault, `rate`
    is the sampling rate it takes and `min_input_ns` the shortest input.

    Raises:
        ValueError: on a backend param; these backends take none.
    """
    if params.get("backend_params"):
        raise ValueError(f"unknown backend params {sorted(params['backend_params'])}; known: []")
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, _ = mono_samples(item, faults, rate, who, min_input_ns)
            vector = state.model.embed(samples)
            results.append(
                {"outputs": {"embedding": {"format": "embedding@1.0", "vector": vector, "space": state.space}}}
            )
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
