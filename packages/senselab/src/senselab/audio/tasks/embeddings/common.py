"""What every `audio.embeddings` worker shares: its loaded state, the stub model and the per-item `handle`."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_worker.fake import FakeFaults, injected
from senselab_worker.faults import ContentFault
from senselab_worker.notes import validation
from senselab_worker.units import NS_PER_S

from senselab.item_faults import NOT_REQUESTED, in_seconds

STUB_DIMENSION = 192
STUB_OUTPUT_LAYER = 2
STUB_STEP_SAMPLES = 320
LAYERS = ("output", "all")
POOLS = ("mean", "none")
DEFAULT_CHOICE = (LAYERS[0], POOLS[0])
"""The `layers` and `pool` that give one `Embedding`."""
SHORTER_THAN_TRAINING = "shorter_than_training"
"""The validation count that is 1 when an item is shorter than the length of the pieces the model was trained on."""


class StubModel:
    """The fake stack's model: vectors derived from the samples, so different audio gives different vectors."""

    output_layer = STUB_OUTPUT_LAYER
    frame_step_samples = STUB_STEP_SAMPLES

    def embed(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return a finite `STUB_DIMENSION` vector seeded by the digest of `samples`."""
        return self._rng(samples).standard_normal(STUB_DIMENSION).astype(numpy.float32)

    def states(self, samples: numpy.ndarray, layers: str = "output") -> numpy.ndarray:
        """Return finite `(layers, frames, STUB_DIMENSION)` states seeded by the digest of `samples`."""
        count = 1 if layers == "output" else self.output_layer + 1
        frames = -(-samples.size // self.frame_step_samples)
        return self._rng(samples).standard_normal((count, frames, STUB_DIMENSION)).astype(numpy.float32)

    def max_samples(self, layers: str) -> int | None:  # noqa: ARG002 - a stub has no memory cost
        """Return None: the stub's items are not length-bound."""
        return None

    def measured_samples(self, layers: str) -> int | None:  # noqa: ARG002 - a stub has no memory cost
        """Return None: the stub has no measured cost."""
        return None

    @staticmethod
    def _rng(samples: numpy.ndarray) -> numpy.random.Generator:
        return numpy.random.default_rng(int.from_bytes(hashlib.sha256(samples.tobytes()).digest()[:8], "big"))


@dataclass(frozen=True)
class State:
    """A loaded backend: the model (a stub or an encoder with `embed`) and the space its vectors live in.

    `training_length_ns` is the length of the pieces the model was trained on, None when it is not known.
    """

    model: Any  # noqa: ANN401 - a StubModel or an encoder
    space: str
    training_length_ns: int | None = None


def _choice(params: dict[str, Any], name: str, allowed: tuple[str, ...]) -> str:
    value = params.get(name, allowed[0])
    if value not in allowed:
        raise ValueError(f"{name} is one of {list(allowed)}, got {value!r}")
    return str(value)


def check_length(  # noqa: PLR0913 - the model, the item, the choice and the rate
    model: Any,  # noqa: ANN401 - an encoder
    samples: numpy.ndarray,
    rate: int,
    layers: str,
) -> None:
    """Raise a content fault when `samples` is over the longest item `model` takes for `layers`.

    Raises:
        ContentFault: the item is longer than `model.max_samples(layers)`.
    """
    limit = model.max_samples(layers)
    if limit is None or samples.size <= limit:
        return
    got = f"got {in_seconds(samples.size * NS_PER_S / rate)}"
    if limit == model.measured_samples(layers):
        raise ContentFault(f"the cost is measured to {limit // rate} s; split the audio ({got})")
    raise ContentFault(
        f"layers={layers!r} takes at most {in_seconds(limit * NS_PER_S / rate)} of audio, {got}; split the audio"
    )


def layer_wire(  # noqa: PLR0913 - the model's states, the item's audio, and the two choices
    state: State, samples: numpy.ndarray, clock_id: str, rate: int, layers: str, pool: str
) -> dict[str, Any]:
    """Return the `layer-embeddings@1.0` wire form of `samples`: the chosen layers, pooled or per frame.

    A frame is a cell of the model's grid, clamped to the audio; a pooled result is one frame spanning it.
    """
    model = state.model
    states = model.states(samples, layers)
    duration_ns, step_ns = samples.size * NS_PER_S // rate, model.frame_step_samples * NS_PER_S // rate
    if pool == "mean":
        states = states.mean(axis=1, keepdims=True, dtype=numpy.float64).astype(numpy.float32)
        starts = numpy.zeros(1, dtype=numpy.int64)
        ends = numpy.full(1, duration_ns, dtype=numpy.int64)
    else:
        starts = numpy.arange(states.shape[1], dtype=numpy.int64) * step_ns
        ends = numpy.minimum(starts + step_ns, duration_ns)
    indices = [model.output_layer] if layers == "output" else list(range(model.output_layer + 1))
    return {
        "format": "layer-embeddings@1.0",
        "states": states,
        "layers": indices,
        "start_ns": starts,
        "end_ns": ends,
        "clock_id": clock_id,
        "time_step_ns": step_ns,
        "space": state.space,
    }


def handle_items(  # noqa: PLR0913 - the loaded state, the request, and the audio contract the backend takes
    state: State,
    items: list[dict[str, Any]],
    params: dict[str, Any],
    who: str,
    rate: int,
    min_input_ns: int,
    *,
    layered: bool,
    read: Callable[[dict[str, Any], FakeFaults, int, str, int | None], tuple[numpy.ndarray, str]],
) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"embedding": ..., "layer_embeddings": ...}}` per item, or its typed fault.

    The output layer mean-pooled is an `embedding@1.0` wire form and `layer_embeddings` is `Absent`; any other `layers`
    and `pool` is a `layer-embeddings@1.0` form, which only a `layered` backend gives. Each item is embedded alone, so
    no item is padded to another's length. `who` names the backend in a fault, `rate` is the sampling rate it takes and
    `min_input_ns` the shortest input. `read` gives an item's mono samples and clock id, as
    `senselab.item_faults.mono_samples` does for a wire form. With a `training_length_ns`, each result has a
    `validation` note that counts `shorter_than_training`.

    Raises:
        ValueError: on a backend param, a `layers` or `pool` outside the task's, or a choice a backend that is not
            `layered` does not give.
    """
    if params.get("backend_params"):
        raise ValueError(f"unknown backend params {sorted(params['backend_params'])}; known: []")
    choice = (_choice(params, "layers", LAYERS), _choice(params, "pool", POOLS))
    if choice != DEFAULT_CHOICE and not layered:
        raise ValueError(f"{who} gives the output layer mean-pooled only, not layers={choice[0]!r}, pool={choice[1]!r}")
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, clock_id = read(item, faults, rate, who, min_input_ns)
            if layered:
                check_length(state.model, samples, rate, choice[0])
            if choice == DEFAULT_CHOICE:
                vector = state.model.embed(samples)
                outputs = {
                    "embedding": {"format": "embedding@1.0", "vector": vector, "space": state.space},
                    "layer_embeddings": NOT_REQUESTED,
                }
            else:
                outputs = {
                    "embedding": NOT_REQUESTED,
                    "layer_embeddings": layer_wire(state, samples, clock_id, rate, *choice),
                }
            result: dict[str, Any] = {"outputs": outputs}
            if state.training_length_ns is not None:
                shorter = samples.size * NS_PER_S // rate < state.training_length_ns
                result["notes"] = [validation(who, {SHORTER_THAN_TRAINING: int(shorter)})]
            results.append(result)
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
