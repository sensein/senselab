"""What every `audio.embeddings` worker shares: its loaded state, the stub model and the per-item `handle`."""

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.item_faults import NOT_MEASURED, mono_samples

STUB_DIMENSION = 192
STUB_OUTPUT_LAYER = 2
STUB_STEP_SAMPLES = 320
LAYERS = ("output", "all")
POOLS = ("mean", "none")
MEMORY_PARAM = "memory_bytes"
"""The backend param of a layered backend: the memory of one worker, which its length limit is derived from."""
DEFAULT_CHOICE = (LAYERS[0], POOLS[0])
"""The `layers` and `pool` that give one `Embedding`."""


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

    def max_samples(self, layers: str, memory_bytes: int | None) -> int | None:  # noqa: ARG002 - a stub has no memory cost
        """Return None: the stub's items are not length-bound."""
        return None

    @staticmethod
    def _rng(samples: numpy.ndarray) -> numpy.random.Generator:
        return numpy.random.default_rng(int.from_bytes(hashlib.sha256(samples.tobytes()).digest()[:8], "big"))


@dataclass(frozen=True)
class State:
    """A loaded backend: the model (a stub or an encoder with `embed`) and the space its vectors live in."""

    model: Any  # noqa: ANN401 - a StubModel or an encoder
    space: str


def _choice(params: dict[str, Any], name: str, allowed: tuple[str, ...]) -> str:
    value = params.get(name, allowed[0])
    if value not in allowed:
        raise ValueError(f"{name} is one of {list(allowed)}, got {value!r}")
    return str(value)


def check_length(  # noqa: PLR0913 - the model, the item, the choice and the worker memory
    model: Any,  # noqa: ANN401 - an encoder
    samples: numpy.ndarray,
    rate: int,
    layers: str,
    memory_bytes: int | None,
) -> None:
    """Raise a content fault when `samples` is over the longest item `model` takes for `layers` under `memory_bytes`.

    Raises:
        ContentFault: the item is longer than `model.max_samples(layers, memory_bytes)`.
    """
    limit = model.max_samples(layers, memory_bytes)
    if limit is not None and samples.size > limit:
        raise ContentFault(
            f"layers={layers!r} takes at most {limit * NS_PER_S // rate} ns of audio under this worker's memory, got "
            f"{samples.size * NS_PER_S // rate}; split the audio first or give `memory_bytes` the worker's memory"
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
) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"embedding": ..., "layer_embeddings": ...}}` per item, or its typed fault.

    The output layer mean-pooled is an `embedding@1.0` wire form and `layer_embeddings` is `Absent`; any other
    `layers` and `pool` is a `layer-embeddings@1.0` form, which only a `layered` backend gives. Each item is embedded
    alone, so no item is padded to another's length. `who` names the backend in a fault, `rate` is the sampling rate it
    takes and `min_input_ns` the shortest input.

    Raises:
        ValueError: on a backend param, a `layers` or `pool` outside the task's, or a choice a backend that is not
            `layered` does not give; a layered backend's one backend param is `memory_bytes`.
    """
    given = dict(params.get("backend_params") or {})
    known = [MEMORY_PARAM] if layered else []
    if unknown := sorted(set(given) - set(known)):
        raise ValueError(f"unknown backend params {unknown}; known: {known}")
    memory_bytes = given.get(MEMORY_PARAM)
    if memory_bytes is not None and (
        not isinstance(memory_bytes, int) or isinstance(memory_bytes, bool) or memory_bytes < 1
    ):
        raise ValueError(f"{MEMORY_PARAM} is a positive number of bytes, got {memory_bytes!r}")
    choice = (_choice(params, "layers", LAYERS), _choice(params, "pool", POOLS))
    if choice != DEFAULT_CHOICE and not layered:
        raise ValueError(f"{who} gives the output layer mean-pooled only, not layers={choice[0]!r}, pool={choice[1]!r}")
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            samples, clock_id = mono_samples(item, faults, rate, who, min_input_ns)
            if layered:
                check_length(state.model, samples, rate, choice[0], memory_bytes)
            if choice == DEFAULT_CHOICE:
                vector = state.model.embed(samples)
                outputs = {
                    "embedding": {"format": "embedding@1.0", "vector": vector, "space": state.space},
                    "layer_embeddings": NOT_MEASURED,
                }
            else:
                outputs = {
                    "embedding": NOT_MEASURED,
                    "layer_embeddings": layer_wire(state, samples, clock_id, rate, *choice),
                }
            results.append({"outputs": outputs})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
