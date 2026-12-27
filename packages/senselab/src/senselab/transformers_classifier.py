"""What the workers of transformers classifiers share: the loaded state, the check of the head and its activation.

Imports are stdlib, numpy and `senselab.item_faults`.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy

from senselab.item_faults import init_model

INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})

HEAD_PREFIXES = ("classifier.", "head.", "score.", "out_proj.", "projector.")
"""The weight names of a classification head; one the checkpoint did not fill leaves it random."""
Function = Literal["softmax", "sigmoid", "none"]


def apply_function(logits: numpy.ndarray, name: Function) -> numpy.ndarray:
    """Return the scores of `logits` under `name`: `softmax` over the labels, `sigmoid` each, or `none` as given."""
    scores: numpy.ndarray = logits
    if name == "softmax":
        shifted = numpy.exp(logits - logits.max())
        scores = shifted / shifted.sum()
    elif name == "sigmoid":
        scores = 1.0 / (1.0 + numpy.exp(-logits))
    return scores


def check_head(loading_info: Mapping[str, Any], who: str) -> None:
    """Check the checkpoint filled the classification head of `who`.

    Raises:
        ValueError: a head weight was missing from the checkpoint or of another shape, so the head is random.
    """
    missing = [k for k in loading_info.get("missing_keys", ()) if k.startswith(HEAD_PREFIXES)]
    names = (k[0] if isinstance(k, tuple) else k for k in loading_info.get("mismatched_keys", ()))
    wrong = [k for k in names if k.startswith(HEAD_PREFIXES)]
    if missing or wrong:
        raise ValueError(
            f"the checkpoint of {who} leaves its head random: missing {sorted(missing)}, shaped {sorted(wrong)}"
        )


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or a classifier."""

    model: Any  # noqa: ANN401 - a worker's stub model or its classifier


def load_classifier(
    init: Mapping[str, Any], stub: Callable[[], object], pinned: Callable[[Mapping[str, Any], str, str], object]
) -> State:
    """Return the state of `init`: `pinned(model, device, dtype)` of its hub model, or `stub()` under `"stub": True`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), `device` and `dtype`, or
    `"stub": True`; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, INIT_KEYS, "transformers")
    return State(stub() if model is None else pinned(model, str(init.get("device", "cpu")), str(init["dtype"])))


def parameter_bytes(state: State) -> int:
    """Return the bytes of the loaded model's parameters, 0 for the stub."""
    model = getattr(state.model, "model", None)
    return 0 if model is None else int(sum(p.numel() * p.element_size() for p in model.parameters()))
