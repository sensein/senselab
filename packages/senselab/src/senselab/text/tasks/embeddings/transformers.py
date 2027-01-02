"""Worker of backend `transformers` of `text.embeddings`: one vector per text from a transformers encoder.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers one
`embedding@1.0` or `embedding-rows@1.0` wire form per item, or one typed fault, per item. Windows of one text are
padded together in one forward pass, and pooling reads the attention mask, so padding takes no part in a mean.
The longest window is the model's `max_seq_length` (`sentence_bert_config.json`) when its repository states one, else
what its position embeddings and tokenizer take. `torch` and `transformers` load when the encoder is built.
"""

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy
from senselab_core.kernel.declare import BackendParams
from senselab_worker.fake import injected, without_fault
from senselab_worker.precision import EXACT, check_module, computing

from senselab.item_faults import NOT_REQUESTED, absent, per_item
from senselab.signal.tasks import series
from senselab.text.tasks.classify.transformers import (
    WINDOWS_PER_PASS,
    Window,
    check_overlap,
    padded,
    token_limit,
    token_windows,
)
from senselab.text.tasks.embeddings.api import TextEmbeddingsParams
from senselab.transformers_classifier import State as ClassifierState
from senselab.transformers_classifier import load_classifier, parameter_bytes

__all__ = ["State", "handle", "load", "state_bytes"]

WORKER_MODULE = "senselab.text.tasks.embeddings.transformers"
MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SENTENCE_SETTINGS = "sentence_bert_config.json"
"""The file of a sentence-transformers repository that holds the model's `max_seq_length`."""
STUB_DIMENSION = 384
BLANK = absent("blank")
"""The output of a text with no characters to read."""


class StubModel:
    """The fake stack's model: one window per text, its hidden states derived from the text."""

    body_tokens: int | None = None

    def windows(self, text: str, overlap: int) -> list[Window]:  # noqa: ARG002 - one window has no overlap
        """Return one window over all of `text`, a token per character."""
        return [Window(0, len(text), tuple(map(ord, text)))]

    def hidden(self, windows: Sequence[Window]) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Return finite `(windows, tokens, STUB_DIMENSION)` states and a mask, seeded by each window.

        Shorter windows are padded with zeros, which the mask marks as padding.
        """
        width = max(len(w.ids) for w in windows)
        states, mask = [], []
        for window in windows:
            seed = int.from_bytes(hashlib.sha256(numpy.array(window.ids, dtype=numpy.int64).tobytes()).digest()[:8])
            held = numpy.random.default_rng(seed).standard_normal((len(window.ids), STUB_DIMENSION))
            states.append(numpy.pad(held, ((0, width - len(held)), (0, 0))))
            mask.append(numpy.concatenate([numpy.ones(len(held), dtype=numpy.int64), numpy.zeros(width - len(held))]))
        return numpy.stack(states).astype(numpy.float32), numpy.stack(mask)


class Encoder:
    """A transformers encoder and its fast tokenizer on one device, embedding the windows of a text."""

    def __init__(
        self,
        model: Any,  # noqa: ANN401 - a transformers object
        tokenizer: Any,  # noqa: ANN401 - as above
        device: str,
        max_seq_length: int | None = None,
    ) -> None:
        """Put `model` on `device` in eval mode; a window holds at most `max_seq_length` tokens when one is given."""
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        limit = token_limit(model, tokenizer)
        self.max_tokens = limit if max_seq_length is None else min(limit, max_seq_length)
        self.body_tokens: int | None = self.max_tokens - tokenizer.num_special_tokens_to_add()

    @classmethod
    def pinned(cls, model: Mapping[str, Any], device: str, dtype: str) -> "Encoder":
        """Return the encoder of the hub model `model` (`id`, `identity` a 40-hex commit) in `dtype` on `device`."""
        import torch  # noqa: PLC0415 - loads when the encoder is built
        from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415 - as above
        from transformers.utils.hub import cached_file  # noqa: PLC0415 - as above

        name, commit = str(model["id"]), str(model["identity"])
        loaded = AutoModel.from_pretrained(name, revision=commit, dtype=getattr(torch, dtype))
        check_module(loaded, dtype, name)
        found = cached_file(name, SENTENCE_SETTINGS, revision=commit, _raise_exceptions_for_missing_entries=False)
        longest = None if found is None else json.loads(Path(found).read_text("utf-8")).get("max_seq_length")
        return cls(loaded, AutoTokenizer.from_pretrained(name, revision=commit), device, longest)

    def windows(self, text: str, overlap: int) -> list[Window]:
        """Return the windows of `text`, as `token_windows`."""
        return token_windows(self.tokenizer, text, self.max_tokens, overlap)

    def hidden(self, windows: Sequence[Window]) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Return the `(windows, tokens, hidden)` states and attention mask of `windows`, padded on the right."""
        import torch  # noqa: PLC0415 - loads when the encoder is built

        given = padded(self.tokenizer, windows, self.device)
        with computing(EXACT), torch.inference_mode():
            states = self.model(input_ids=given["input_ids"], attention_mask=given["attention_mask"]).last_hidden_state
        return states.float().cpu().numpy(), given["attention_mask"].cpu().numpy()


@dataclass(frozen=True)
class State(ClassifierState):
    """A loaded backend: the model (a stub or an `Encoder`), and the space its vectors live in."""

    space: str


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`, as `load_classifier`, with the space of the model's vectors."""
    loaded = load_classifier(init, StubModel, Encoder.pinned)
    model = init.get("model")
    return State(loaded.model, "stub:transformers" if model is None else f"{model['id']}@{model['identity']}")


def state_bytes(state: State) -> int:
    """Return the bytes `state` holds, as `parameter_bytes`."""
    return parameter_bytes(state)


def _unit(vector: numpy.ndarray, normalize: bool) -> numpy.ndarray:
    """Return `vector` divided by its length when `normalize`, else as given; a zero vector stays zero."""
    if not normalize:
        return vector.astype(numpy.float32, copy=False)
    norm = float(numpy.linalg.norm(vector.astype(numpy.float64)))
    return vector.astype(numpy.float32) if norm == 0.0 else (vector / norm).astype(numpy.float32)


def _pooled(states: numpy.ndarray, mask: numpy.ndarray, pool: str) -> numpy.ndarray:
    """Return the `mean` over the real tokens, or the first token (`cls`), of one window's states."""
    if pool == "cls":
        return numpy.asarray(states[0], dtype=numpy.float32)
    weights = mask.astype(numpy.float64)
    pooled: numpy.ndarray = (states.astype(numpy.float64) * weights[:, None]).sum(axis=0) / weights.sum()
    return pooled.astype(numpy.float32)


def _passes(
    model: Any,  # noqa: ANN401 - a StubModel or an Encoder
    windows: Sequence[Window],
) -> Iterator[tuple[numpy.ndarray, numpy.ndarray]]:
    """Yield the `(states, mask)` of `windows`, at most `WINDOWS_PER_PASS` windows to a pass."""
    for start in range(0, len(windows), WINDOWS_PER_PASS):
        yield model.hidden(windows[start : start + WINDOWS_PER_PASS])


def _outputs(state: State, text: Any, params: TextEmbeddingsParams) -> dict[str, Any]:  # noqa: ANN401 - a Text
    """Return the wire forms `embedding` and `tokens` of `text`; a blank text gives `Absent` in both."""
    if not text.content.strip():
        return {"embedding": BLANK, "tokens": BLANK}
    windows = state.model.windows(text.content, params.overlap_tokens or 0)
    if params.long_text == "truncate":
        windows = windows[:1]
    if params.pool == "none":
        rows: list[numpy.ndarray] = []
        for states, mask in _passes(state.model, windows):
            for window_states, window_mask in zip(states, mask, strict=True):
                rows.extend(_unit(row, bool(params.normalize)) for row in window_states[window_mask.astype(bool)])
        vectors = numpy.array(rows, dtype=numpy.float32)
        return {
            "embedding": NOT_REQUESTED,
            "tokens": {
                "format": "embedding-rows@1.0",
                "vectors": vectors,
                "missing": (None,) * len(rows),
                "space": state.space,
            },
        }
    combined: numpy.ndarray | None = None
    weight = 0.0
    for states, mask in _passes(state.model, windows):
        for window_states, window_mask in zip(states, mask, strict=True):
            pooled = _pooled(window_states, window_mask, params.pool).astype(numpy.float64)
            take = float(window_mask.sum())
            combined = pooled * take if combined is None else combined + pooled * take
            weight += take
    assert combined is not None
    vector = _unit((combined / weight).astype(numpy.float32), bool(params.normalize))
    return {
        "embedding": {"format": "embedding@1.0", "vector": vector, "space": state.space},
        "tokens": NOT_REQUESTED,
    }


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"embedding": ..., "tokens": ...}}` per item, or its typed fault.

    `params` holds the task's `pool`, `normalize`, `long_text` and `overlap_tokens` and the (empty) `backend_params`.

    Raises:
        ValueError: on an unknown or invalid param, or an overlap that leaves a window of the model no new token.
    """
    task = TextEmbeddingsParams.model_validate(
        {k: v for k, v in without_fault(params).items() if k != "backend_params"}
    )
    BackendParams.model_validate(params.get("backend_params", {}))
    check_overlap(task.overlap_tokens or 0, state.model.body_tokens)
    return per_item(
        items,
        injected(params),
        lambda item: _outputs(state, series.series_of(item["inputs"]["text"]), task),
    )
