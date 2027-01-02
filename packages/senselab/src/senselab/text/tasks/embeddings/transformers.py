"""Worker of backend `transformers` of `text.embeddings`: one vector per text from a transformers encoder.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers one
`embedding@1.0` or `embedding-rows@1.0` wire form per item, or one typed fault, per item. Windows of one text are
padded together in one forward pass, and pooling reads the attention mask, so padding takes no part in a mean.
The longest window is the model's `max_seq_length` (`sentence_bert_config.json`) when its repository states one, else
what its position embeddings and tokenizer take. A pass takes the windows that `text/data/embeddings.yaml` allows, so
a model with long windows takes one at a time. A `pool` or `normalize` that is not given is the model's own, read from
its `modules.json` and pooling `config.json` at the pinned commit. `torch` and `transformers` load when the encoder is
built.
"""

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy
from senselab_core.kernel.declare import BackendParams
from senselab_core.runtime.config import load_yaml
from senselab_worker.fake import injected, without_fault
from senselab_worker.precision import check_module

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
GRANITE_MODEL = "ibm-granite/granite-embedding-small-english-r2"
MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QWEN_MODEL = "Qwen/Qwen3-Embedding-0.6B"
GEMMA_MODEL = "google/embeddinggemma-2"
HARRIER_MODEL = "microsoft/harrier-oss-v1-270m"
SETTINGS = "text/data/embeddings.yaml"
"""The packaged settings' path under `senselab`, as the backend's `data_sources` names it."""
_SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(SETTINGS), SETTINGS)
TOKENS_PER_PASS: int = _SETTINGS["tokens_per_pass"]
"""The tokens of the windows of one text that a forward pass takes, never fewer than one window."""
LONGEST_WINDOW: dict[str, int] = _SETTINGS["longest_window"]
"""The longest window of each model whose card states less than its repository's files do."""
SENTENCE_SETTINGS = "sentence_bert_config.json"
"""The file of a sentence-transformers repository that holds the model's `max_seq_length`."""
SENTENCE_MODULES = "modules.json"
"""The file of a sentence-transformers repository that lists the model's modules."""
POOLINGS = {"mean_tokens": "mean", "cls_token": "cls", "lasttoken": "last", "mean": "mean", "cls": "cls"}
"""The pooling modes of a pooling module that this tool has, as a flag or a name, and the `pool` each is."""
STUB_DIMENSION = 384
BLANK = absent("too-short")
"""The output of a text with no characters to read."""


def own_settings(stated: Callable[[str], Any]) -> tuple[str | None, bool | None]:
    """Return the `pool` and `normalize` of a text vector that a repository states, None for what it does not.

    `stated(filename)` is the parsed JSON of a file of the repository, or None when it has no such file. A repository
    with a module other than its transformer, pooling and normalization states neither.
    """
    modules = stated(SENTENCE_MODULES)
    if modules is None:
        return None, None
    paths = {str(m["type"]).rsplit(".", 1)[-1]: str(m.get("path", "")) for m in modules}
    if "Pooling" not in paths or set(paths) - {"Transformer", "Pooling", "Normalize"}:
        return None, None
    config = stated(f"{paths['Pooling']}/config.json") or {}
    mode = config.get("pooling_mode")
    if mode is None:
        on = [k.removeprefix("pooling_mode_") for k, value in config.items() if k.startswith("pooling_mode_") and value]
        mode = on[0] if len(on) == 1 else None
    return POOLINGS.get(str(mode)), "Normalize" in paths


def windows_of_a_pass(window_tokens: int, tokens: int = TOKENS_PER_PASS) -> int:
    """Return how many windows of `window_tokens` a pass of `tokens` takes: at least one, at most `WINDOWS_PER_PASS`."""
    return max(1, min(WINDOWS_PER_PASS, tokens // window_tokens))


class StubModel:
    """The fake stack's model: one window per text, its hidden states derived from the text."""

    body_tokens: int | None = None
    windows_per_pass: int = WINDOWS_PER_PASS
    own_pool: str | None = "mean"
    own_normalize: bool | None = True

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
        own: tuple[str | None, bool | None] = (None, None),
    ) -> None:
        """Put `model` on `device` in eval mode; a window holds at most `max_seq_length` tokens when one is given.

        `own` is the `pool` and `normalize` the model's repository states, as `own_settings` reads them.
        """
        self.own_pool, self.own_normalize = own
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        limit = token_limit(model, tokenizer)
        text_config = model.config.get_text_config()
        if hasattr(text_config, "use_cache"):
            text_config.use_cache = False
        positions = getattr(text_config, "max_position_embeddings", None)
        if positions is not None:
            limit = min(limit, int(positions))
        self.max_tokens = limit if max_seq_length is None else min(limit, max_seq_length)
        self.body_tokens: int | None = self.max_tokens - tokenizer.num_special_tokens_to_add()
        self.windows_per_pass = windows_of_a_pass(self.max_tokens)

    @classmethod
    def pinned(cls, model: Mapping[str, Any], device: str, dtype: str) -> "Encoder":
        """Return the encoder of the hub model `model` (`id`, `identity` a 40-hex commit) in `dtype` on `device`."""
        import torch  # noqa: PLC0415 - loads when the encoder is built
        from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415 - as above
        from transformers.utils.hub import cached_file  # noqa: PLC0415 - as above

        name, commit = str(model["id"]), str(model["identity"])
        loaded = AutoModel.from_pretrained(name, revision=commit, dtype=getattr(torch, dtype))
        check_module(loaded, dtype, name)

        def stated(filename: str) -> Any:  # noqa: ANN401 - parsed JSON
            found = cached_file(name, filename, revision=commit, _raise_exceptions_for_missing_entries=False)
            return None if found is None else json.loads(Path(found).read_text("utf-8"))

        longest = LONGEST_WINDOW.get(name, (stated(SENTENCE_SETTINGS) or {}).get("max_seq_length"))
        tokenizer = AutoTokenizer.from_pretrained(name, revision=commit)
        return cls(loaded, tokenizer, device, longest, own_settings(stated))

    def windows(self, text: str, overlap: int) -> list[Window]:
        """Return the windows of `text`, as `token_windows`."""
        return token_windows(self.tokenizer, text, self.max_tokens, overlap)

    def hidden(self, windows: Sequence[Window]) -> tuple[numpy.ndarray, numpy.ndarray]:
        """Return the `(windows, tokens, hidden)` states and attention mask of `windows`, padded on the right."""
        import torch  # noqa: PLC0415 - loads when the encoder is built

        given = padded(self.tokenizer, windows, self.device)
        with torch.inference_mode():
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
    """Return the `mean` over the real tokens, the first (`cls`) or the `last` real token of one window's states."""
    if pool != "mean":
        return numpy.asarray(states[0 if pool == "cls" else int(mask.sum()) - 1], dtype=numpy.float32)
    weights = mask.astype(numpy.float64)
    pooled: numpy.ndarray = (states.astype(numpy.float64) * weights[:, None]).sum(axis=0) / weights.sum()
    return pooled.astype(numpy.float32)


def _passes(
    model: Any,  # noqa: ANN401 - a StubModel or an Encoder
    windows: Sequence[Window],
) -> Iterator[tuple[numpy.ndarray, numpy.ndarray]]:
    """Yield the `(states, mask)` of `windows`, at most `model.windows_per_pass` windows to a pass."""
    for start in range(0, len(windows), model.windows_per_pass):
        yield model.hidden(windows[start : start + model.windows_per_pass])


def _outputs(state: State, text: Any, params: TextEmbeddingsParams) -> dict[str, Any]:  # noqa: ANN401 - a Text
    """Return the wire forms `embedding` and `tokens` of `text`; a blank text gives `Absent` in both."""
    if not text.content.strip():
        return {"embedding": BLANK, "tokens": BLANK}
    windows = state.model.windows((params.instruction or "") + text.content, params.overlap_tokens or 0)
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
    assert params.pool is not None  # `_resolved` has set it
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


def _resolved(state: State, params: TextEmbeddingsParams) -> TextEmbeddingsParams:
    """Return `params` with `pool` and `normalize` set, each the model's own when it was not given.

    Raises:
        ValueError: one was not given and the model states none this tool has.
    """
    pool = params.pool or state.model.own_pool
    if pool is None:
        raise ValueError(f"{state.space} states no pooling of text.embeddings: give `pool` (mean, cls, last or none)")
    normalize = params.normalize
    if normalize is None:
        normalize = False if pool == "none" else state.model.own_normalize
    if normalize is None:
        raise ValueError(f"{state.space} does not state whether its vectors are normalized: give `normalize`")
    return params.model_copy(update={"pool": pool, "normalize": normalize})


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"embedding": ..., "tokens": ...}}` per item, or its typed fault.

    `params` holds the task's `pool`, `normalize`, `instruction`, `long_text` and `overlap_tokens` and the (empty)
    `backend_params`.

    Raises:
        ValueError: on an unknown or invalid param, an overlap that leaves a window of the model no new token, or a
            `pool` or `normalize` that is not given and that the model does not state.
    """
    task = TextEmbeddingsParams.model_validate(
        {k: v for k, v in without_fault(params).items() if k != "backend_params"}
    )
    BackendParams.model_validate(params.get("backend_params", {}))
    check_overlap(task.overlap_tokens or 0, state.model.body_tokens)
    task = _resolved(state, task)
    return per_item(
        items,
        injected(params),
        lambda item: _outputs(state, series.series_of(item["inputs"]["text"]), task),
    )
