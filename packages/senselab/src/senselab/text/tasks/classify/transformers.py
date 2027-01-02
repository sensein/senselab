"""Worker of backend `transformers` of `text.classify`: a transformers sequence classifier scoring each token window.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers the scores of
the text and of each window as `text-spans@1.0` wire forms, or one typed fault, per item. The windows of one text share
forward passes, and texts never do, so a text's scores do not depend on the batch. `torch` and `transformers` load when
the classifier is built.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from importlib import resources
from typing import Any

import numpy
from senselab_core.kernel.declare import BackendParams
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import Text
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.config import load_yaml
from senselab_worker.fake import injected, without_fault
from senselab_worker.precision import check_module

from senselab.item_faults import per_item
from senselab.label_names import check_names
from senselab.signal.tasks import series
from senselab.text.tasks.classify.api import TextClassifyParams
from senselab.transformers_classifier import State, apply_function, check_head, load_classifier, parameter_bytes

__all__ = ["State", "handle", "load", "state_bytes"]

WORKER_MODULE = "senselab.text.tasks.classify.transformers"
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
MULTI_LABEL = "multi_label_classification"
"""The `problem_type` of a transformers config whose labels do not exclude each other."""
STUB_LABELS = 3
SETTINGS_FILE = "text/data/classify.yaml"
"""The packaged settings' path under `senselab`, as the backend's `data_sources` names it."""
_SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(SETTINGS_FILE), SETTINGS_FILE)
WINDOWS_PER_PASS: int = _SETTINGS["windows_per_pass"]
"""The most windows of one text scored in one forward pass."""


@dataclass(frozen=True)
class Window:
    """The characters `[start, end)` of a text and the token `ids` a model reads for them, special tokens included."""

    start: int
    end: int
    ids: tuple[int, ...]


class StubModel:
    """The fake stack's model: one window per text, its logits derived from the text."""

    names = tuple(f"stub_{i}" for i in range(STUB_LABELS))
    body_tokens: int | None = None

    def windows(self, text: str, overlap: int) -> list[Window]:  # noqa: ARG002 - one window has no overlap
        """Return one window over all of `text`, a token per character."""
        return [Window(0, len(text), tuple(map(ord, text)))]

    def logits(self, windows: Sequence[Window]) -> numpy.ndarray:
        """Return `(windows, STUB_LABELS)` finite logits, each row seeded by the digest of its window's tokens."""
        digests = [hashlib.sha256(numpy.array(w.ids, dtype=numpy.int64).tobytes()).digest() for w in windows]
        rows = [numpy.random.default_rng(int.from_bytes(d[:8], "big")).standard_normal(STUB_LABELS) for d in digests]
        return numpy.stack(rows).astype(numpy.float32)


def token_limit(model: Any, tokenizer: Any) -> int:  # noqa: ANN401 - transformers objects
    """Return the most tokens `model` reads at once: its position embeddings', or `tokenizer`'s when that is smaller.

    A table with a padding index holds tokens from the position after it.
    """
    limit = int(tokenizer.model_max_length)
    table = getattr(getattr(model.base_model, "embeddings", None), "position_embeddings", None)
    if table is None:
        return limit
    reserved = 0 if table.padding_idx is None else table.padding_idx + 1
    return min(limit, int(table.num_embeddings) - reserved)


def token_windows(tokenizer: Any, text: str, max_tokens: int, overlap: int) -> list[Window]:  # noqa: ANN401
    """Return the windows of at most `max_tokens` tokens that cover `text`, each sharing `overlap` with the last.

    `tokenizer` is a fast tokenizer of transformers.
    """
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_tokens,
        stride=overlap,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )
    found = []
    for i, ids in enumerate(encoded["input_ids"]):
        pairs = zip(encoded["offset_mapping"][i], encoded.sequence_ids(i), strict=True)
        own = [offsets for offsets, sequence in pairs if sequence is not None]
        if own:
            found.append(Window(own[0][0], own[-1][1], tuple(ids)))
    if found:
        found[0] = replace(found[0], start=0)
        found[-1] = replace(found[-1], end=len(text))
    return found


def padded(tokenizer: Any, windows: Sequence[Window], device: str) -> Any:  # noqa: ANN401 - transformers objects
    """Return the ids and attention mask of `windows` on `device`, the shorter ones padded on the right."""
    ids = {"input_ids": [list(w.ids) for w in windows]}
    return tokenizer.pad(ids, padding_side="right", return_tensors="pt").to(device)


def check_overlap(overlap: int, body_tokens: int | None) -> None:
    """Check windows of `body_tokens` tokens of text that share `overlap` still advance; None holds any text.

    Raises:
        ValueError: the overlap leaves a window no new token.
    """
    if body_tokens is not None and overlap >= body_tokens:
        raise ValueError(f"overlap_tokens={overlap} must be under the {body_tokens} tokens of text the model takes")


class Classifier:
    """A transformers sequence classifier and its fast tokenizer on one device, scoring the windows of a text."""

    def __init__(
        self,
        model: Any,  # noqa: ANN401 - a transformers object
        tokenizer: Any,  # noqa: ANN401 - as above
        device: str,
        windows_per_pass: int = WINDOWS_PER_PASS,
    ) -> None:
        """Put `model` on `device` in eval mode, name its labels by id and find how much text it takes.

        A forward pass takes at most `windows_per_pass` windows.

        Raises:
            ValueError: two labels share a name, or the model's labels do not exclude each other.
        """
        if model.config.problem_type == MULTI_LABEL:
            raise ValueError(f"the classifier is a {MULTI_LABEL} model; text.classify gives a distribution over labels")
        id2label = model.config.id2label
        self.names = check_names([id2label[i] for i in sorted(id2label, key=int)], "the classifier")
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        self.windows_per_pass = windows_per_pass
        self.max_tokens = token_limit(model, tokenizer)
        self.body_tokens: int | None = self.max_tokens - tokenizer.num_special_tokens_to_add()

    @classmethod
    def pinned(cls, model: Mapping[str, Any], device: str, dtype: str) -> "Classifier":
        """Return the classifier of the hub model `model` (`id`, `identity` a 40-hex commit) in `dtype` on `device`.

        Raises:
            ValueError: the checkpoint leaves the head random (`check_head`), or as `__init__`.
        """
        import torch  # noqa: PLC0415 - loads when the classifier is built
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415 - as above

        name, commit = str(model["id"]), str(model["identity"])
        loaded, info = AutoModelForSequenceClassification.from_pretrained(
            name, revision=commit, dtype=getattr(torch, dtype), output_loading_info=True
        )
        check_head(info, name)
        check_module(loaded, dtype, name)
        return cls(loaded, AutoTokenizer.from_pretrained(name, revision=commit), device)

    def windows(self, text: str, overlap: int) -> list[Window]:
        """Return the windows of `text`, as `token_windows`."""
        return token_windows(self.tokenizer, text, self.max_tokens, overlap)

    def logits(self, windows: Sequence[Window]) -> numpy.ndarray:
        """Return the model's `(windows, labels)` float32 logits, at most `windows_per_pass` windows to a pass."""
        size = self.windows_per_pass
        return numpy.concatenate([self._pass(windows[i : i + size]) for i in range(0, len(windows), size)])

    def _pass(self, windows: Sequence[Window]) -> numpy.ndarray:
        """Return the logits of `windows` from one forward pass, the shorter ones padded and masked."""
        import torch  # noqa: PLC0415 - loads when the classifier is built

        given = padded(self.tokenizer, windows, self.device)
        with torch.inference_mode():
            out = self.model(input_ids=given["input_ids"], attention_mask=given["attention_mask"])
        return out.logits.float().cpu().numpy()  # type: ignore[no-any-return]


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`, as `load_classifier`."""
    return load_classifier(init, StubModel, Classifier.pinned)


def state_bytes(state: State) -> int:
    """Return the bytes `state` holds, as `parameter_bytes`."""
    return parameter_bytes(state)


def _spans(text: Text, windows: Sequence[Window], names: Sequence[str], scores: numpy.ndarray) -> dict[str, Any]:
    """Return the wire form of a row per window and label over `text`; `scores` is `(windows, labels)`."""
    return wire_form(
        TextSpans.over(
            text,
            start=numpy.repeat(numpy.array([w.start for w in windows], dtype=numpy.int64), len(names)),
            end=numpy.repeat(numpy.array([w.end for w in windows], dtype=numpy.int64), len(names)),
            label=numpy.tile(numpy.array(names), len(windows)),
            score=scores.reshape(-1),
        )
    )


def _outputs(model: Any, text: Text, overlap: int, truncate: bool) -> dict[str, Any]:  # noqa: ANN401
    """Return the wire forms `scores` and `windows` of `text`; a blank text has no rows."""
    windows = model.windows(text.content, overlap) if text.content.strip() else []
    windows = windows[:1] if truncate else windows
    if not windows:
        none = numpy.empty((0, len(model.names)))
        return {port: _spans(text, [], model.names, none) for port in ("scores", "windows")}
    each = numpy.stack([apply_function(row, "softmax") for row in model.logits(windows)]).astype(numpy.float64)
    mean = numpy.average(each, axis=0, weights=[len(w.ids) for w in windows])
    return {
        "scores": _spans(text, [Window(0, windows[-1].end, ())], model.names, mean),
        "windows": _spans(text, windows, model.names, each),
    }


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"scores": ..., "windows": ...}}` (`text-spans@1.0`) per item, or its typed fault.

    `params` holds the task's `long_text` and `overlap_tokens` and the (empty) `backend_params`.

    Raises:
        ValueError: on an unknown or invalid param, or an overlap that leaves a window of the model no new token.
    """
    task = TextClassifyParams.model_validate({k: v for k, v in without_fault(params).items() if k != "backend_params"})
    BackendParams.model_validate(params.get("backend_params", {}))
    truncate = task.long_text == "truncate"
    overlap = task.overlap_tokens or 0
    check_overlap(overlap, state.model.body_tokens)
    return per_item(
        items,
        injected(params),
        lambda item: _outputs(state.model, series.series_of(item["inputs"]["text"]), overlap, truncate),
    )
