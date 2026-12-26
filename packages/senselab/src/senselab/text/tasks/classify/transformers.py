"""Worker of backend `transformers` of `text.classify`: a transformers sequence classifier scoring each token window.

`load` takes the pinned model in `init["model"]` (or `"stub": True` for the stub model); `handle` answers the scores of
the text and of each window as `text-spans@1.0` wire forms, or one typed fault, per item. Each window is scored alone,
so its scores do not depend on the batch. `torch` and `transformers` load when the classifier is built.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy
from senselab_core.kernel.declare import BackendParams
from senselab_core.kernel.results import TextSpans
from senselab_core.kernel.signals import Text
from senselab_core.kernel.wire import wire_form
from senselab_worker.fake import injected, without_fault

from senselab.audio.tasks.classify.common import check_names
from senselab.item_faults import per_item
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

    def logits(self, ids: Sequence[int]) -> numpy.ndarray:
        """Return `STUB_LABELS` finite logits seeded by the digest of `ids`."""
        seed = int.from_bytes(hashlib.sha256(numpy.array(ids, dtype=numpy.int64).tobytes()).digest()[:8], "big")
        return numpy.random.default_rng(seed).standard_normal(STUB_LABELS).astype(numpy.float32)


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


class Classifier:
    """A transformers sequence classifier and its fast tokenizer on one device, scoring one window at a time."""

    def __init__(self, model: Any, tokenizer: Any, device: str) -> None:  # noqa: ANN401 - transformers objects
        """Put `model` on `device` in eval mode, name its labels by id and find how much text it takes.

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
        self.max_tokens = token_limit(model, tokenizer)
        self.body_tokens: int | None = self.max_tokens - tokenizer.num_special_tokens_to_add()

    @classmethod
    def pinned(cls, model: Mapping[str, Any], device: str) -> "Classifier":
        """Return the classifier of the hub model `model` (`id`, `identity` a 40-hex commit) as float32 on `device`.

        Raises:
            ValueError: the checkpoint leaves the head random (`check_head`), or as `__init__`.
        """
        import torch  # noqa: PLC0415 - loads when the classifier is built
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415 - as above

        name, commit = str(model["id"]), str(model["identity"])
        loaded, info = AutoModelForSequenceClassification.from_pretrained(
            name, revision=commit, dtype=torch.float32, output_loading_info=True
        )
        check_head(info, name)
        return cls(loaded, AutoTokenizer.from_pretrained(name, revision=commit), device)

    def windows(self, text: str, overlap: int) -> list[Window]:
        """Return the windows of at most `max_tokens` tokens that cover `text`, each sharing `overlap` with the last."""
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_tokens,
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

    def logits(self, ids: Sequence[int]) -> numpy.ndarray:
        """Return the model's float32 logits over the labels for one window of token `ids`."""
        import torch  # noqa: PLC0415 - loads when the classifier is built

        given = torch.tensor([list(ids)], device=self.device)
        with torch.inference_mode():
            out = self.model(input_ids=given, attention_mask=torch.ones_like(given))
        return out.logits[0].float().cpu().numpy()  # type: ignore[no-any-return]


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
    each = numpy.stack([apply_function(model.logits(w.ids), "softmax") for w in windows]).astype(numpy.float64)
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
    overlap, body = 0 if truncate else task.overlap_tokens, state.model.body_tokens
    if body is not None and overlap >= body:
        raise ValueError(f"overlap_tokens={overlap} must be under the {body} tokens of text the model takes")
    return per_item(
        items,
        injected(params),
        lambda item: _outputs(state.model, series.series_of(item["inputs"]["text"]), overlap, truncate),
    )
