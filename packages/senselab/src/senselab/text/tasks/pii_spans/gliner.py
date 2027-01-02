"""Worker of backend `gliner` of `text.pii_spans`: NVIDIA's GLiNER PII model, asked the flat HIPAA-18 labels of 1.x.

The model is loaded from the snapshot at the pinned commit in `init["model"]` (or `"stub": True`). It reads at most
`max_len` of its own tokens (words and punctuation marks) of a text and drops the rest, so a longer text is cut into
overlapping windows of that many, and each span is put back at its place in the whole text. `torch` and `gliner`
load when the model is built.
"""

import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from senselab_worker.faults import ContentFault, FaultClass, InfrastructureFault, ResourceFault, classify
from senselab_worker.precision import check_module

from senselab.item_faults import init_model
from senselab.text.tasks.pii_spans.coverage import not_looked_for
from senselab.text.tasks.pii_spans.engine import digit_runs, each_text, joined, located

__all__ = [
    "LABELS",
    "COVERED",
    "LABEL_MAP",
    "MODEL_ID",
    "OVERLAP_TOKENS",
    "THRESHOLD",
    "WORKER_MODULE",
    "Gliner",
    "State",
    "chunks",
    "handle",
    "load",
]

MODEL_ID = "nvidia/gliner-PII"
WORKER_MODULE = "senselab.text.tasks.pii_spans.gliner"
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})

LABELS = [
    "name",
    "address",
    "date",
    "phone_number",
    "fax_number",
    "email",
    "social_security_number",
    "medical_record_number",
    "health_plan_number",
    "account_number",
    "license_number",
    "vehicle_identifier",
    "device_identifier",
    "url",
    "ip_address",
    "biometric_identifier",
    "photographic_image",
    "unique_identifier",
]
"""The flat HIPAA Safe Harbor 18 of 1.x: one label per kind, so labels do not compete with each other."""
LABEL_MAP = {
    "name": "PERSON",
    "address": "LOCATION",
    "date": "DATE_TIME",
    "phone_number": "CONTACT",
    "fax_number": "CONTACT",
    "email": "CONTACT",
    "url": "CONTACT",
    "ip_address": "CONTACT",
    "social_security_number": "ID",
    "medical_record_number": "ID",
    "health_plan_number": "ID",
    "account_number": "ID",
    "license_number": "ID",
    "vehicle_identifier": "ID",
    "device_identifier": "ID",
    "unique_identifier": "ID",
    "biometric_identifier": "OTHER",
    "photographic_image": "OTHER",
}
"""Each label, in the profile's categories: no label gives ORGANIZATION or CONDITION."""
COVERED: frozenset[str] = frozenset(LABEL_MAP.values())
"""The profile categories the labels can mark."""
THRESHOLD = 0.5
"""The score floor of 1.x."""
OVERLAP_TOKENS = 64
"""Tokens shared between consecutive windows: more than the 12 of the longest span the model marks."""


def chunks(
    text: str, tokens: Sequence[tuple[int, int]], window: int, overlap: int = OVERLAP_TOKENS
) -> Iterator[tuple[str, int]]:
    """Yield `(window_text, offset)` of `text`, each offset absolute into `text`.

    `tokens` are the `(start, end)` of the model's tokens in `text`. The windows hold at most `window` tokens,
    consecutive ones sharing `overlap`; a stride of at least one token is enforced.
    """
    stride = max(1, window - overlap)
    for i in range(0, len(tokens), stride):
        held = tokens[i : i + window]
        yield text[held[0][0] : held[-1][1]], held[0][0]
        if i + window >= len(tokens):
            break


def _spans_of(
    entities: Any,  # noqa: ANN401 - a model's answer
    offset: int,
    window_length: int,
    categories: Sequence[str],
) -> list[tuple[int, int, str, float]]:
    """Return the spans of one window's answer, re-based onto the whole text, in `categories` only.

    Raises:
        ContentFault: an answer is not a mapping, holds no usable start, end or score, or a label that was not
            asked for.
    """
    found: list[tuple[int, int, str, float]] = []
    for entity in entities:
        if not isinstance(entity, Mapping):
            raise ContentFault("the model's answer holds an entry that is not a span")
        label = entity.get("label")
        if label not in LABEL_MAP:
            raise ContentFault("the model returned a label that is not one of the labels asked for")
        category = LABEL_MAP[label]
        if category not in categories:
            continue
        start, end, score = entity.get("start"), entity.get("end"), entity.get("score")
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or not 0 <= start < end <= window_length
        ):
            raise ContentFault("the model returned a span outside its window")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or score != score:  # noqa: PLR0124 - NaN
            raise ContentFault("the model returned a span whose score is not a number")
        found.append((offset + start, offset + end, category, min(1.0, max(0.0, float(score)))))
    return found


class Gliner:
    """The GLiNER model, loaded from the snapshot at the model's commit."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str) -> None:
        """Download the snapshot at the model's commit, load the model from that local copy, and check its precision.

        Raises:
            PrecisionMismatch: the model does not run in `dtype`.
        """
        from gliner import GLiNER  # noqa: PLC0415 - loads when the model is built
        from huggingface_hub import snapshot_download  # noqa: PLC0415 - loads when the model is built

        snapshot = snapshot_download(str(model["id"]), revision=str(model["identity"]))
        self.model: Any = GLiNER.from_pretrained(snapshot, map_location=device)  # noqa: ANN401 - a GLiNER wrapper
        self.model.to(device)
        self.model.eval()
        check_module(self.model.model, dtype, str(model["id"]), quantized=False)

    def scan(self, text: str, categories: Sequence[str]) -> list[tuple[int, int, str, float]]:
        """Return the spans of `text`, window by window, at their places in the whole text, sorted by start.

        Overlapping windows re-detect one span: it is kept once, at its highest score.

        Raises:
            ContentFault: an answer cannot be read.
            UserWarning: the model says that it cut a window.
        """
        tokens = [(start, end) for _, start, end in self.model.data_processor.words_splitter(text)]
        best: dict[tuple[int, int, str], float] = {}
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Sentence of length .* has been truncated")
            for window_text, offset in chunks(text, tokens, int(self.model.config.max_len)):
                for start, end, category, score in _spans_of(
                    self.model.predict_entities(window_text, LABELS, threshold=THRESHOLD),
                    offset,
                    len(window_text),
                    categories,
                ):
                    key = (start, end, category)
                    if score > best.get(key, -1.0):
                        best[key] = score
        return sorted((start, end, category, score) for (start, end, category), score in best.items())


class _StubGliner:
    """The fake stack's model: every digit run of the text as one `ID` span."""

    def scan(self, text: str, categories: Sequence[str]) -> list[tuple[int, int, str, float]]:
        return located([(run, "ID", 0.5) for run in digit_runs(text)], text, categories) if "ID" in categories else []


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or the GLiNER model."""

    model: Any  # noqa: ANN401 - a _StubGliner or a Gliner


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"spans": <text-spans@1.0 wire form>}}` per item, or its typed fault.

    `params` holds the task's `profile` and `family` and the (empty) `backend_params`: the labels take no family
    guidance. A text with no word gives no spans, and the model is not asked. An item's note names the categories
    of the profile that are not looked for.

    Raises:
        ValueError: on a backend param (this backend takes none), a category outside the packaged profile's, or a
            profile with no category the labels mark.
    """
    names = [c["name"] for c in params["profile"]["categories"]]
    unsought = not_looked_for(names, COVERED, "gliner")

    def spans_of(text: str, counts: dict[str, int]) -> list[tuple[int, int, str, float]]:
        counts.update(unsought)
        try:
            found = state.model.scan(text, names)
        except ContentFault:
            raise
        except (ValueError, TypeError, KeyError) as exc:  # its message may quote the text or the answer
            raise ContentFault(f"the model's code failed on the text ({type(exc).__name__})") from None
        except Exception as exc:  # noqa: BLE001 - every other message may quote them too
            short = classify(exc) is FaultClass.RESOURCE
            fault, said = (ResourceFault, "ran out of memory or time") if short else (InfrastructureFault, "failed")
            raise fault(f"the model's code {said} on a text ({type(exc).__name__})") from None
        return joined(found, names, counts)

    return each_text(items, params, spans_of, "gliner")


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`, as `text.pii_spans`'s `transformers` worker reads it.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "gliner")
    if model is None:
        return State(_StubGliner())
    return State(Gliner(model, str(init.get("device", "cpu")), str(init["dtype"])))
