"""Worker of backend `presidio` of `text.pii_spans`: Microsoft Presidio's analyzer over spaCy's large English pipeline.

`load` takes `{"stub": True}` or the release wheel of `en_core_web_lg` in `init["model"]`. The analyzer has the
recognizers of Presidio's packaged configuration and is asked the entity types of 1.x at its score floor. A text is
read in overlapping windows, and each span is put back at its place in the whole text. The pipeline is loaded by
`senselab.spacy_pipelines` and handed to Presidio, which therefore downloads none; `tldextract`, which its e-mail
recognizer asks, reads only the suffix list in its own package. `presidio_analyzer`, `spacy` and `tldextract` load when
the model is built.
"""

import logging
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from senselab_worker.faults import ContentFault

from senselab.spacy_pipelines import load_pipeline
from senselab.text.tasks.pii_spans.scanning import Scanner, StubScanner, scanned
from senselab.url_weights import url_weights

__all__ = [
    "COVERED",
    "ENTITY_MAP",
    "MODEL_ID",
    "OVERLAP_CHARACTERS",
    "THRESHOLD",
    "WINDOW_CHARACTERS",
    "WORKER_MODULE",
    "Presidio",
    "State",
    "handle",
    "load",
    "windows",
]

MODEL_ID = (
    "https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl"
)
"""The release wheel of the pipeline, a file at a URL."""
PIPELINE_FOLDER = "en_core_web_lg/en_core_web_lg-3.8.0"
"""The folder of the pipeline inside the wheel."""
WORKER_MODULE = "senselab.text.tasks.pii_spans.presidio"
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})

ENTITY_MAP = {
    "PERSON": "PERSON",
    "LOCATION": "LOCATION",
    "DATE_TIME": "DATE_TIME",
    "EMAIL_ADDRESS": "CONTACT",
    "PHONE_NUMBER": "CONTACT",
    "IP_ADDRESS": "CONTACT",
    "US_SSN": "ID",
    "CREDIT_CARD": "ID",
    "MEDICAL_LICENSE": "ID",
    "US_DRIVER_LICENSE": "ID",
    "US_BANK_NUMBER": "ID",
    "US_PASSPORT": "ID",
    "IBAN_CODE": "ID",
    "CRYPTO": "ID",
    "NRP": "OTHER",
}
"""Each entity type of 1.x, in the profile's categories: none gives ORGANIZATION or CONDITION."""
COVERED: frozenset[str] = frozenset(ENTITY_MAP.values())
"""The profile categories the entity types can mark."""
THRESHOLD = 0.4
"""The score floor of 1.x."""
WINDOW_CHARACTERS = 100_000
"""The most characters the analyzer is given at once."""
OVERLAP_CHARACTERS = 1_000
"""Characters, at least, shared between consecutive windows."""
_QUIET = ("presidio-analyzer", "decision_process", "tldextract")
"""Loggers that are silenced, so that none prints a text."""


def windows(text: str, size: int = WINDOW_CHARACTERS, overlap: int = OVERLAP_CHARACTERS) -> Iterator[tuple[str, int]]:
    """Yield `(window_text, offset)` of `text`, each offset absolute into `text`.

    A window holds at most `size` characters, and consecutive ones share at least `overlap`, which is under half of
    `size`. A window is cut at a space or line break where one allows it.
    """
    start = 0
    while start + size < len(text):
        end = start + size
        cut = max(text.rfind(mark, start + 2 * overlap, end) for mark in " \n")
        end = cut if cut >= 0 else end
        yield text[start:end], start
        back = max(text.rfind(mark, start + 1, end - overlap) for mark in " \n")
        start = back + 1 if back >= 0 else end - overlap
    yield text[start:], start


class Presidio:
    """Presidio's analyzer with the pipeline of the pinned wheel."""

    def __init__(self, model: Mapping[str, Any], dtype: str) -> None:
        """Load the wheel `model["id"]` of sha256 `model["identity"]` and build the analyzer over it.

        Raises:
            ValueError: the URL serves another content.
            PrecisionMismatch: a weight of the pipeline is not `dtype`.
        """
        import tldextract  # noqa: PLC0415 - loads when the model is built
        from presidio_analyzer import AnalyzerEngine  # noqa: PLC0415 - as above
        from presidio_analyzer.nlp_engine import (  # noqa: PLC0415 - as above
            NerModelConfiguration,
            NlpEngineProvider,
            SpacyNlpEngine,
        )

        for name in _QUIET:
            logging.getLogger(name).setLevel(logging.CRITICAL + 1)
        # no suffix list URL and no cache: the list inside the package is read
        tldextract.tldextract.TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
        configured = NlpEngineProvider().nlp_configuration["ner_model_configuration"]
        engine = SpacyNlpEngine(
            models=[{"lang_code": "en", "model_name": PIPELINE_FOLDER}],
            ner_model_configuration=NerModelConfiguration.from_dict(configured),
        )
        # set, so that the engine is loaded already and never asks spaCy for a model
        engine.nlp = {"en": load_pipeline(model, PIPELINE_FOLDER, dtype)}
        self.analyzer: Any = AnalyzerEngine(nlp_engine=engine, supported_languages=["en"])  # noqa: ANN401

    def scan(self, text: str, categories: Sequence[str]) -> list[tuple[int, int, str, float]]:
        """Return the spans of `text`, window by window, at their places in the whole text, sorted by start.

        Overlapping windows re-detect one span: it is kept once, at its highest score.

        Raises:
            ContentFault: a span is of an entity type that was not asked for, or lies outside its window.
        """
        best: dict[tuple[int, int, str], float] = {}
        for window_text, offset in windows(text):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # a warning may quote the text
                results = self.analyzer.analyze(
                    text=window_text,
                    language="en",
                    entities=list(ENTITY_MAP),
                    score_threshold=THRESHOLD,
                )
            for result in results:
                category = ENTITY_MAP.get(result.entity_type)
                if category is None:
                    raise ContentFault("the analyzer returned an entity type that was not asked for")
                if not 0 <= result.start < result.end <= len(window_text):
                    raise ContentFault("the analyzer returned a span outside its window")
                if category not in categories:
                    continue
                key = (offset + result.start, offset + result.end, category)
                best[key] = max(best.get(key, 0.0), min(1.0, float(result.score)))
        return sorted((start, end, category, score) for (start, end, category), score in best.items())


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or Presidio's analyzer."""

    model: Scanner


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"spans": <text-spans@1.0 wire form>}}` per item, or its typed fault.

    See `scanning.scanned`: the entity types take no family guidance.
    """
    return scanned(items, params, state.model, COVERED, "presidio")


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model`, a file at a URL pinned by its sha256, and `dtype`, or `"stub": True` for the stub; it may
    hold `array_dir` and `device`.

    Raises:
        ValueError: on an unknown key, a model that is not a URL pinned by its sha256, one without its `dtype`, or
            both `stub` and `model`.
    """
    if unknown := sorted(init.keys() - _INIT_KEYS):
        raise ValueError(f"presidio init takes only {sorted(_INIT_KEYS)}, got {unknown}")
    if init.get("stub") and init.get("model") is None:
        return State(StubScanner())
    return State(Presidio(url_weights(init, "presidio"), str(init["dtype"])))
