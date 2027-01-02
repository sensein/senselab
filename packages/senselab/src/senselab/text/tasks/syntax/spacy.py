"""Worker of backend `spacy` of `text.syntax`: spaCy's small English pipeline, then the measures.

`spacy` is imported only where the model is built, in `SpacyParser`. The model is the release wheel of
`en_core_web_sm`, a file at a URL pinned by its sha256; its pipeline folder is unpacked and loaded, and nothing is
installed or downloaded by spaCy. `load` takes `{"stub": True}` for the stub parser.
"""

import tempfile
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from senselab_worker.faults import ContentFault
from senselab_worker.precision import check_precision

from senselab.text.tasks.syntax.common import State, StubParser, answer
from senselab.text.tasks.syntax.measures import ParsedToken
from senselab.url_files import staged
from senselab.url_weights import url_weights

WORKER_MODULE = "senselab.text.tasks.syntax.spacy"
MODEL_ID: Final = (
    "https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
)
PIPELINE_FOLDER: Final = "en_core_web_sm/en_core_web_sm-3.8.0"
"""The folder of the pipeline inside the wheel."""
UNUSED_COMPONENTS: Final = ("ner", "lemmatizer", "senter")
"""Components the measures do not read; the sentences are the dependency parser's."""
MAX_CHARACTERS: Final = 1_000_000
"""The longest text parsed, spaCy's own limit; a longer one is a fault of its item, never cut."""
UD_LABELS: Final = {
    "ROOT": "root",
    "relcl": "acl:relcl",
    "nsubjpass": "nsubj:pass",
    "csubjpass": "csubj:pass",
}
"""spaCy's dependency labels that the measures read under another Universal Dependencies name."""
_SUBJECTS = ("nsubj", "csubj", "expl")
"""Labels, up to `:`, whose head has a subject; spaCy's `there is` has only the expletive."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})


def ud_label(label: str, upos: str) -> str:
    """Return the Universal Dependencies relation of spaCy's `label` on a word tagged `upos`.

    `pcomp`, the complement of a preposition, is `advcl` when it is a verb, as in `by singing loudly`.
    """
    if label == "pcomp" and upos in ("VERB", "AUX"):
        return "advcl"
    return UD_LABELS.get(label, label)


def check_length(text: str) -> None:
    """Refuse a text longer than `MAX_CHARACTERS`.

    Raises:
        ContentFault: it is longer.
    """
    if len(text) > MAX_CHARACTERS:
        raise ContentFault(
            f"the text has {len(text)} characters, and spaCy parses at most {MAX_CHARACTERS}; give shorter texts"
        )


class SpacyStub(StubParser):
    """The stub parser, with the length limit of the model's."""

    def parse(self, text: str) -> list[ParsedToken]:
        """Return the stub's tokens of `text`, refusing one over the limit."""
        check_length(text)
        return super().parse(text)


class SpacyParser:
    """spaCy's pipeline from the pinned wheel."""

    def __init__(self, model: Mapping[str, Any], dtype: str) -> None:
        """Fetch the wheel `model["id"]` of sha256 `model["identity"]`, unpack its pipeline and load it.

        Raises:
            ValueError: the URL serves another content.
            PrecisionMismatch: a weight of the pipeline is not `dtype`.
        """
        import spacy  # noqa: PLC0415 - loads when the model is built

        wheel = staged(str(model["id"]), str(model["identity"]))
        with tempfile.TemporaryDirectory(prefix="senselab-spacy-") as directory:
            with zipfile.ZipFile(wheel) as archive:
                members = [name for name in archive.namelist() if name.startswith(f"{PIPELINE_FOLDER}/")]
                archive.extractall(directory, members)
            self._nlp = spacy.load(Path(directory) / PIPELINE_FOLDER, exclude=list(UNUSED_COMPONENTS))
        self._nlp.max_length = MAX_CHARACTERS
        kinds = {
            str(node.get_param(name).dtype)
            for _, component in self._nlp.pipeline
            if hasattr(component, "model") and hasattr(component.model, "walk")
            for node in component.model.walk()
            for name in node.param_names
            if node.has_param(name)
        }
        check_precision(kinds, dtype, str(model["id"]))

    def parse(self, text: str) -> list[ParsedToken]:
        """Return the tokens of spaCy's parse of `text` but whitespace, with their sentence; none for a blank text."""
        check_length(text)
        if not text.strip():
            return []
        document = self._nlp(text)
        labels = [ud_label(t.dep_, t.pos_) for t in document]
        subjects = {t.head.i for t in document if labels[t.i].split(":")[0] in _SUBJECTS}
        return [
            ParsedToken(t.text, t.pos_, labels[t.i], index, t.i in subjects)
            for index, sentence in enumerate(document.sents)
            for t in sentence
            if not t.is_space
        ]


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model`, a file at a URL pinned by its sha256, and `dtype`, or `"stub": True` for the stub parser; it
    may hold `array_dir` and `device`.

    Raises:
        ValueError: on an unknown key, a model that is not a URL pinned by its sha256, one without its `dtype`, or
            both `stub` and `model`.
    """
    if unknown := sorted(init.keys() - _INIT_KEYS):
        raise ValueError(f"spacy init takes only {sorted(_INIT_KEYS)}, got {unknown}")
    if init.get("stub") and init.get("model") is None:
        return State(SpacyStub())
    return State(SpacyParser(url_weights(init, "spacy"), str(init["dtype"])))


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"measures"}}` per item, or its error; see `common.answer`."""
    return answer("spacy", state, items, params)
