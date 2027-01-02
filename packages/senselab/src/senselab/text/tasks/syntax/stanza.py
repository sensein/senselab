"""Worker of backend `stanza` of `text.syntax`: Stanza's English parser, then the measures.

`stanza` is imported only where the model is built, in `StanzaParser`. The model is the files `FILES` of the pinned
commit of the catalogue's repository; Stanza downloads nothing. `load` takes `{"stub": True}` for the stub parser.
"""

import json
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.precision import check_module

from senselab.item_faults import init_model, per_item
from senselab.text.tasks.syntax.measures import CLAUSE_DEPS, MEASURES, MIN_WINDOW, ParsedToken, measure
from senselab.untimed import UNTIMED

WORKER_MODULE = "senselab.text.tasks.syntax.stanza"
MODEL_ID: Final = "stanfordnlp/stanza-en"
PACKAGES: Final = {
    "tokenize": "combined",
    "mwt": "combined",
    "pos": "combined_charlm",
    "lemma": "combined_nocharlm",
    "depparse": "combined_charlm",
}
"""The model of each processor, as the default English package of Stanza 1.11 names them."""
_VECTORS = (("pretrain", "conll17"), ("forward_charlm", "1billion"), ("backward_charlm", "1billion"))
_USES_VECTORS = ("pos", "depparse")
"""The processors that also read the word vectors and the character language models."""
FILES: Final = tuple(f"{folder}/{package}.pt" for folder, package in (*PACKAGES.items(), *_VECTORS))
"""The files read, below `models/` of the repository."""
_INIT_KEYS = frozenset({"stub", "model", "device", "dtype", "array_dir"})
SUPPORTED_LANGUAGES = ("en",)
"""The languages this backend parses; another is refused, naming these."""
_PUNCT = ".,;:!?()\"'“”‘’…¿¡"
_TERMINAL = ".!?"


class Parser(Protocol):
    """A parser of English text."""

    def parse(self, text: str) -> list[ParsedToken]:
        """Return the parsed tokens of `text`."""
        ...


class StubParser:
    """A parser that splits on terminal marks and whitespace, for tests and contract runs; no model."""

    def parse(self, text: str) -> list[ParsedToken]:
        """Return one token per word and per mark, with every word a noun except contraction parts."""
        found: list[ParsedToken] = []
        sentence = 0
        for chunk in _sentences(text):
            for piece in chunk.split():
                for token in _pieces(piece):
                    if token in _PUNCT:
                        found.append(ParsedToken(token, "PUNCT", "punct", sentence))
                    elif token.startswith("'"):
                        found.append(ParsedToken(token, "PART", "aux", sentence))
                    elif "'" in token:
                        found.append(ParsedToken(token.split("'", 1)[0], "VERB", "dep", sentence))
                        found.append(ParsedToken("'" + token.split("'", 1)[1], "PART", "aux", sentence))
                    else:
                        found.append(ParsedToken(token, "NOUN", "dep", sentence))
            sentence += 1
        if found and not any(t.deprel == "root" for t in found):
            found[0] = ParsedToken(found[0].text, found[0].upos, "root", found[0].sentence)
        return found


def _sentences(text: str) -> list[str]:
    """Return `text` split after each terminal mark, keeping the mark with its sentence."""
    chunks, start = [], 0
    for i, char in enumerate(text):
        if char in _TERMINAL and (i + 1 == len(text) or text[i + 1].isspace()):
            chunks.append(text[start : i + 1])
            start = i + 1
    if text[start:].strip():
        chunks.append(text[start:])
    return [c for c in chunks if c.strip()]


def _pieces(piece: str) -> list[str]:
    """Return `piece` with edge punctuation split off as its own pieces."""
    out, i = [], 0
    while i < len(piece) and piece[i] in _PUNCT:
        out.append(piece[i])
        i += 1
    rest = piece[i:].rstrip(_PUNCT)
    if rest:
        out.append(rest)
    out.extend(piece[i + len(rest) :])
    return out


def _resources() -> dict[str, Any]:
    """Return the part of Stanza's resource list that `FILES` needs: each model and what it reads besides."""
    uses = [{"model": folder, "package": package} for folder, package in _VECTORS]
    models = {
        folder: {package: {"dependencies": uses} if folder in _USES_VECTORS else {}}
        for folder, package in (*PACKAGES.items(), *_VECTORS)
    }
    return {"en": {"lang_name": "English", **models}}


class StanzaParser:
    """Stanza's English pipeline over the files of the pinned commit."""

    def __init__(self, model: Mapping[str, Any], device: str, dtype: str) -> None:
        """Fetch `FILES` at the commit `model["identity"]`, lay them out as Stanza reads them, and build it."""
        import stanza  # noqa: PLC0415 - loads when the model is built
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - as above

        self._directory = tempfile.TemporaryDirectory(prefix="senselab-stanza-")
        root = Path(self._directory.name)
        for name in FILES:
            found = hf_hub_download(str(model["id"]), f"models/{name}", revision=str(model["identity"]))
            link = root / "en" / name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(found)
        (root / "resources.json").write_text(json.dumps(_resources()), encoding="utf-8")
        self._pipeline = stanza.Pipeline(
            "en",
            dir=str(root),
            processors=dict(PACKAGES),
            package=None,
            download_method=None,
            device=device,
            verbose=False,
        )
        for processor in self._pipeline.processors.values():
            module = getattr(processor.trainer, "model", None)
            if module is not None:
                check_module(module, dtype, str(model["id"]))

    def parse(self, text: str) -> list[ParsedToken]:
        """Return the words of Stanza's parse of `text`, with their sentence; none for a blank text."""
        if not text.strip():
            return []
        found: list[ParsedToken] = []
        for index, sentence in enumerate(self._pipeline(text).sentences):
            subjects = {w.head for w in sentence.words if w.deprel.split(":")[0] in ("nsubj", "csubj")}
            found.extend(ParsedToken(w.text, w.upos, w.deprel, index, w.id in subjects) for w in sentence.words)
        return found


@dataclass
class State:
    """A loaded backend: the parser, a stub or Stanza's."""

    parser: Parser


def load(init: dict[str, Any]) -> State:
    """Return the worker's state from `init`.

    `init` holds `model` (`{"source": "hf", "id", "identity"}`, `identity` a 40-hex commit), `device` and `dtype`, or
    `"stub": True` for the stub parser; it may hold `array_dir`.

    Raises:
        ValueError: on an unknown key, a model that is not a pinned hub commit, or both `stub` and `model`.
    """
    model = init_model(init, _INIT_KEYS, "stanza")
    if model is None:
        return State(StubParser())
    return State(StanzaParser(model, str(init.get("device", "cpu")), str(init["dtype"])))


def _content(given: Any) -> str:  # noqa: ANN401 - a wire form or a kernel value
    """Return the text of the `text` input, a wire form or a `PlainText`."""
    return str(given["content"] if isinstance(given, Mapping) else given.content)


def _settings(params: Mapping[str, Any]) -> tuple[str, int, tuple[str, ...]]:
    """Return the language, `mattr_window` and `clause_deps` of `params`, with the packaged defaults."""
    if "language" not in params:
        raise ValueError("text.syntax needs `language`; give one, such as 'en' - it is never guessed")
    window = params.get("mattr_window", 50)
    if isinstance(window, bool) or not isinstance(window, int) or window < MIN_WINDOW:
        raise ValueError(f"mattr_window is {window}, an integer of at least {MIN_WINDOW} is needed")
    clause_deps = tuple(params.get("clause_deps", CLAUSE_DEPS))
    if not all(isinstance(dep, str) for dep in clause_deps):
        raise ValueError(f"clause_deps are dependency label names, got {list(clause_deps)}")
    return str(params["language"]), window, clause_deps


def _outputs(parser: Parser, item: Mapping[str, Any], settings: tuple[str, int, tuple[str, ...]]) -> dict[str, Any]:
    language, window, clause_deps = settings
    if language not in SUPPORTED_LANGUAGES:
        raise ContentFault(
            f"text.syntax/stanza supports language {list(SUPPORTED_LANGUAGES)}, not {language!r}; "
            "give one of the supported languages"
        )
    values = measure(parser.parse(_content(item["inputs"]["text"])), window=window, clause_deps=clause_deps)
    return {
        "measures": {
            "format": "intervals@3.0",
            "start_ns": numpy.zeros(1, dtype=numpy.int64),
            "end_ns": numpy.zeros(1, dtype=numpy.int64),
            "label": numpy.array(["text"], dtype=str),
            "clock_id": UNTIMED,
            "time_step_ns": 1,
            "value_names": list(MEASURES),
            "value_units": [MEASURES[name][0] for name in MEASURES],
            "values": numpy.array([[values[name] for name in MEASURES]], dtype=numpy.float64),
        }
    }


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"measures"}}` per item, or its error.

    `params` holds the task's `language`, `mattr_window` and `clause_deps`, and an empty `backend_params`.
    """
    if params.get("backend_params"):
        raise ValueError(f"stanza takes no backend params, got {sorted(params['backend_params'])}")
    settings = _settings(params)
    return per_item(items, injected(params), lambda item: _outputs(state.parser, item, settings))
