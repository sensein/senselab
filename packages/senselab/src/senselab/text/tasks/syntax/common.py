"""What the workers of `text.syntax` share: the parser protocol, the stub parser, the settings and the wire form."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Protocol

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault

from senselab.item_faults import per_item
from senselab.text.tasks.syntax.measures import CLAUSE_DEPS, MEASURES, MIN_WINDOW, ParsedToken, measure
from senselab.untimed import UNTIMED

SUPPORTED_LANGUAGES: Final = ("en",)
"""The languages the backends parse; another is refused, naming these."""
PARSER: Final[dict[str, Any]] = {
    "batch_invariant": True,
    "load_stub": {"stub": True, "device": "cpu"},
    "supports": {"language": SUPPORTED_LANGUAGES},
}
"""The declaration fields that the backends of `text.syntax` share."""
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


@dataclass
class State:
    """A loaded backend: the parser, a stub or Stanza's."""

    parser: Parser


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


def _outputs(
    backend: str, parser: Parser, item: Mapping[str, Any], settings: tuple[str, int, tuple[str, ...]]
) -> dict[str, Any]:
    language, window, clause_deps = settings
    if language not in SUPPORTED_LANGUAGES:
        raise ContentFault(
            f"text.syntax/{backend} supports language {list(SUPPORTED_LANGUAGES)}, not {language!r}; "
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


def answer(backend: str, state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"measures"}}` per item, or its error, for the backend `backend`.

    `params` holds the task's `language`, `mattr_window` and `clause_deps`, and an empty `backend_params`.
    """
    if params.get("backend_params"):
        raise ValueError(f"{backend} takes no backend params, got {sorted(params['backend_params'])}")
    settings = _settings(params)
    return per_item(items, injected(params), lambda item: _outputs(backend, state.parser, item, settings))
