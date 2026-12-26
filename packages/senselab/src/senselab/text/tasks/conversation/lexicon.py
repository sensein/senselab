"""Word normalisation, phrase matching and the lexicon the conversation tasks read."""

from collections.abc import Collection, Mapping, Sequence
from importlib import resources

from senselab_core.runtime.config import load_yaml

LEXICON_FILE = "text/data/lexicon_english.yaml"
Phrases = frozenset[tuple[str, ...]]
"""Phrases, each as its words."""

_EDGE = "\"'`.,;:!?()…¿¡“”‘’*"
_BRACKETS = "[]<>{}"
_CLOSING = "\"'”’)]"
_DASHES = "-—–"
_TERMINAL = {"?": "?", ".": ".", "!": "!", "…": "."}


def _phrases(entries: Sequence[str]) -> Phrases:
    return frozenset(tuple(e.lower().split()) for e in entries if e.strip())


def _packaged() -> dict[str, Phrases]:
    lists = load_yaml(resources.files("senselab").joinpath(LEXICON_FILE), "lexicon_english.yaml")["lists"]
    return {name: _phrases(text.split(",")) for name, text in lists.items()}


PACKAGED: Mapping[str, Phrases] = _packaged()


class Lexicon:
    """The packaged lists, those a call gives in their place, and what is read from several of them."""

    def __init__(self, given: Mapping[str, Sequence[str]]) -> None:
        """Hold the packaged lists with those of `given` in place of the ones they name."""
        self._lists = {**PACKAGED, **{name: _phrases(entries) for name, entries in given.items()}}
        self.fillers = {kind: self.words(f"fillers_{kind}") for kind in ("uh", "um", "other")}
        self.every_filler = frozenset().union(*self.fillers.values())
        self._not_content = self.words("stopwords") | self.every_filler

    def __getitem__(self, name: str) -> Phrases:
        """Return the phrases of list `name`."""
        return self._lists[name]

    def words(self, name: str) -> frozenset[str]:
        """Return the entries of list `name` that are one word."""
        return frozenset(p[0] for p in self._lists[name] if len(p) == 1)

    def content(self, tokens: Sequence[str]) -> list[str]:
        """Return the tokens that are neither stopwords nor fillers."""
        return [t for t in tokens if t not in self._not_content]

    def filler_kind(self, token: str) -> str | None:
        """Return which filled pause `token` is: `uh`, `um` or `other`; None when it is none."""
        bare = token.rstrip("-")
        return next((kind for kind, words in self.fillers.items() if bare in words), None)


def token_of(word: str) -> str:
    """Return `word` in lower case without edge punctuation or brackets; a trailing hyphen stays."""
    token = word.strip().lower().replace("’", "'").replace("‘", "'")
    return token.strip(_EDGE).strip().strip(_BRACKETS).strip(_EDGE)


def tokens_of(words: Sequence[str]) -> list[str]:
    """Return the tokens of `words`, those of punctuation alone left out."""
    return [t for w in words if (t := token_of(w))]


def terminal_mark(word: str) -> str | None:
    """Return the sentence-final mark `word` ends with (`.`, `?` or `!`; `…` is `.`), else None."""
    return _TERMINAL.get(word.rstrip().rstrip(_CLOSING)[-1:])


def is_cutoff(token: str) -> bool:
    """Return whether `token` breaks off: a dash after at least one letter."""
    stem = token.rstrip(_DASHES)
    return stem != token and any(c.isalpha() for c in stem)


def _lengths(phrases: Phrases) -> list[int]:
    return sorted({len(p) for p in phrases}, reverse=True)


def count(tokens: Sequence[str], phrases: Phrases) -> int:
    """Return how many phrases occur in `tokens`, none overlapping, the longest taken first at each place."""
    lengths, found, i = _lengths(phrases), 0, 0
    while i < len(tokens):
        size = next((k for k in lengths if tuple(tokens[i : i + k]) in phrases), 0)
        found += size > 0
        i += size or 1
    return found


def starts(tokens: Sequence[str], phrases: Phrases) -> bool:
    """Return whether `tokens` open with one of `phrases`."""
    return any(tuple(tokens[:k]) in phrases for k in _lengths(phrases))


def made_of(tokens: Sequence[str], phrases: Phrases) -> bool:
    """Return whether `tokens`, at least one, divide wholly into `phrases`."""
    lengths = _lengths(phrases)
    reached = [True] + [False] * len(tokens)
    for i in range(1, len(reached)):
        reached[i] = any(k <= i and reached[i - k] and tuple(tokens[i - k : i]) in phrases for k in lengths)
    return len(tokens) > 0 and reached[-1]


def without_lead(tokens: Sequence[str], skipped: Collection[str]) -> list[str]:
    """Return `tokens` from the first that is not in `skipped`."""
    first = next((i for i, t in enumerate(tokens) if t not in skipped), len(tokens))
    return list(tokens[first:])
