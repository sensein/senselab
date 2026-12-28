"""How the text of a transcript divides into words that are compared with another's, in any language."""

import itertools
import re
import unicodedata
from collections.abc import Iterator, Sequence
from functools import cache
from typing import Literal, NamedTuple

from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.time import Span

UNSPACED = frozenset({"AHOM", "CJK", "HIRAGANA", "IDEOGRAPHIC", "KATAKANA", "KHMER", "LAO", "MYANMAR", "TAI", "THAI"})
"""Words of the Unicode names of letters of scripts written without spaces: each letter is compared as a word."""

_MARKER = re.compile(r"[\[<][^\]>]*[\]>]")
_APOSTROPHES = "'’ʼ"
_PIECE = re.compile(r"[^SLU]*(?P<key>U[MF]*|L[LMF]*(?:AL[LMF]*)*)[^SLU]*")
"""A word in a text of `_kind`s, with the punctuation beside it."""


@cache
def _kind(character: str) -> str:
    """Return S(pace), A(postrophe), U(nspaced letter), L(etter, digit), M(ark), F(ormat character) or P(unctuation)."""
    if character.isspace():
        return "S"
    if character in _APOSTROPHES:
        return "A"
    if character.isalnum():
        name = unicodedata.name(character, "").replace("-", " ").split()
        return "L" if UNSPACED.isdisjoint(name) else "U"
    category = unicodedata.category(character)
    return "M" if category[0] == "M" else "F" if category == "Cf" else "P"


def _kinds(text: str) -> str:
    return "".join(map(_kind, text))


class Piece(NamedTuple):
    """A word of a text: the `key` it is compared by, its `text` as written, and whether the next follows unspaced."""

    key: str
    text: str
    glued: bool


def _is_sign(character: str) -> bool:
    """Return whether `character` is a number but no digit, such as `½`, `²` or `Ⅳ`."""
    return character.isnumeric() and not character.isdecimal()


def _folded(text: str, form: Literal["NFC", "NFKC"]) -> str:
    return unicodedata.normalize(form, unicodedata.normalize(form, text).casefold())


@cache
def _key(word: str) -> str:
    bare = "".join("'" if _kind(c) == "A" else c for c in word if _kind(c) != "F")
    return "".join(_folded("".join(run), "NFC" if sign else "NFKC") for sign, run in itertools.groupby(bare, _is_sign))


def pieces(text: str) -> list[Piece]:
    """Return the words of `text`.

    Punctuation separates words, but not an apostrophe inside one. Of a script written without spaces (`UNSPACED`) each
    letter is a word, with its marks. The key has no case, width or punctuation; numbers and spellings stay as written.
    """
    kinds = _kinds(text)
    return [
        Piece(_key(text[slice(*m.span("key"))]), text[slice(*m.span())], kinds[m.end() : m.end() + 1] not in ("", "S"))
        for m in _PIECE.finditer(kinds)
    ]


def tokens(text: str, fillers: frozenset[str] = frozenset()) -> list[str]:
    """Return the key of each word of `text` (`pieces`), without `fillers` and `[...]` and `<...>` markers."""
    return [piece.key for piece in pieces(_MARKER.sub(" ", text)) if piece.key not in fillers]


def joined(texts: Sequence[str], glued: Sequence[bool]) -> str:
    """Return the written words `texts` as one text.

    A space goes between two of them, unless the first is `glued` or both are of scripts written without spaces.
    """
    out = []
    ends = [_kinds(text).translate({ord(c): None for c in "AMFP"}) for text in texts]
    for i, text in enumerate(texts):
        out.append(text)
        if i + 1 < len(texts) and not glued[i] and (ends[i][-1:], ends[i + 1][:1]) != ("U", "U"):
            out.append(" ")
    return "".join(out)


class Written(NamedTuple):
    """A word of a transcript, or a segment that is not divided into words, with what was said of that word.

    It is `glued` when its segment's text has the next word after it without a space.
    """

    text: str
    span: Span | None
    confidence: float | None
    glued: bool = False


def _divided(segment: TranscriptNode) -> Iterator[Written]:
    texts = [word.text.strip() for word in segment.children]
    end = 0
    for word, text, following in zip(segment.children, texts, (*texts[1:], ""), strict=True):
        at = segment.text.find(text, end)
        end = end if at < 0 else at + len(text)
        glued = at >= 0 and following != "" and segment.text.startswith(following, end)
        yield Written(word.text, word.span, word.confidence, glued)


def written(transcript: Transcript) -> list[Written]:
    """Return the words of `transcript` in order; a segment without words is one entry without time or confidence."""
    return [
        word
        for segment in transcript.segments
        for word in (_divided(segment) if segment.children else [Written(segment.text, None, None)])
    ]
