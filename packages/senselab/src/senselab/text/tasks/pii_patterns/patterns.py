"""Worker of backend `patterns` of `text.pii_patterns`: the general forms of 1.x's `rules.py`, and nothing else.

The patterns hold those of 1.x's `REGEX_PATTERNS` and its age scan, in categories of `text.pii_spans`: contact
details, identifying numbers, numeric dates and ages over 89. A number given a label holds a digit, may have `is`
after the label, and is marked over all its groups of digits. Repeated white space is read once and not again, so that
no pattern slows down on a long text. No name, place, organization, condition or other list is searched, and no model
is loaded.
`load` checks `init`; `handle` is that of the engine of `text.pii_spans`, over the text as a call gives it or as its
wire form.
"""

import re
from collections.abc import Mapping
from typing import Any

from senselab_core.kernel.wire import wire_form

from senselab.signal.tasks import series
from senselab.text.tasks.pii_spans.coverage import CATEGORIES, not_looked_for
from senselab.text.tasks.pii_spans.engine import each_text, joined

WORKER_MODULE = "senselab.text.tasks.pii_patterns.patterns"

COVERED: frozenset[str] = frozenset({"CONTACT", "DATE_TIME", "ID"})
"""The categories the patterns mark."""

_HYPHENS = "\\-\u2010-\u2015"
"""The hyphen, and the hyphens and dashes that text programs put in its place, for a character class."""
_BETWEEN = rf"[{_HYPHENS}.\s]"
_IN_NAME = "\\w.+\\-'\u2019\u0300-\u036f"
"""What an e-mail name holds: word characters with their accents, and the marks allowed in it."""
_ID_GROUP = rf"(?=[A-Za-z{_HYPHENS}]*\d)[A-Za-z0-9{_HYPHENS}]+"
"""One group of an identifying number: letters, digits and hyphens, with a digit among them."""
LEAST_ID = 4
"""The least characters of a labeled number, spaces not counted."""

_PATTERNS: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    ("CONTACT", 0.95, re.compile(rf"(?<![{_IN_NAME}])[{_IN_NAME}]++@[\w-]+\.[\w.-]+\b")),
    (
        "CONTACT",
        0.90,
        re.compile(
            rf"(?<!\d)(?:\+?1{_BETWEEN}?)?(?:\(?\d{{3}}\){_BETWEEN}?|\d{{3}}{_BETWEEN})"
            rf"\d{{3}}{_BETWEEN}\d{{4}}(?!\d)"
        ),
    ),
    ("ID", 0.95, re.compile(rf"\b\d{{3}}[{_HYPHENS} ]\d{{2}}[{_HYPHENS} ]\d{{4}}\b")),
    ("CONTACT", 0.95, re.compile(r"\b(?:https?://|www\.)[^\s,]+", re.IGNORECASE)),
    ("CONTACT", 0.90, re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    (
        "ID",
        0.85,
        re.compile(
            r"\b(?:MRN|medical record(?:\s+number)?|account number|patient id|"
            r"certificate number|license number|policy number|member id|health plan number)"
            r"[\s:#]*+(?:\bis\b[\s:#]*+)?"
            rf"((?:(?-i:[A-Z]{{1,3}})\s)?{_ID_GROUP}(?:(?:\s{{1,4}}|,\s?|[./]){_ID_GROUP})*)\b",
            re.IGNORECASE,
        ),
    ),
    ("DATE_TIME", 0.90, re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")),
    ("DATE_TIME", 0.90, re.compile(r"\b\d{4}-\d{2}-\d{2}\b")),
)
"""The 1.x patterns, with their scores, in their categories: email, phone, SSN, web address, IP address,
a labelled identifying number, and the two numeric date forms."""

AGE_LIMIT = 89
"""An age strictly greater than this is marked."""

_UNIT_WORDS = (
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen"
)
_TENS_WORDS = "twenty thirty forty fifty sixty seventy eighty ninety"
_AGE_UNITS = {word: value for value, word in enumerate(_UNIT_WORDS.split(), start=1)}
_AGE_TENS = {word: 10 * value for value, word in enumerate(_TENS_WORDS.split(), start=2)}
_HUNDRED = 100
"""The value of `hundred` in a spelled-out age."""
_MAX_AGE = 125
"""Ages above this are not read as ages, as in 1.x."""
_UNIT_RE = "|".join(_AGE_UNITS)
_TENS_RE = "|".join(_AGE_TENS)
_AGE_WORD_NUM = (
    rf"(?:(?:one|a)\s+hundred(?:\s+and)?(?:\s+(?:{_TENS_RE}))?(?:[-\s](?:{_UNIT_RE}))?"
    rf"|(?:{_TENS_RE})(?:[-\s](?:{_UNIT_RE}))?)"
)
_AGE_VALUE = rf"(\d{{1,3}}|{_AGE_WORD_NUM})"
_YEARS_OLD = r"(?:years?|yrs?\.?)(?:[\s-]*+old|\s++of\s++age)"
_AGE_SAID_RE = re.compile(
    r"\b(?:I\s++am|(?:he|she)\s++(?:is|was)|they\s++(?:are|were)|(?:I['\u2019]m|(?:he|she)['\u2019]s|they['\u2019]re))"
    rf"\s++{_AGE_VALUE}\b(?!\s*+(?:%|percent)|[.,]\d|[-\s](?:{_UNIT_RE})\b)",
    re.IGNORECASE,
)
"""An age said of a person, as in `I am 94`, of which the number alone is marked; a share or a decimal is no age."""
_AGE_CONTEXT_RES = (
    re.compile(rf"\b{_AGE_VALUE}\s*+-?\s*+{_YEARS_OLD}\b", re.IGNORECASE),
    re.compile(rf"\b{_AGE_VALUE}\s*+-?\s*+y[\s./]?o\b", re.IGNORECASE),
    re.compile(rf"\bage[d]?\s*+(?:(?:is|of|:)\s*+)?{_AGE_VALUE}\b", re.IGNORECASE),
    re.compile(rf"\b(?:turned|turning|turns)\s++{_AGE_VALUE}\b", re.IGNORECASE),
)
"""The age phrasings, each anchored to an age meaning."""
_AGE_OVER_PHRASE_RE = re.compile(
    r"\b(?:in\s++(?:his|her|their|my|the)\s++(?:(?:early|mid|late)[\s-]++)?(?:nineties|90s|hundreds)"
    r"|centenarians?|nonagenarians?"
    rf"|over\s++(?:the\s++age\s++of\s++)?(?:9\d|ninety(?:[-\s](?:{_UNIT_RE}))?))\b",
    re.IGNORECASE,
)


def _age_word_to_int(phrase: str) -> int | None:
    """Return the spelled-out age of `phrase`, or None when it holds no number word."""
    words = re.findall(r"[a-z]+", phrase.lower())
    if not words:
        return None
    total = 0
    if "hundred" in words:
        total = _HUNDRED
        words = words[words.index("hundred") + 1 :]
    for word in words:
        if word in _AGE_TENS:
            total += _AGE_TENS[word]
        elif word in _AGE_UNITS:
            total += _AGE_UNITS[word]
        elif word in ("and", "a", "one") and total >= _HUNDRED:
            continue
    return total or None


def _age_spans(text: str) -> list[tuple[int, int, str, float]]:
    """Return the `DATE_TIME` spans of ages over `AGE_LIMIT`, in the phrasings of 1.x's age scan."""
    found: list[tuple[int, int, str, float]] = []
    seen: set[tuple[int, int]] = set()

    def add(start: int, end: int, score: float) -> None:
        if end > start and (start, end) not in seen:
            seen.add((start, end))
            found.append((start, end, "DATE_TIME", score))

    for pattern in (*_AGE_CONTEXT_RES, _AGE_SAID_RE):
        for match in pattern.finditer(text):
            raw = match.group(1)
            value = int(raw) if raw.isdigit() else _age_word_to_int(raw)
            if value is not None and AGE_LIMIT < value <= _MAX_AGE:
                add(match.start(1) if pattern is _AGE_SAID_RE else match.start(), match.end(), 0.9)
    for match in _AGE_OVER_PHRASE_RE.finditer(text):
        add(match.start(), match.end(), 0.8)
    return found


def find_spans(text: str, counts: dict[str, int]) -> list[tuple[int, int, str, float]]:
    """Return the spans of the patterns of `text`, joined over overlaps."""
    found: list[tuple[int, int, str, float]] = []
    for category, score, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span(1) if match.groups() else match.span()
            if match.groups() and len("".join(match.group(1).split())) < LEAST_ID:
                continue
            found.append((start, end, category, score))
    found.extend(_age_spans(text))
    found.sort(key=lambda span: (span[0], span[1]))
    return joined(found, CATEGORIES, counts)


def _wired(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return `items` with each text as its wire form, as the engine's `each_text` reads it."""
    wired: list[dict[str, Any]] = []
    for item in items:
        text = item["inputs"]["text"]
        wired.append(
            {**item, "inputs": {**item["inputs"], "text": text if isinstance(text, Mapping) else wire_form(text)}}
        )
    return wired


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"spans": <text-spans@1.0 wire form>}}` per item, or its typed fault.

    `params` holds the (empty) `backend_params`. A text with no word gives no spans. An item's note names the
    categories that are not looked for.

    Raises:
        ValueError: on a backend param; this backend takes none.
    """
    unsought = not_looked_for(CATEGORIES, COVERED, "patterns")

    def spans_of(text: str, counts: dict[str, int]) -> list[tuple[int, int, str, float]]:
        counts.update(unsought)
        return find_spans(text, counts)

    return each_text(_wired(items), params, spans_of, "patterns")


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("patterns", init)
