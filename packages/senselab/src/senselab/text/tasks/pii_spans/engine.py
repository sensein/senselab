"""The engine of `text.pii_spans`, shared by its backends; imports numpy, `senselab_worker` and `senselab.item_faults`.

`build_prompt` turns the profile slice, the optional task family and a text into one prompt; `parse_completion`
turns a model's JSON answer into spans located in the text; `spans_wire_form` writes them as `text-spans@1.0`.
`handle` is the worker entry point of the backends that ask `State.model.generate(prompt)`, once per item.
"""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.notes import validation

from senselab.item_faults import raise_injected

TWO_CATEGORIES = "two_categories"
"""The count, in an item's note, of spans joined to a span of another category."""

MODEL_ID = "google/gemma-4-31B-it-qat-w4a16-ct"
"""The catalogue model of the backends that write their answer from a prompt."""

STUB_CATEGORY = "ID"
_DIGITS = re.compile(r"\d+")
MAX_NEW_TOKENS = 2048
"""Generation bound of every backend: the longest answer read; a longer one is cut off and faults."""

TEXT_OPEN = "<text>\n"
TEXT_CLOSE = "\n</text>"

_ANSWER_FORMAT = (
    'Answer with one JSON object and nothing else: {"spans": [{"quote": <exact text>, "category": <one of the '
    'categories>, "score": <your confidence, a number from 0 to 1>}]}. An empty list when nothing identifies a person.'
)


def build_prompt(profile: Mapping[str, Any], text: str, family: str | None) -> str:
    """Return the prompt: instruction, categories, the guidance entries matching `family`, answer format, text."""
    categories = "\n".join(["Categories:"] + [f"- {c['name']}: {c['description']}" for c in profile["categories"]])
    parts = [
        str(profile["instruction"]),
        categories,
        *guidance_of(profile, family),
        _ANSWER_FORMAT,
        f"{TEXT_OPEN}{text}{TEXT_CLOSE}",
    ]
    return "\n\n".join(parts)


def guidance_of(profile: Mapping[str, Any], family: str | None) -> list[str]:
    """Return the guidance of the profile's entries matching `family`."""
    return [f["guidance"] for f in profile["families"] if family is not None and _matches(family, f["names"])]


def _matches(family: str, names: Sequence[str]) -> bool:
    return any(family == n or family.startswith(f"{n}-") for n in names)


def text_of(prompt: str) -> str:
    """Return the text a prompt of `build_prompt` carries."""
    return prompt.split(TEXT_OPEN, 1)[1].rsplit(TEXT_CLOSE, 1)[0]


def parse_completion(
    completion: str, text: str, categories: Sequence[str], counts: dict[str, int] | None = None
) -> list[tuple[int, int, str, float]]:
    """Return `(start, end, category, score)` for every occurrence in `text` of every span the answer quotes.

    Spans are in code points, ordered by start and `joined`, which counts in `counts`.

    Raises:
        ContentFault: if the answer holds no JSON object of the format, a span's category is not in `categories`,
            its score is not a number, or its quote does not occur in `text`.
    """
    start = completion.find("{")
    if start < 0:
        raise ContentFault("the answer is not the span object asked for: it holds no JSON object")
    try:
        answer, _ = json.JSONDecoder().raw_decode(completion[start:])
        entries = [(str(s["quote"]), str(s["category"]), s["score"]) for s in answer["spans"]]
    except (ValueError, KeyError, TypeError) as exc:
        raise ContentFault(f"the answer is not the span object asked for ({type(exc).__name__}: {exc})") from exc
    return joined(located(entries, text, categories), categories, counts)


def located(
    entries: Sequence[tuple[str, str, Any]], text: str, categories: Sequence[str]
) -> list[tuple[int, int, str, float]]:
    """Return `(start, end, category, score)` for every occurrence in `text` of each `(quote, category, score)`.

    They are ordered by start and may overlap.

    Raises:
        ContentFault: a category is not in `categories`, a score is not a number, or a quote does not occur in `text`.
    """
    found: list[tuple[int, int, str, float]] = []
    for place, (quote, category, score) in enumerate(entries, start=1):
        if category not in categories:
            raise ContentFault(f"the category of span {place} is not one of {sorted(categories)}")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or score != score:  # noqa: PLR0124 - NaN
            raise ContentFault(f"the score of span {place} ({category}) is not a number")
        at = text.find(quote) if quote else -1
        if at < 0:
            raise ContentFault(f"span {place} ({category}, {len(quote)} characters) does not occur in the text")
        while at >= 0:
            found.append((at, at + len(quote), category, min(1.0, max(0.0, float(score)))))
            at = text.find(quote, at + len(quote))
    return sorted(found)


def joined(
    found: Sequence[tuple[int, int, str, float]], categories: Sequence[str], counts: dict[str, int] | None = None
) -> list[tuple[int, int, str, float]]:
    """Return the spans of `found`, which are ordered by start, with those that overlap joined into one.

    The joined span is over all their text, with the category and score of the highest score, the first in
    `categories` on a tie. Each span joined to one of another category adds 1 to `counts[TWO_CATEGORIES]`.
    """
    kept: list[tuple[int, int, str, float]] = []
    for start, end, name, score in found:
        if not kept or start >= kept[-1][1]:
            kept.append((start, end, name, score))
            continue
        first, last, other, held = kept[-1]
        if name != other and counts is not None:
            counts[TWO_CATEGORIES] = counts.get(TWO_CATEGORIES, 0) + 1
        if score > held or (score == held and categories.index(name) < categories.index(other)):
            other, held = name, score
        kept[-1] = (first, max(last, end), other, held)
    return kept


def spans_wire_form(text: Mapping[str, Any], spans: Sequence[tuple[int, int, str, float]]) -> dict[str, Any]:
    """Return the `text-spans@1.0` wire form of `spans` over the item's `text@1.0` wire form."""
    return {
        "format": "text-spans@1.0",
        "text": text["identity"],
        "length": len(text["content"]),
        "start": numpy.array([s[0] for s in spans], dtype=numpy.int64),
        "end": numpy.array([s[1] for s in spans], dtype=numpy.int64),
        "label": numpy.array([s[2] for s in spans], dtype=str),
        "score": numpy.array([s[3] for s in spans], dtype=numpy.float64),
    }


def digit_runs(text: str) -> list[str]:
    """Return each distinct run of digits of `text`, which the fake stack's models answer with."""
    return sorted(set(_DIGITS.findall(text)))


class StubModel:
    """The fake stack's model: answers with every digit run of the text as one `ID` span."""

    def generate(self, prompt: str) -> str:
        """Return the JSON answer marking each distinct digit run of the prompt's text."""
        runs = digit_runs(text_of(prompt))
        return (
            '{"spans": ['
            + ", ".join(f'{{"quote": "{r}", "category": "{STUB_CATEGORY}", "score": 0.5}}' for r in runs)
            + "]}"
        )


@dataclass(frozen=True)
class State:
    """A loaded backend: the model, a stub or the generator, and the backend's name in its notes."""

    model: Any  # noqa: ANN401 - a StubModel or a Generator
    backend: str = "transformers"


def handle(state: State, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"spans": <text-spans@1.0 wire form>}}` per item, or its typed fault.

    `params` holds the task's `profile` and `family` and the (empty) `backend_params`. A text with no word
    gives no spans, and the model is not asked.

    Raises:
        ValueError: on a backend param; this backend takes none.
    """
    profile = params["profile"]
    names = [c["name"] for c in profile["categories"]]

    def spans_of(text: str, counts: dict[str, int]) -> list[tuple[int, int, str, float]]:
        completion = state.model.generate(build_prompt(profile, text, params.get("family")))
        return parse_completion(completion, text, names, counts)

    return each_text(items, params, spans_of, state.backend)


def each_text(
    items: list[dict[str, Any]],
    params: dict[str, Any],
    spans_of: Callable[[str, dict[str, int]], Sequence[tuple[int, int, str, float]]],
    backend: str,
) -> list[dict[str, Any]]:
    """Return one result per item from `spans_of` of its text, as `handle` states it; what it raises is the item's.

    What `spans_of` counts for an item is its note, of `backend`.
    """
    if params.get("backend_params"):
        raise ValueError(f"unknown backend params {sorted(params['backend_params'])}; known: []")
    faults = injected(params)
    results: list[dict[str, Any]] = []
    for item in items:
        try:
            raise_injected(item["id"], faults)
            text = item["inputs"]["text"]
            counts: dict[str, int] = {}
            spans = spans_of(text["content"], counts) if text["content"].strip() else []
            noted = {"notes": [validation(backend, counts)]} if counts else {}
            results.append({"outputs": {"spans": spans_wire_form(text, spans)}, **noted})
        except Exception as exc:  # noqa: BLE001 - every per-item failure is reported as that item's typed fault
            results.append({"error": exc})
    return results
