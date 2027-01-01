"""The engine of `text.judge_masking`, shared by its backends; imports numpy, `senselab_worker` and `item_faults`.

`build_prompt` and `read_answer` are the two ends of a language model; `pieces` and `neutral` make what Clef is asked
about. No message made here repeats a text or an answer.
"""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy
from senselab_worker.fake import injected
from senselab_worker.faults import ContentFault
from senselab_worker.notes import validation

from senselab.item_faults import absent, per_item

NO_REASONS = absent("not-measured")
"""The wire form of `reasons` of a backend that gives a score."""
TEXT_OPEN, TEXT_CLOSE = "<text>\n", "\n</text>"
MARKS = re.compile(r"<\||\|>|</?(?:text|bos|eos)>")
"""What a chat template or the prompt itself opens and closes a part with."""
WITHHELD = "..."
_AROUND = re.compile(r"(?:\s|```(?:json)?|<\|eot\|>|<\|eom\|>|<turn\|>|<eos>)*")
"""What may stand before and after the object of an answer: whitespace, a code fence, and a model's end marks."""
SHAPED_AS_PLACEHOLDERS = "entries_shaped_as_placeholders"
IN_OTHER_CAPITALS = "places_in_other_capitals"
_SENTENCE_END = re.compile(r"[.?!]['\")\]]*$")
_FORMAT = (
    'Answer with one JSON object and nothing else: {"left": [{"text": <the exact text>, "kind": <one of the kinds>, '
    '"reason": <why, in a few words, without repeating the text>}, ...]}. The list is empty when nothing is left.'
)

Row = tuple[int, int, str, str]
"""The start, end, and kind of something left, and the reason."""


def build_prompt(instruction: str, kinds: Sequence[Mapping[str, str]], text: str) -> str:
    """Return the prompt that asks for everything of the `kinds` left in `text`.

    Raises:
        ContentFault: `text` holds a mark that could end its place in the prompt (`MARKS`).
    """
    if MARKS.search(text):
        raise ContentFault("the text holds a mark that a prompt is made of, such as <| or </text>, so it is not asked")
    named = "\n".join(["Kinds:", *(f"- {kind['name']}: {kind['description']}" for kind in kinds)])
    return "\n\n".join([instruction, named, _FORMAT, f"{TEXT_OPEN}{text}{TEXT_CLOSE}"])


def _entries(reply: str, opens: str | None) -> list[tuple[str, str, str]]:
    """Return the text, kind, and reason of each entry of the object that `reply` answers with, as `read_answer`."""
    _, found, answer = reply.rpartition(opens) if opens else ("", "", reply)
    if opens and not found:
        raise ContentFault("the model's reply holds no answer after its reasoning")
    try:
        start = max(answer.find("{"), 0)
        held, end = json.JSONDecoder().raw_decode(answer, start)
        entries = held["left"]
        if not isinstance(entries, list):
            raise TypeError
        listed = [(entry["text"], entry["kind"], entry["reason"]) for entry in entries]
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise ContentFault(f"the model's answer is not the object asked for ({type(exc).__name__})") from None
    if not all(_AROUND.fullmatch(around) for around in (answer[:start], answer[end:])):
        raise ContentFault("the model's answer holds more than the object asked for")
    if not all(isinstance(part, str) for entry in listed for part in entry):
        raise ContentFault("the model's answer is not the object asked for (a value is not a text)")
    return listed


def read_answer(
    reply: str, text: str, kinds: Sequence[str], placeholder: str, *, opens: str | None = None
) -> tuple[list[Row], dict[str, int]]:
    """Return a row for every place in `text` of everything a model's `reply` lists, by start, and what was not located.

    The answer is what follows the last `opens` when it is given. A placeholder is not left. The words of what is left
    are taken out of the reasons. The counts, each given when not 0, are the entries shaped as a placeholder
    (`SHAPED_AS_PLACEHOLDERS`) and the places where what is listed stands in other capitals and has no row
    (`IN_OTHER_CAPITALS`).

    Raises:
        ContentFault: the reply is not the object asked for or holds more than it, a kind is not one of `kinds`, or
            something it lists is not in `text`.
    """
    listed = _entries(reply, opens)
    withheld = _without([said for said, _, _ in listed])
    rows: dict[tuple[int, int, str], str] = {}
    shaped, others = 0, set[tuple[int, int]]()
    for number, (said, kind, reason) in enumerate(listed, start=1):
        if kind not in kinds:
            raise ContentFault(f"entry {number} of the model's answer has a kind that is not one of {list(kinds)}")
        if said.strip() and not re.sub(placeholder, "", said).strip(" .,;:'\""):
            shaped += 1
            continue
        places, other = _places(said, text)
        others.update(other)
        if not places:
            raise ContentFault(f"entry {number} ({kind}) of the model's answer is not in the text")
        for start, end in places:
            rows.setdefault((start, end, kind), withheld(reason))
    unlocated = [(a, b) for a, b in others if not any(start <= a and b <= end for start, end, _ in rows)]
    counts = {SHAPED_AS_PLACEHOLDERS: shaped, IN_OTHER_CAPITALS: len(unlocated)}
    return [(*place, reason) for place, reason in sorted(rows.items())], {k: n for k, n in counts.items() if n}


def _places(said: str, text: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return where `said` stands in `text`, and where else it stands in other capitals.

    It is looked for as whole words if it stands so, and in other capitals if it must.
    """
    words = r"\s+".join(map(re.escape, said.split()))
    if not words:
        return [], []
    for flags in (0, re.IGNORECASE):
        for pattern in (rf"(?<!\w){words}(?!\w)", words):
            if places := [m.span() for m in re.finditer(pattern, text, flags)]:
                every = (m.span() for m in re.finditer(pattern, text, re.IGNORECASE))
                return places, [span for span in every if span not in places]
    return [], []


def _without(said: Sequence[str]) -> Callable[[str], str]:
    words = {re.escape(word) for one in said for word in re.findall(r"\w{3,}", one)}
    if not words:
        return str
    pattern = re.compile(rf"\b(?:{'|'.join(sorted(words))})\b", re.IGNORECASE)
    return lambda reason: pattern.sub(WITHHELD, reason)


def pieces(text: str, words: int) -> list[tuple[int, int]]:
    """Return the `[start, end)` of consecutive pieces of `text` of at most `words` words.

    A piece ends with the last sentence that ends in it, if one does.
    """
    at = [m.span() for m in re.finditer(r"\S+", text)]
    found = []
    while at:
        taken = min(words, len(at))
        if taken < len(at):
            ends = [n for n in range(taken, 0, -1) if _SENTENCE_END.search(text[slice(*at[n - 1])])]
            taken = ends[0] if ends else taken
        found.append((at[0][0], at[taken - 1][1]))
        at = at[taken:]
    return found


def neutral(text: str, placeholder: str, stand_ins: Mapping[str, str], other: str) -> str:
    """Return `text` with a neutral word for each placeholder: that of `stand_ins` for what it holds, or `other`.

    One that starts a sentence gets a capital, unless the text has neither capitals nor ends of sentences.
    """
    unmasked = re.sub(placeholder, "", text)
    cased = unmasked != unmasked.lower() or bool(re.search(r"[.?!]", unmasked))

    def said(match: re.Match[str]) -> str:
        word = stand_ins.get(match[0].strip("[](){}<>"), other)
        before = text[: match.start()].rstrip()
        return word[:1].upper() + word[1:] if cased and (not before or _SENTENCE_END.search(before)) else word

    return re.sub(placeholder, said, text)


def spans_of(text: Mapping[str, Any], places: Sequence[tuple[int, int]], labels: Sequence[str]) -> dict[str, Any]:
    """Return the `text-spans@1.0` wire form of `labels` at `places` of the item's `text@1.0` wire form."""
    return {
        "format": "text-spans@1.0",
        "text": text["identity"],
        "length": len(text["content"]),
        "start": numpy.array([start for start, _ in places], dtype=numpy.int64),
        "end": numpy.array([end for _, end in places], dtype=numpy.int64),
        "label": numpy.array(list(labels), dtype=str),
    }


def each_text(
    items: list[dict[str, Any]], params: Mapping[str, Any], judged: Callable[[Mapping[str, Any]], dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return one `{"outputs": judged(text)}` per item, `text` its wire form, or its typed fault."""
    return per_item(items, injected(params), lambda item: judged(item["inputs"]["text"]))


class StubModel:
    """The fake stack's model: every run of digits of the text is left."""

    def generate(self, prompt: str) -> str:
        """Return the answer to `prompt`."""
        text = prompt.split(TEXT_OPEN, 1)[1].rsplit(TEXT_CLOSE, 1)[0]
        kind = re.search(r"^- (\w+):", prompt, re.MULTILINE)
        found = sorted(set(re.findall(r"\d+", text)))
        rows = [{"text": run, "kind": kind and kind[1], "reason": "a run of digits"} for run in found]
        return json.dumps({"left": rows})


def listed(items: list[dict[str, Any]], params: Mapping[str, Any], model: Any) -> list[dict[str, Any]]:  # noqa: ANN401 - with `generate`
    """Return the results of `items` from the list that `model` gives for each; a text without a word is not sent."""
    given, kinds = params["backend_params"], params["kinds"]
    names = [kind["name"] for kind in kinds]
    noted: dict[str, dict[str, Any]] = {}

    def judged(item: dict[str, Any]) -> dict[str, Any]:
        text = item["inputs"]["text"]
        content = text["content"]
        rows: list[Row] = []
        counts: dict[str, int] = {}
        if content.strip():
            reply = model.generate(build_prompt(params["instruction"], kinds, content))
            rows, counts = read_answer(reply, content, names, params["placeholder"], opens=given["answer_opens"])
        if counts:
            noted[item["id"]] = validation("text.judge_masking", counts)
        places = [(start, end) for start, end, _, _ in rows]
        return {
            "left": spans_of(text, places, [kind for _, _, kind, _ in rows]),
            "reasons": spans_of(text, places, [reason for *_, reason in rows]),
        }

    results = per_item(items, injected(params), judged)
    return [
        {**result, "notes": [noted[item["id"]]]} if item["id"] in noted else result
        for item, result in zip(items, results, strict=True)
    ]
