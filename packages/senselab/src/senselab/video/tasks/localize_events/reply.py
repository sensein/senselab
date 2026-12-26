"""The prompt of one window, the JSON schema of its reply and the reply's validation into labelled times.

Imports are stdlib and `senselab_worker`, so the worker env and the host read one copy. Times are integer ns from the
window's start.
"""

import itertools
import json
import math
import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from senselab_worker.units import NS_PER_S

COUNT_KEYS = ("unparsed", "salvaged", "bad_item", "bad_label", "folded", "bad_order", "clamped", "empty", "refused")
"""What a window's validation counts: `refused` counts the windows the engine refused as too long, then halved."""
RUNAWAY_LISTS, WHOLE_WINDOW_ANSWERS = "runaway_lists", "whole_window_answers"
"""The signs of a made-up reply that `doubtful` finds."""
START_KEYS = ("start_s", "start", "start_time", "begin", "onset", "from")
END_KEYS = ("end_s", "end", "end_time", "stop", "offset", "to")
LABEL_KEYS = ("label", "behavior", "behaviour", "class")

Row = tuple[str, int, int]
"""A validated item: its label and its start and end in ns from the window's start."""

_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)
_OBJECT = re.compile(r"\{[^{}]*\}")
_NUM = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(?:s|sec|secs|seconds)?\s*$", re.I)
_CLOCK = re.compile(r"^\s*(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)\s*$")
_NONE_REPLY = re.compile(r"(?i)\W*(none|no events?|nothing|\[\s*\])\W*")
_LISTS = ("segments", "events", "items", "result", "results")


def prompt(
    template: Mapping[str, str],
    instruction: str,
    labels: Sequence[tuple[str, str]],
    window_ns: int,
    points: Sequence[str] = (),
) -> str:
    """Return the prompt of one window of `window_ns`.

    `template` holds `head` and `rules`, each with a `{win}` placeholder for the window's length in seconds (one
    decimal), `rules` also `{example}` for the first label; `labels` are `(label, definition)` in prompt order. With
    `points`, the labels that are instants, `template["points"]` follows the rules, naming them (`{points}`) and
    showing the first as an instant (`{point}`).
    """
    win = f"{window_ns / NS_PER_S:.1f}"
    lines = [template["head"].format(win=win), "", instruction, "", "Labels:"]
    lines += [f"- {name}: {definition}" for name, definition in labels]
    lines += ["", template["rules"].format(win=win, example=labels[0][0])]
    if points:
        lines += ["", template["points"].format(points=", ".join(points), point=points[0])]
    return "\n".join(lines)


def schema(labels: Sequence[str]) -> dict[str, Any]:
    """Return the JSON schema of a reply: a list of `{label, start_s, end_s}`, `label` one of `labels`.

    Times are numbers; their range is checked by `parse`, since grammar engines differ in what ranges they enforce.
    """
    props: dict[str, Any] = {
        "label": {"type": "string", "enum": list(labels)},
        "start_s": {"type": "number"},
        "end_s": {"type": "number"},
    }
    return {
        "type": "array",
        "items": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False},
    }


def _seconds(value: object) -> Fraction | None:
    """Return the seconds `value` states exactly: a finite number, or `2.5`, `2.5s` or `1:02.5` text."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return Fraction(repr(value)) if math.isfinite(value) else None
    if not isinstance(value, str):
        return None
    found = _NUM.match(value)
    if found:
        return Fraction(found.group(1))
    found = _CLOCK.match(value)
    if found:
        hours, minutes, seconds = found.groups()
        return int(hours or 0) * 3600 + int(minutes) * 60 + Fraction(seconds)
    return None


def _loads(text: str) -> object:
    try:
        return json.loads(text)
    except ValueError:
        return None


def _first_list(text: str) -> list[Any] | None:
    """Return the first JSON list in `text`, a code fence of it, or a mapping's `segments` (or alike) list."""
    for given in [text, *_FENCE.findall(text)]:
        candidate = given.strip()
        value = _loads(candidate)
        if value is None:
            first, last = candidate.find("["), candidate.rfind("]")
            if 0 <= first < last:
                value = _loads(candidate[first : last + 1])
        if isinstance(value, dict):
            found: list[Any] | None = next((value[k] for k in _LISTS if isinstance(value.get(k), list)), None)
            if found is not None:
                return found
            continue
        if isinstance(value, list):
            return value
    return None


def _folded(text: object) -> str:
    return re.sub(r"[\s_\-]+", " ", str(text).strip().lower())


def _time(item: Mapping[str, Any], keys: Sequence[str], strict: bool) -> Fraction | None:
    for key in keys[:1] if strict else keys:
        if key in item:
            found = _seconds(item[key])
            if found is not None:
                return found
    return None


def parse(  # noqa: C901, PLR0912 - one pass over the reply's items, each check counted where it fails
    text: str, labels: Sequence[str], window_ns: int, point_labels: Sequence[str] = (), strict: bool = False
) -> tuple[list[Row], dict[str, int]]:
    """Return the items of a reply within a window of `window_ns`, and the counts of what was dropped or repaired.

    The reply is a JSON list, alone, in a code fence, after a `<think>` block, or a mapping's `segments` list. A list
    cut off mid-way keeps its whole objects (`salvaged`). An item is dropped when it is no object or has no usable
    time (`bad_item`), names no label of `labels` (`bad_label`), or ends before it starts (`bad_order`); times outside
    the window are moved to its edge (`clamped`); an item of zero length is kept only for a label in `point_labels`.
    Times may be numbers or `2.5s` or `1:02.5` text. Without `strict` a label is matched after case, space, hyphen and
    underscore folding (`folded`) and times are read under several keys; with `strict` only exact labels count, and
    times only under `start_s` and `end_s`. `unparsed`:
    no list and not an explicit "none"; `empty`: an empty list or an explicit "none".
    """
    counts = dict.fromkeys(COUNT_KEYS, 0)
    body = _THINK.sub("", text or "").strip()
    items = _first_list(body)
    if items is None and body.lstrip("`").lstrip().removeprefix("json").lstrip().startswith("["):
        objects = [_loads(m) for m in _OBJECT.findall(body)]
        items = [o for o in objects if isinstance(o, dict)] or None
        counts["salvaged"] = 1 if items else 0
    if items is None:
        counts["empty" if _NONE_REPLY.fullmatch(body) else "unparsed"] = 1
        return [], counts
    if not items:
        counts["empty"] = 1
        return [], counts
    exact = {str(x): str(x) for x in labels}
    fold = {_folded(x): str(x) for x in labels}
    rows: list[Row] = []
    for item in items:
        if not isinstance(item, dict):
            counts["bad_item"] += 1
            continue
        raw = next((item[k] for k in LABEL_KEYS if k in item), "")
        label = exact.get(str(raw))
        if label is None and not strict:
            label = fold.get(_folded(raw))
            counts["folded"] += label is not None
        if label is None:
            counts["bad_label"] += 1
            continue
        start, end = _time(item, START_KEYS, strict), _time(item, END_KEYS, strict)
        if start is None and end is None:
            counts["bad_item"] += 1
            continue
        start = end if start is None else start
        end = start if end is None else end
        assert start is not None and end is not None
        if end < start:
            counts["bad_order"] += 1
            continue
        first, last = round(start * NS_PER_S), round(end * NS_PER_S)
        kept = (min(max(first, 0), window_ns), min(max(last, 0), window_ns))
        if kept != (first, last):
            counts["clamped"] += 1
        if kept[1] <= kept[0] and label not in point_labels:
            counts["bad_order"] += 1
            continue
        rows.append((label, *kept))
    return rows, counts


def doubtful(
    rows: Sequence[Row], window_ns: int, step_ns: int, items: int, share: Fraction
) -> dict[str, list[tuple[int, int]]]:
    """Return where the `rows` of a window of `window_ns` look made up, as spans by sign.

    `RUNAWAY_LISTS`: all rows of one label, from the first to the last, if they are at least `items` and their lengths,
    and the times between their starts, each differ by at most `step_ns`, the reply's resolution.
    `WHOLE_WINDOW_ANSWERS`: each row that covers at least `share` of the window.
    """
    by_label: dict[str, list[tuple[int, int]]] = {}
    for label, start, end in sorted(rows, key=lambda row: row[1:]):
        by_label.setdefault(label, []).append((start, end))
    runaway = []
    for spans in by_label.values():
        lengths = [end - start for start, end in spans]
        gaps = [b[0] - a[0] for a, b in itertools.pairwise(spans)]
        if len(spans) >= items and all(max(v) - min(v) <= step_ns for v in (lengths, gaps)):
            runaway.append((spans[0][0], max(end for _, end in spans)))
    whole = [(start, end) for _, start, end in rows if end - start >= share * window_ns]
    return {RUNAWAY_LISTS: runaway, WHOLE_WINDOW_ANSWERS: whole}
