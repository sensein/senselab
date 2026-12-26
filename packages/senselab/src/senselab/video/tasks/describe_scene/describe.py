"""What the workers of `video.describe_scene` share: the frame of an item, the questions, and the outputs of a reply.

A backend gives a `Describer`, which answers one prompt with or without an image. Imports are stdlib, numpy,
`senselab_worker` and the frame reader.
"""

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any, NamedTuple, Protocol

import numpy
from senselab_worker.canonical import canonical_text
from senselab_worker.fake import injected
from senselab_worker.notes import validation

from senselab.item_faults import NOT_REQUESTED, per_item
from senselab.multimodal.frames import PyAvFrames, StubFrames, rgb
from senselab.video.tasks.describe_scene.reply import (
    DISTRACTIONS,
    LAYOUTS,
    NO_DISTRACTION,
    SCENE_COLUMNS,
    TILE_CHOICES,
    TILE_COLUMNS,
    Contradiction,
    CutOff,
    InvalidReply,
    describe_prompt,
    limits_of,
    parse,
    repair_prompt,
    scene_row,
    tile_row,
)
from senselab.video.tasks.rows import rows_wire

SHARED = ("senselab.video.tasks.describe_scene.describe", "senselab.video.tasks.describe_scene.reply")
"""This module and that of the reply, which both workers import."""
QWEN3_VL = "Qwen/Qwen3-VL-4B-Instruct"
INVALID, REPAIRED, CUT_OFF = "invalid_replies", "repaired", "cut_off"
"""The validation counts: replies that were no valid description, 1 when the second one was, and replies that ended at
the token limit."""


def absent(cause: str) -> dict[str, Any]:
    """Return the wire form of an output without a value because of the content `cause`."""
    return {"format": "absent@1.0", "cause_class": "content", "cause": cause, "source": None}


class TooLong(Exception):  # noqa: N818 - the model's answer
    """The model refused a request as longer than its context."""


class Reply(NamedTuple):
    """A model's answer to one prompt: its text, and whether it ended at the token limit."""

    text: str
    cut_off: bool


class Describer(Protocol):
    """A loaded vision-language model."""

    def reply(self, prompt: str, image: numpy.ndarray | None, params: Mapping[str, Any]) -> Reply:
        """Return the greedy reply to `prompt` about `image`, `(height, width, 3)` RGB, or to `prompt` alone.

        `params` holds the task's params, of which the token limit and those of `limits_of` bound the reply.

        Raises:
            TooLong: if the request does not fit the model's context.
        """


class StubDescriber:
    """The fake stack's model: a valid description that depends on the image's mean level only."""

    def reply(self, prompt: str, image: numpy.ndarray | None, params: Mapping[str, Any]) -> Reply:  # noqa: ARG002
        """Return a description of `image` with one tile."""
        level = 0 if image is None else int(image.mean())

        def one(values: Sequence[str]) -> str:
            return f'"{values[level % len(values)]}"'

        choices = ", ".join(f'"{name}": {one(values)}' for name, values in TILE_CHOICES.items())
        tile = (
            f'"camera_on": true, "n_people_visible": 1, "other_people_present": false, {choices}, '
            f'"distractions": [{one((*DISTRACTIONS, NO_DISTRACTION))}]'
        )
        text = f'{{"layout": {one(LAYOUTS)}, "n_tiles": 1, "tiles": [{{{tile}}}], "notes": "level {level}"}}'
        return Reply(text, cut_off=False)


def messages(prompt: str, with_image: bool) -> list[dict[str, Any]]:
    """Return the chat that asks `prompt`, after an image when `with_image`."""
    image = [{"type": "image"}] if with_image else []
    return [{"role": "user", "content": [*image, {"type": "text", "text": prompt}]}]


def _described(
    model: Describer, image: numpy.ndarray, params: Mapping[str, Any], counts: dict[str, int]
) -> dict[str, Any] | str:
    """Return the description of `image`, or the cause it has none; an invalid reply is sent back once, as text.

    A reply that was cut off or is a `Contradiction` is not: a correction made without the frame would invent what is
    missing or pick a side.
    """
    template, limits = params["prompt"], limits_of(params)

    def asked(prompt: str, about: numpy.ndarray | None) -> tuple[str, dict[str, Any] | InvalidReply]:
        """Return the reply's text, and the description in it or why it holds none."""
        text, cut_off = model.reply(prompt, about, params)
        counts[CUT_OFF] += cut_off
        try:
            if cut_off:
                raise CutOff(f"cut off at {params['max_new_tokens']} tokens")
            return text, parse(text, limits)
        except InvalidReply as error:
            counts[INVALID] += 1
            return text, error

    try:
        text, found = asked(describe_prompt(template), image)
    except TooLong:
        return "too-long"
    if not isinstance(found, InvalidReply):
        return found
    if isinstance(found, CutOff | Contradiction):
        return "invalid-reply"
    try:
        _, found = asked(repair_prompt(template, text, str(found)), None)
    except TooLong:
        counts[INVALID] += 1
        return "invalid-reply"
    if isinstance(found, InvalidReply):
        return "invalid-reply"
    counts[REPAIRED] = 1
    return found


def describe_items(
    backend: str,
    model: Describer,
    frames: StubFrames | PyAvFrames,
    items: list[dict[str, Any]],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"scene", "tiles", "notes"}, "notes": [<validation>]}` per item, or its typed fault.

    `params` holds the task's params. Each item is asked alone.
    """
    counted: dict[str, dict[str, int]] = {}

    def describe(item: dict[str, Any]) -> dict[str, Any]:
        video = item["inputs"]["video"]
        images: list[numpy.ndarray] = []

        def see(index: int, t_ns: int, frame: Any, early_ns: Fraction) -> bool:  # noqa: ANN401, ARG001 - a `See`
            """Keep the first frame; the second one's time ends its span."""
            if index == 0:
                images.append(rgb(frame, params["long_side_px"]))
            return index == 0

        line = frames.visit(video, see)
        counts = counted[str(item["id"])] = {INVALID: 0, REPAIRED: 0, CUT_OFF: 0}
        found = _described(model, images[0], params, counts)
        if isinstance(found, str):
            return dict.fromkeys(("scene", "tiles", "notes"), absent(found))
        start = int(line.times_ns[0])
        end = int(line.times_ns[1]) if line.times_ns.size > 1 else line.end_ns
        clock, step, n = video["anchor"]["clock_id"], line.step_ns, len(found["tiles"])
        scene = rows_wire(
            [start], [end], numpy.zeros(1, dtype=numpy.int64), clock, step, _units(SCENE_COLUMNS), [scene_row(found)]
        )
        tiles = rows_wire(
            [start] * n,
            [end] * n,
            numpy.arange(n, dtype=numpy.int64),
            clock,
            step,
            _units(TILE_COLUMNS),
            [tile_row(t) for t in found["tiles"]],
        )
        return {"scene": scene, "tiles": tiles, "notes": _remark(found["notes"]) if params["notes"] else NOT_REQUESTED}

    results = per_item(items, injected(params), describe)
    for item, result in zip(items, results, strict=True):
        if "outputs" in result:
            result["notes"] = [validation(backend, counted[str(item["id"])])]
    return results


def _remark(text: str | None) -> dict[str, Any]:
    return absent("not-stated") if text is None else {"format": "text@1.0", "content": canonical_text(text)}


def _units(names: Sequence[str]) -> list[tuple[str, str]]:
    return [(name, "1") for name in names]
