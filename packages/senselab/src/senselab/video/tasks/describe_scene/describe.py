"""What the workers of `video.describe_scene` share: the frame of an item, the questions, and the outputs of a reply.

A backend gives a `Describer`, which answers one prompt with or without an image. Imports are stdlib, numpy,
`senselab_worker` and the frame reader.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import numpy
from senselab_worker.canonical import canonical_text
from senselab_worker.fake import injected
from senselab_worker.notes import validation

from senselab.item_faults import NOT_REQUESTED, per_item
from senselab.multimodal.frames import PyAvFrames, StubFrames
from senselab.video.tasks.describe_scene.reply import (
    DISTRACTIONS,
    LAYOUTS,
    NO_DISTRACTION,
    SCENE_COLUMNS,
    TILE_CHOICES,
    TILE_COLUMNS,
    InvalidReply,
    describe_prompt,
    parse,
    repair_prompt,
    scene_row,
    tile_row,
)
from senselab.video.tasks.rows import rows_wire

SHARED = ("senselab.video.tasks.describe_scene.describe", "senselab.video.tasks.describe_scene.reply")
"""This module and that of the reply, which both workers import."""
QWEN3_VL = "Qwen/Qwen3-VL-4B-Instruct"
INVALID, REPAIRED = "invalid_replies", "repaired"
"""The validation counts: replies that were no valid description, and 1 when the second one was."""


def absent(cause: str) -> dict[str, Any]:
    """Return the three outputs of a frame that has no description because of `cause`."""
    value = {"format": "absent@1.0", "cause_class": "content", "cause": cause, "source": None}
    return {"scene": value, "tiles": value, "notes": value}


class TooLong(Exception):  # noqa: N818 - the model's answer
    """The model refused a request as longer than its context."""


class Describer(Protocol):
    """A loaded vision-language model."""

    def reply(self, prompt: str, image: numpy.ndarray | None, max_new_tokens: int) -> str:
        """Return the greedy reply to `prompt` about `image`, `(height, width, 3)` RGB, or to `prompt` alone.

        Raises:
            TooLong: if the request does not fit the model's context.
        """


class StubDescriber:
    """The fake stack's model: a valid description that depends on the image's mean level only."""

    def reply(self, prompt: str, image: numpy.ndarray | None, max_new_tokens: int) -> str:  # noqa: ARG002 - as declared
        """Return a description of `image` with one tile."""
        level = 0 if image is None else int(image.mean())

        def one(values: Sequence[str]) -> str:
            return f'"{values[level % len(values)]}"'

        choices = ", ".join(f'"{name}": {one(values)}' for name, values in TILE_CHOICES.items())
        tile = (
            f'"camera_on": true, "n_people_visible": 1, "other_people_present": false, {choices}, '
            f'"distractions": [{one((*DISTRACTIONS, NO_DISTRACTION))}]'
        )
        return f'{{"layout": {one(LAYOUTS)}, "n_tiles": 1, "tiles": [{{{tile}}}], "notes": "level {level}"}}'


def messages(prompt: str, with_image: bool) -> list[dict[str, Any]]:
    """Return the chat that asks `prompt`, after an image when `with_image`."""
    image = [{"type": "image"}] if with_image else []
    return [{"role": "user", "content": [*image, {"type": "text", "text": prompt}]}]


def _described(
    model: Describer, image: numpy.ndarray, params: Mapping[str, Any], counts: dict[str, int]
) -> dict[str, Any] | str:
    """Return the description of `image`, or the cause it has none; an invalid reply is sent back once, as text."""
    template, limit = params["prompt"], int(params["max_new_tokens"])
    try:
        text = model.reply(describe_prompt(template), image, limit)
    except TooLong:
        return "too-long"
    try:
        return parse(text)
    except InvalidReply as error:
        counts[INVALID] += 1
        repair = repair_prompt(template, text, str(error))
    try:
        found = parse(model.reply(repair, None, limit))
    except (InvalidReply, TooLong):
        counts[INVALID] += 1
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
        line = frames.timeline(video)
        [image] = frames.pixels(video, numpy.zeros(1, dtype=numpy.int64), params["long_side_px"])
        counts = counted[str(item["id"])] = {INVALID: 0, REPAIRED: 0}
        found = _described(model, image, params, counts)
        if isinstance(found, str):
            return absent(found)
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
        notes = {"format": "text@1.0", "content": canonical_text(found["notes"])} if params["notes"] else NOT_REQUESTED
        return {"scene": scene, "tiles": tiles, "notes": notes}

    results = per_item(items, injected(params), describe)
    for item, result in zip(items, results, strict=True):
        if "outputs" in result:
            result["notes"] = [validation(backend, counted[str(item["id"])])]
    return results


def _units(names: Sequence[str]) -> list[tuple[str, str]]:
    return [(name, "1") for name in names]
