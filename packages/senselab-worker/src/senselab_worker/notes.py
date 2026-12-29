"""The notes of an item's result, `{"outputs": ..., "notes": [...]}`: what a backend left out, repaired or read."""

from collections.abc import Mapping, Sequence
from typing import Any

from senselab_worker.faults import classify, wire_text


def unplaced(segment: int, backend: str, exc: BaseException) -> dict[str, Any]:
    """Return the note that segment `segment` of an item was left without spans by `backend`, because of `exc`.

    It holds the segment's index, the backend's name, the fault class of `exc` and its message as wire text.
    """
    return {"segment": segment, "backend": backend, "fault": classify(exc).value, "message": wire_text(str(exc))}


def validation(
    backend: str, counts: dict[str, int], spans_ns: Mapping[str, Sequence[tuple[int, int]]] | None = None
) -> dict[str, Any]:
    """Return the note of what `backend` counted while validating an item's model reply, `counts` by name.

    `spans_ns` says where in the item: the `[start, end)` spans of a count, in ns from the item's start.
    """
    spans = {str(k): [[int(start), int(end)] for start, end in v] for k, v in (spans_ns or {}).items() if v}
    note: dict[str, Any] = {"backend": backend, "counts": {str(k): int(v) for k, v in counts.items()}}
    return {**note, "spans_ns": spans} if spans else note


def decoded(stream: int, picture: bool, decoder: str, version: str) -> dict[str, Any]:
    """Return the note that an item is sound stream `stream` of its container, read by `version` of `decoder`.

    `picture` is whether the container has a moving picture too; a cover is none.
    """
    return {"stream": int(stream), "picture": bool(picture), "decoder": decoder, "version": version}


def language(
    backend: str, language_from: str, languages: Sequence[str], probabilities: Sequence[float] = ()
) -> dict[str, Any]:
    """Return the note of how the language of an item came about when its call named none.

    `backend` detected `languages` (`language_from` is `detected`) or assumed the one they hold (`assumed`).
    It is `not-stated` when the languages of the model that read the item, which is in the one they hold, are not known.
    `probabilities` holds the greatest one of each detected language, when the model gives it.
    """
    note: dict[str, Any] = {
        "backend": backend,
        "language_from": language_from,
        "languages": [str(c) for c in languages],
    }
    return {**note, "probabilities": [round(float(p), 4) for p in probabilities]} if probabilities else note
