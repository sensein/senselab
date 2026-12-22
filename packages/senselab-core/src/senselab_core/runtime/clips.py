"""The clips the runtime handed out: for a span of a source's bytes, the frames root a worker digested it to.

`call.bind_input` binds a clip only when its record is here. A record is a file under senselab's cache root,
`2x/clips/<content>/<start_ns>-<end_ns>`, holding the root; it is written once and never changes.
"""

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeGuard

from senselab_worker.faults import ContentFault
from senselab_worker.files import VIDEO_FORMAT

from senselab_core.runtime import storage
from senselab_core.runtime.revision import cache_root

__all__ = ["record", "record_clips", "recorded"]

RECORDS = ("2x", "clips")
"""The directory of the records under the cache root."""
Span = tuple[int, int]
_NAME = re.compile(r"[0-9]+-[0-9]+")
"""A record's name: the span's start and end in ns."""


def _path(content: str, span: Span) -> Path:
    return cache_root().joinpath(*RECORDS, content, f"{int(span[0])}-{int(span[1])}")


def recorded(content: str, span: Span) -> str | None:
    """Return the root recorded for `span` of the bytes whose content root is `content`, or None."""
    try:
        return _path(content, span).read_text("ascii")
    except (OSError, ValueError):
        return None


def record(content: str, span: Span, root: str) -> None:
    """Record that `span` of the bytes of content root `content` digests to `root`.

    Raises:
        ContentFault: the span is already recorded under another root.
    """
    final = _path(content, span)
    if recorded(content, span) == root:
        return
    with storage.StorageDir.open_root(final.parent, create=True) as holder:
        if not holder.publish(final.name, root.encode("ascii"), grammar=_NAME) and recorded(content, span) != root:
            raise ContentFault(f"span {list(span)} of the bytes {content[:12]} is recorded under another frames root")


def record_clips(outputs: Mapping[str, object]) -> None:
    """Record each clip that `outputs` holds, by port, as a wire form or in a list of them.

    Raises:
        ContentFault: as `record`.
    """
    for value in outputs.values():
        for form in value if isinstance(value, list) else [value]:
            if _is_clip(form):
                span = form["span"]
                record(form["stamp"]["content"], (span["start_ns"], span["end_ns"]), form["frames_root"])


def _is_clip(form: object) -> TypeGuard[Mapping[str, Any]]:
    return isinstance(form, Mapping) and form.get("format") == VIDEO_FORMAT and form.get("span") is not None
