"""The clips the runtime handed out: for a span of a source's bytes, the frames roots a worker digested it to.

`call.bind_input` binds a clip only when its record is here. A record is an empty file under senselab's cache root,
`2x/clip-roots/<content>/<start_ns>-<end_ns>/<root>`; one span may hold the roots of several digest definitions.
"""

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeGuard

from senselab_worker.faults import UnsupportedInput
from senselab_worker.files import VIDEO_FORMAT

from senselab_core.kernel.declare import BackendSpec
from senselab_core.kernel.media import Video
from senselab_core.runtime import storage
from senselab_core.runtime.revision import cache_root

__all__ = ["record", "record_clips", "recorded", "refuse_unread"]

RECORDS = ("2x", "clip-roots")
"""The directory of the records under the cache root."""
Span = tuple[int, int]
_ROOT = re.compile(r"[0-9a-f]{64}")
"""A record's name: the root."""


def _path(content: str, span: Span, root: str) -> Path:
    return cache_root().joinpath(*RECORDS, content, f"{int(span[0])}-{int(span[1])}", root)


def recorded(content: str, span: Span, root: str) -> bool:
    """Return whether `span` of the bytes whose content root is `content` is recorded as digesting to `root`."""
    return _path(content, span, root).is_file()


def record(content: str, span: Span, root: str) -> None:
    """Record that `span` of the bytes of content root `content` digests to `root`."""
    final = _path(content, span, root)
    if final.is_file():
        return
    with storage.StorageDir.open_root(final.parent, create=True) as holder:
        holder.publish(final.name, b"", grammar=_ROOT)


def record_clips(outputs: Mapping[str, object]) -> None:
    """Record each clip that `outputs` holds, by port, as a wire form or in a list of them."""
    for value in outputs.values():
        for form in value if isinstance(value, list) else [value]:
            if _is_clip(form):
                span = form["span"]
                record(form["stamp"]["content"], (span["start_ns"], span["end_ns"]), form["frames_root"])


def _is_clip(form: object) -> TypeGuard[Mapping[str, Any]]:
    return isinstance(form, Mapping) and form.get("format") == VIDEO_FORMAT and form.get("span") is not None


def refuse_unread(backend: BackendSpec, values: Mapping[str, object]) -> None:
    """Refuse the input values of a call to `backend` if one holds a clip and the backend does not read clips.

    A clip is found anywhere in a value: bare, in a gathered list or nested in a mapping.

    Raises:
        UnsupportedInput: naming the backend, the port and the composition that reads a clip's source instead.
    """
    if backend.reads_clips:
        return
    for port, value in values.items():
        pending = [value]
        while pending:
            node = pending.pop()
            if (isinstance(node, Video) and node.span is not None) or _is_clip(node):
                raise UnsupportedInput(
                    f"backend {backend.name!r} of {backend.task!r} does not read clips (input {port!r} holds a "
                    "`Video` with a span): give it the clip's source `Video`, then crop its result by the clip's spans "
                    "with `signal.crop`"
                )
            if isinstance(node, Mapping):
                pending.extend(node.values())
            elif isinstance(node, list | tuple):
                pending.extend(node)
