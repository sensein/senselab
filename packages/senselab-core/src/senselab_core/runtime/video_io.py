"""Video files on disk: stamping a container's bytes, checking the stamp, and `open_video`.

`open_video` is the entry point for video from a file. It reads bytes only: no container library is loaded in the
caller's process, and the streams are read by the task that decodes the file, in its own env.
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import BinaryIO

from senselab_worker.hashing import DEFAULT_CHUNK_SIZE, content_identity

from senselab_core.kernel.media import Video, container_header
from senselab_core.kernel.signals import FileStamp, StaleSource
from senselab_core.runtime import stamping


class _Raw:
    """The `stamping.Codec` that hands the opened file itself to the reader."""

    @contextmanager
    def open(self, file: BinaryIO) -> Iterator[BinaryIO]:
        """Yield `file`."""
        yield file

    def probe(self, opened: BinaryIO) -> stamping.Probe:  # pragma: no cover - a stamp is taken by `stamp`
        """Refuse: a container is described by its bytes."""
        raise NotImplementedError

    def default_channels(self, count: int) -> tuple[()]:  # pragma: no cover - a stamp is taken by `stamp`
        """Refuse: a container has no channels."""
        raise NotImplementedError


def stamp(path: str | os.PathLike[str], *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> FileStamp:
    """Read every byte of the file at `path` and return its stamp.

    The stamp is remembered, so `check` of it at this path is an `os.stat`.

    Raises:
        StaleSource: if the file changed while it was read.
        OSError: if it cannot be read.
    """
    with stamping.read(path, _Raw(), chunk_size) as (_, st, content):
        pass
    taken = FileStamp(
        size=st.st_size,
        mtime_ns=st.st_mtime_ns,
        inode=st.st_ino,
        device=st.st_dev,
        header=container_header(),
        chunk_size=chunk_size,
        chunks=tuple(content["chunks"]),
        content=content["root"],
    )
    stamping.remember(path, taken, st.st_ctime_ns)
    return taken


def check(recorded: FileStamp, path: str | os.PathLike[str]) -> None:
    """Check that the file at `path` still has the stamp `recorded`.

    A stamp this process took from the file at `path` is checked by `os.stat` alone; any other is checked by reading
    the file in full and comparing its chunk digests.

    Raises:
        StaleSource: if the file differs from the stamp.
    """
    if stamping.checked_by_stat(recorded, path):
        return
    with open(path, "rb") as file:
        st = os.fstat(file.fileno())
        found = content_identity(file, chunk_size=recorded.chunk_size)
    if (st.st_size, st.st_mtime_ns, st.st_ino) != (recorded.size, recorded.mtime_ns, recorded.inode) or found[
        "root"
    ] != recorded.content:
        raise StaleSource(f"{path} changed since it was opened: recorded {recorded!r}")
    stamping.remember(path, recorded, st.st_ctime_ns)


def open_video(path: str | os.PathLike[str]) -> Video:
    """Open a video file lazily: its bytes are hashed once and nothing is decoded.

    Its path is made absolute, since a worker does not share the caller's directory. Its identity is its content
    identity, and the clock is named by it.

    Raises:
        StaleSource: if the file changed while it was read.
        OSError: if it cannot be read.
    """
    taken = stamp(path)
    return Video.from_stamp(os.path.abspath(path), taken)
