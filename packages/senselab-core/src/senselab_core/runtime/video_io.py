"""Video files on disk: stamping a container's bytes, checking the stamp, and `open_video`.

`open_video` is the entry point for video from a file. Its streams are read by a `ContainerProber`; the default is
`senselab_worker.container.probe`, which needs the `av` package. No frame is decoded.
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import BinaryIO, Protocol

from senselab_worker import container
from senselab_worker.hashing import DEFAULT_CHUNK_SIZE, content_identity

from senselab_core.kernel.media import AudioStream, Video, VideoStream, streams_header
from senselab_core.kernel.signals import FileStamp, StaleSource, UndecodableSource
from senselab_core.runtime import stamping


def decoder() -> str:
    """Return the decoder `open_video` probes with, as an execution context records it: PyAV and its version."""
    version = container.library_version()
    return "pyav" if version is None else f"pyav {version}"


class ContainerProber(Protocol):
    """Reads the streams of a container file."""

    def __call__(self, file: BinaryIO) -> tuple[VideoStream | AudioStream, ...]:
        """Return the streams of the container open on `file`, read from its start.

        Raises:
            UndecodableSource: if it is not a container the prober reads.
        """
        ...


def probe_streams(file: BinaryIO) -> tuple[VideoStream | AudioStream, ...]:
    """Return the streams `senselab_worker.container.probe` reads from `file`.

    Raises:
        UndecodableSource: if PyAV cannot open it as a container.
        ModuleNotFoundError: if the `av` package is not installed.
    """
    try:
        found = container.probe(file)
    except container.NotAContainer as exc:
        raise UndecodableSource(str(exc)) from exc
    return tuple(VideoStream(**s) if s["kind"] == "video" else AudioStream(**s) for s in found)


class _Raw:
    """The `stamping.Codec` that hands the opened file itself to the reader."""

    @contextmanager
    def open(self, file: BinaryIO) -> Iterator[BinaryIO]:
        """Yield `file`."""
        yield file

    def probe(self, opened: BinaryIO) -> stamping.Probe:  # pragma: no cover - a stamp is taken by `stamp`
        """Refuse: a container is described by its streams."""
        raise NotImplementedError

    def default_channels(self, count: int) -> tuple[()]:  # pragma: no cover - a stamp is taken by `stamp`
        """Refuse: a container has no channels."""
        raise NotImplementedError


def stamp(
    path: str | os.PathLike[str],
    prober: ContainerProber = probe_streams,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[FileStamp, tuple[VideoStream | AudioStream, ...]]:
    """Read every byte of the file at `path` and its streams with `prober`; return its stamp and the streams.

    The stamp is remembered, so `check` of it at this path is an `os.stat`.

    Raises:
        StaleSource: if the file changed while it was read.
        UndecodableSource: if `prober` cannot read it.
        OSError: if it cannot be read.
    """
    with stamping.read(path, _Raw(), chunk_size) as (file, st, content):
        streams = prober(file)
    taken = FileStamp(
        size=st.st_size,
        mtime_ns=st.st_mtime_ns,
        inode=st.st_ino,
        device=st.st_dev,
        header=streams_header(streams),
        chunk_size=chunk_size,
        chunks=tuple(content["chunks"]),
        content=content["root"],
    )
    stamping.remember(path, taken, st.st_ctime_ns)
    return taken, streams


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


def open_video(path: str | os.PathLike[str], prober: ContainerProber = probe_streams) -> Video:
    """Open a video file lazily: its bytes are hashed once and its streams read; no frame is decoded.

    Its identity is its content identity, and the clock is named by it.

    Raises:
        StaleSource: if the file changed while it was read.
        UndecodableSource: if the file is not a container `prober` reads.
    """
    taken, streams = stamp(path, prober)
    return Video.from_stamp(os.fspath(path), taken, streams)
