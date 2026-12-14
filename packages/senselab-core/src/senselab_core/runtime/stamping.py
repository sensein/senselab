"""File stamps: a file's stat fields, header and per-chunk content digests, taken and checked under any codec.

A `Codec` opens a file's bytes as a format (sound, table) and describes it. `stamp` and `check` are the one
implementation of taking and checking a `SourceStamp`; `verified` opens a file only through chunks a stamp holds.
`audio_io` and `series_io` supply the codecs.
"""

import os
import threading
from collections import OrderedDict
from collections.abc import Hashable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import BinaryIO, NamedTuple, Protocol, TypeVar

from senselab_worker.hashing import DEFAULT_CHUNK_SIZE, ContentId, chunk_digest, content_identity, content_root

from senselab_core.kernel.signals import ChannelInfo, SourceStamp, StaleSource

SOURCE_MEMO_ENTRIES = 65_536
"""How many (path, stamp) entries the per-process stamp memo keeps; the least recently used is evicted first."""

T = TypeVar("T")


class Probe(NamedTuple):
    """What a codec reads off an opened file: its frames, rate and channel count, and a digest of its header."""

    frames: int
    sampling_rate: float
    channels: int
    header: str


class Codec(Protocol[T]):
    """A file format a stamp is taken under."""

    def open(self, file: BinaryIO) -> AbstractContextManager[T]:
        """Open `file`, read from its start with `read` or `readinto`, `seek` and `tell`.

        Raises:
            UndecodableSource: if it is not in the format.
            OSError: if it cannot be read.
        """
        ...

    def probe(self, opened: T) -> Probe:
        """Describe what `open` returned."""
        ...

    def default_channels(self, count: int) -> tuple[ChannelInfo, ...]:
        """Return the channels a stamp records when none are given, for a file of `count` channels."""
        ...


class Memo:
    """A thread-safe mapping that keeps at most `maxsize` entries, evicting the least recently used.

    A miss is always safe: callers recompute what was evicted.
    """

    def __init__(self, maxsize: int) -> None:
        """Start empty, keeping at most `maxsize` (at least 1) entries."""
        if maxsize < 1:
            raise ValueError(f"a memo keeps at least one entry, got {maxsize}")
        self.maxsize = maxsize
        self._items: OrderedDict[Hashable, object] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Hashable) -> object | None:
        """Return the value held for `key`, marking it recently used, or `None`."""
        with self._lock:
            if key not in self._items:
                return None
            self._items.move_to_end(key)
            return self._items[key]

    def put(self, key: Hashable, value: object) -> None:
        """Hold `value` for `key`, evicting the least recently used entry beyond `maxsize`."""
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.maxsize:
                self._items.popitem(last=False)

    def clear(self) -> None:
        """Drop every entry; callers recompute on their next miss."""
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        """Return the number of entries held."""
        with self._lock:
            return len(self._items)


VERIFIED = Memo(SOURCE_MEMO_ENTRIES)
"""The ctime, by (path, stamp digest), of each file this process stamped; a stamp with one is checked by `os.stat`."""


def remember(path: str | os.PathLike[str], stamp: SourceStamp, ctime_ns: int) -> None:
    """Record the ctime of the file at `path` that `stamp` was verified against, so `check` of it is an `os.stat`."""
    VERIFIED.put((os.fspath(path), stamp.canonical_digest()), ctime_ns)


def _stat_fields(st: os.stat_result) -> tuple[int, int, int]:
    """Return the stat fields a stamp is checked by: size, mtime and inode; `st_dev` is numbered per host."""
    return st.st_size, st.st_mtime_ns, st.st_ino


def _stamped_fields(stamp: SourceStamp) -> tuple[int, int, int]:
    return stamp.size, stamp.mtime_ns, stamp.inode


@contextmanager
def read(
    path: str | os.PathLike[str], codec: Codec[T], chunk_size: int = DEFAULT_CHUNK_SIZE
) -> Iterator[tuple[T, os.stat_result, ContentId]]:
    """Open `path` once and yield what `codec` opens, the file's stat result and its content identity (read in full).

    Raises:
        StaleSource: if the file's stat fields changed while its content was read.
        UndecodableSource: if the codec cannot open it.
        OSError: if it cannot be read.
    """
    with open(path, "rb") as raw:
        st = os.fstat(raw.fileno())
        content = content_identity(raw, chunk_size=chunk_size)
        raw.seek(0)
        after = os.fstat(raw.fileno())
        if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (st.st_size, st.st_mtime_ns, st.st_ctime_ns):
            raise StaleSource(f"{path} changed while it was read")
        with codec.open(raw) as opened:
            yield opened, st, content


def stamp(
    path: str | os.PathLike[str],
    codec: Codec[T],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    channels: tuple[ChannelInfo, ...] | None = None,
) -> SourceStamp:
    """Open the file at `path` under `codec`, read every byte and its header, and return its current stamp.

    `chunk_size` is the grid its content is hashed on; `channels` the layout the stamp records (the codec's default
    for the file's channel count when None). The stamp is remembered, so `check` of it at this path is an `os.stat`.

    Raises:
        StaleSource: if the file changed while it was read.
        UndecodableSource: if the codec cannot open it.
        ValueError: if `channels` is not as many as the file's.
    """
    with read(path, codec, chunk_size) as (opened, st, content):
        probe = codec.probe(opened)
    if channels is not None and len(channels) != probe.channels:
        raise ValueError(f"{len(channels)} channels declared, {probe.channels} channels in the file")
    taken = SourceStamp(
        size=st.st_size,
        mtime_ns=st.st_mtime_ns,
        inode=st.st_ino,
        device=st.st_dev,
        frames=probe.frames,
        channels=codec.default_channels(probe.channels) if channels is None else channels,
        sampling_rate=probe.sampling_rate,
        header=probe.header,
        chunk_size=chunk_size,
        chunks=tuple(content["chunks"]),
        content=content["root"],
    )
    remember(path, taken, st.st_ctime_ns)
    return taken


def check(recorded: SourceStamp, path: str | os.PathLike[str], codec: Codec[T]) -> None:
    """Check that the file at `path` still has the stamp `recorded`.

    A stamp this process took from the file at `path` is checked by `os.stat` alone, its ctime included,
    so a rewrite that restores size and mtime is caught; any other stamp is checked as a decode checks it
    (`verified`), reading only the chunks the header lies in.

    Raises:
        StaleSource: if the file differs from the stamp.
    """
    ctime_ns = VERIFIED.get((os.fspath(path), recorded.canonical_digest()))
    if ctime_ns is not None:
        st = os.stat(path)
        if (*_stat_fields(st), st.st_ctime_ns) != (*_stamped_fields(recorded), ctime_ns):
            raise StaleSource(f"{path} changed since it was opened: recorded {recorded!r}")
        return
    with verified(path, recorded, codec) as (_, ctime_ns):
        pass
    remember(path, recorded, ctime_ns)


class _ChunkChecked:
    """A read-only binary file over `fd` that serves bytes only from chunks whose digest the stamp records.

    Each chunk a read touches is read whole by `os.pread`, hashed and compared before any of its bytes is served.
    Two chunks are kept: the one read last, and the one the last seek landed in, which a decoder searching for a
    frame returns to; so `readinto` and `read(size)` hold two chunks at most. `read()` returns the rest of the file
    as one `bytes`, for a codec that parses a whole file. A chunk that differs ends the read short and is held in
    `stale`, since the decoder's callback cannot raise through it.
    """

    def __init__(self, fd: int, stamp: SourceStamp, path: object) -> None:
        self._fd, self._stamp, self._path = fd, stamp, path
        self._pos = 0
        self._chunks: dict[int, bytes] = {}
        self._anchor = 0
        self.stale: StaleSource | None = None

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self._pos, os.SEEK_END: self._stamp.size}[whence]
        target = max(base + offset, 0)
        if target != self._pos:
            self._anchor = target // self._stamp.chunk_size
        self._pos = target
        return self._pos

    @property
    def held(self) -> int:
        """How many verified chunks are kept."""
        return len(self._chunks)

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        """Return up to `size` bytes, the rest of the file when negative, held whole; short only when stale."""
        want = self._stamp.size - self._pos if size < 0 else size
        buffer = bytearray(max(want, 0))
        return bytes(buffer[: self.readinto(memoryview(buffer))])

    def readinto(self, buffer: memoryview) -> int:
        view = memoryview(buffer).cast("B")
        done = 0
        while done < len(view) and self._pos < self._stamp.size and self.stale is None:
            index, offset = divmod(self._pos, self._stamp.chunk_size)
            try:
                chunk = self._verified(index)
            except StaleSource as exc:
                self.stale = exc
                break
            take = min(len(view) - done, len(chunk) - offset)
            view[done : done + take] = chunk[offset : offset + take]
            done += take
            self._pos += take
        return done

    def _verified(self, index: int) -> bytes:
        if index not in self._chunks:
            size = self._stamp.chunk_size
            parts: list[bytes] = []
            while (got := sum(map(len, parts))) < size and (part := os.pread(self._fd, size - got, index * size + got)):
                parts.append(part)
            chunk = b"".join(parts)
            if chunk_digest(chunk) != self._stamp.chunks[index]:
                raise StaleSource(f"{self._path} changed since it was opened: chunk {index} differs")
            self._chunks = {i: c for i, c in self._chunks.items() if i == self._anchor}
            self._chunks[index] = chunk
        return self._chunks[index]


@contextmanager
def verified(path: str | os.PathLike[str], stamp: SourceStamp, codec: Codec[T]) -> Iterator[tuple[T, int]]:
    """Open `path` under `codec` through `_ChunkChecked`, checked against `stamp`, and yield it with the file's ctime.

    The stat fields and header are checked against `stamp` and the stamp's content against the root of its chunk
    digests; every chunk read, by the header parse or in the body, is verified before it is decoded.

    Raises:
        StaleSource: if the file differs from `stamp` in its stat fields, its header or a chunk read, or the stamp's
            content is not the root of its chunks.
    """
    fd = os.open(path, os.O_RDONLY)
    try:
        st = os.fstat(fd)
        rooted = content_root(stamp.chunk_size, stamp.chunks) == stamp.content
        if _stat_fields(st) != _stamped_fields(stamp) or not rooted:
            raise StaleSource(f"{path} changed since it was opened: recorded {stamp!r}")
        checked = _ChunkChecked(fd, stamp, path)
        try:
            with codec.open(checked) as opened:  # type: ignore[arg-type]
                if codec.probe(opened).header != stamp.header:
                    raise StaleSource(f"{path} changed since it was opened: its header differs")
                yield opened, st.st_ctime_ns
        except Exception:
            if checked.stale is None:
                raise
        if checked.stale is not None:
            raise checked.stale
    finally:
        os.close(fd)
