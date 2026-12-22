"""A read-only file served only from chunks whose digest is recorded."""

import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, BinaryIO, TypeVar

from senselab_worker.faults import ContentFault
from senselab_worker.hashing import chunk_digest, content_root

__all__ = ["ChunkChecked", "ChunkMismatch", "through_checked", "verified_file"]

T = TypeVar("T")


class ChunkMismatch(ContentFault):
    """A chunk of a file differs from its recorded digest."""


class ChunkChecked:
    """A read-only binary file over `fd` that serves bytes only from chunks whose digest `chunks` records.

    Each chunk a read touches is read whole by `os.pread`, hashed and compared before any of its bytes is served.
    Two chunks are kept: the one read last, and the one the last seek landed in, which a decoder searching for a
    frame returns to; so `readinto` and `read(size)` hold two chunks at most. `read()` returns the rest of the file
    as one `bytes`, for a reader that parses a whole file. A chunk that differs ends the read short and is held in
    `stale`, since a decoder's callback cannot raise through it. `mismatch` builds that fault from its message.
    """

    def __init__(  # noqa: PLR0913 - the descriptor, the chunk grid, the path named in a fault and the fault type
        self,
        fd: int,
        size: int,
        chunk_size: int,
        chunks: Sequence[str],
        path: object,
        mismatch: Callable[[str], ContentFault] = ChunkMismatch,
    ) -> None:
        """Serve the `size`-byte file open at `fd` against `chunks`, its digests on a `chunk_size` grid."""
        self._fd, self._size, self._chunk_size, self._chunks_digests = fd, size, chunk_size, tuple(chunks)
        self._path, self._mismatch = path, mismatch
        self._pos = 0
        self._chunks: dict[int, bytes] = {}
        self._anchor = 0
        self.stale: ContentFault | None = None

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        """Move to `offset` from the start, the position or the end, and return the new position."""
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self._pos, os.SEEK_END: self._size}[whence]
        target = max(base + offset, 0)
        if target != self._pos:
            self._anchor = target // self._chunk_size
        self._pos = target
        return self._pos

    @property
    def held(self) -> int:
        """How many verified chunks are kept."""
        return len(self._chunks)

    def tell(self) -> int:
        """Return the current position."""
        return self._pos

    def read(self, size: int = -1) -> bytes:
        """Return up to `size` bytes, the rest of the file when negative, held whole; short only when stale."""
        want = self._size - self._pos if size < 0 else size
        buffer = bytearray(max(want, 0))
        return bytes(buffer[: self.readinto(memoryview(buffer))])

    def readinto(self, buffer: memoryview) -> int:
        """Fill `buffer` from the current position and return the bytes written; short only at the end or when stale."""
        view = memoryview(buffer).cast("B")
        done = 0
        while done < len(view) and self._pos < self._size and self.stale is None:
            index, offset = divmod(self._pos, self._chunk_size)
            try:
                chunk = self._verified(index)
            except ChunkMismatch as exc:
                self.stale = self._mismatch(str(exc))
                break
            take = min(len(view) - done, len(chunk) - offset)
            view[done : done + take] = chunk[offset : offset + take]
            done += take
            self._pos += take
        return done

    def _verified(self, index: int) -> bytes:
        if index not in self._chunks:
            size = self._chunk_size
            parts: list[bytes] = []
            while (got := sum(map(len, parts))) < size and (part := os.pread(self._fd, size - got, index * size + got)):
                parts.append(part)
            chunk = b"".join(parts)
            if chunk_digest(chunk) != self._chunks_digests[index]:
                raise ChunkMismatch(f"{self._path} changed since it was opened: chunk {index} differs")
            self._chunks = {i: c for i, c in self._chunks.items() if i == self._anchor}
            self._chunks[index] = chunk
        return self._chunks[index]


@contextmanager
def verified_file(video: Mapping[str, Any]) -> Iterator[ChunkChecked]:
    """Yield the file of a `video@3.0` wire form as a read that serves only chunks matching its stamp.

    Raises:
        ContentFault: if the file cannot be read, or differs from the stamp in size, mtime, inode or chunk list.
    """
    path, stamp = video["source"], video["stamp"]
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError as exc:
        raise ContentFault(f"{path} cannot be read: {exc.strerror or exc}") from exc
    try:
        st = os.fstat(fd)
        recorded = (stamp["size"], stamp["mtime_ns"], stamp["inode"])
        rooted = content_root(stamp["chunk_size"], stamp["chunks"]) == stamp["content"]
        if (st.st_size, st.st_mtime_ns, st.st_ino) != recorded or not rooted:
            raise ContentFault(f"{path} changed since it was opened")
        yield ChunkChecked(fd, stamp["size"], stamp["chunk_size"], stamp["chunks"], path)
    finally:
        os.close(fd)


def through_checked(video: Mapping[str, Any], read: Callable[[BinaryIO], T]) -> T:
    """Return `read(file)` over the video's checked file; a chunk that differs is the fault, not the decoder's error."""
    with verified_file(video) as checked:
        try:
            found = read(checked)  # type: ignore[arg-type]
        except Exception:
            if checked.stale is None:
                raise
            raise checked.stale from None
        if checked.stale is not None:
            raise checked.stale
    return found
