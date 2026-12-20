"""A read-only file that serves bytes only from chunks whose digest is recorded."""

import os
from pathlib import Path

import pytest
from senselab_worker.chunked import ChunkChecked, ChunkMismatch
from senselab_worker.faults import ContentFault
from senselab_worker.hashing import content_identity

CHUNK = 4


def _open(path: Path, chunks: list[str]) -> tuple[int, ChunkChecked]:
    fd = os.open(path, os.O_RDONLY)
    return fd, ChunkChecked(fd, path.stat().st_size, CHUNK, tuple(chunks), path)


@pytest.mark.logic
def test_serves_every_byte_of_a_file_whose_chunks_match(tmp_path: Path) -> None:
    """Reads across chunk boundaries return the file's bytes, at any offset."""
    p = tmp_path / "f.bin"
    p.write_bytes(bytes(range(10)))
    fd, checked = _open(p, content_identity(p, chunk_size=CHUNK)["chunks"])
    try:
        assert checked.read() == bytes(range(10))
        checked.seek(3)
        assert checked.read(4) == bytes([3, 4, 5, 6])
        assert checked.seek(-2, os.SEEK_END) == 8 and checked.read(5) == bytes([8, 9])
        assert checked.stale is None
    finally:
        os.close(fd)


@pytest.mark.logic
def test_a_chunk_that_differs_ends_the_read_short_and_is_held(tmp_path: Path) -> None:
    """A rewritten chunk is never served: the read stops before it and `stale` names it as a content fault."""
    p = tmp_path / "f.bin"
    p.write_bytes(bytes(range(10)))
    chunks = content_identity(p, chunk_size=CHUNK)["chunks"]
    p.write_bytes(bytes(range(4)) + b"\xff" + bytes(range(5, 10)))
    fd, checked = _open(p, chunks)
    try:
        assert checked.read() == bytes(range(4))
        assert isinstance(checked.stale, ChunkMismatch) and isinstance(checked.stale, ContentFault)
        assert "chunk 1" in str(checked.stale)
    finally:
        os.close(fd)


@pytest.mark.logic
def test_the_mismatch_type_is_the_callers(tmp_path: Path) -> None:
    """A caller states the fault a differing chunk raises."""

    class Mine(ContentFault):
        pass

    p = tmp_path / "f.bin"
    p.write_bytes(b"abcdefgh")
    chunks = content_identity(p, chunk_size=CHUNK)["chunks"]
    p.write_bytes(b"abcdXfgh")
    fd = os.open(p, os.O_RDONLY)
    try:
        checked = ChunkChecked(fd, 8, CHUNK, tuple(chunks), p, Mine)
        checked.read()
        assert type(checked.stale) is Mine
    finally:
        os.close(fd)


@pytest.mark.logic
def test_a_full_read_keeps_two_chunks_at_most(tmp_path: Path) -> None:
    """Reading a file in steps holds the chunk read last and the one a seek landed in, never the file."""
    p = tmp_path / "f.bin"
    p.write_bytes(bytes(range(40)))
    fd, checked = _open(p, content_identity(p, chunk_size=CHUNK)["chunks"])
    try:
        held = []
        while checked.read(1):
            held.append(checked.held)
        assert len(held) == 40 and max(held) <= 2
    finally:
        os.close(fd)
