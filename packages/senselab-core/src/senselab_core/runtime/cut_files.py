"""Whether a sound or video file ends before its own header says it does."""

import os
import struct
from typing import BinaryIO, Final, NamedTuple

_NO_LENGTH: Final = (0x80000000, 0x100000000)
"""What a tool that pipes a wav writes before it knows the length is near one of these, some rounded down to whole
samples (sox 0x7FFFF000, arecord 0x7FFFFF00, lame 0x7FFFFFFF, ffmpeg 0xFFFFFFFF)."""
_NEAR: Final = 0x10000
"""A 32-bit wav length at most this far from one of `_NO_LENGTH` states nothing."""
_START: Final = frozenset({b"ftyp", b"wide", b"free", b"skip", b"pnot"})
_MEDIA: Final = frozenset({b"mdat", b"moov", b"moof"})
"""The boxes that hold an mp4's or mov's media and index: anything else at its end may be a trailer that is no box."""
_HEAD: Final = 8
"""The bytes of a chunk's or box's length and name."""
_LENGTH_ELSEWHERE: Final = 0xFFFFFFFF
"""The 32-bit length of an RF64 or BW64, whose `ds64` chunk holds the real one."""
_UNSET_64: Final = 0x7FFFFFFFFFFFFFFF
"""An RF64 or BW64 length from here on is one its writer left unset."""


class Cut(NamedTuple):
    """A file that ends too early: the bytes its header states and those it holds."""

    stated: int
    held: int


def cut(path: str | os.PathLike[str]) -> Cut | None:
    """Return what the wav, mp4, mov, mkv or webm file at `path` states and holds when it ends too early, else None.

    None is also any other file, one that states no length, and one that cannot be read. Only headers are read: up to
    the samples of a wav, each top-level box of an mp4 or mov, and the first segment of an mkv or webm.
    """
    try:
        with open(path, "rb") as file:
            held = os.fstat(file.fileno()).st_size
            stated = _stated(file, held)
    except OSError:
        return None
    return Cut(stated, held) if stated is not None and stated > held else None


def _stated(file: BinaryIO, held: int) -> int | None:
    """Return the size the header of `file`, of `held` bytes, states; None when it states none."""
    start = file.read(12)
    if start[:4] in (b"RIFF", b"RF64", b"BW64") and start[8:] == b"WAVE":
        return _wav(file, held)
    file.seek(0)
    if start[4:8] in _START | _MEDIA:
        return _boxes(file, held)
    return _segment(file) if start[:4] == b"\x1aE\xdf\xa3" else None


def _wav(file: BinaryIO, held: int) -> int | None:
    """Return where the samples of a wav, read up to its first chunk, end."""
    long_length = 0
    while len(head := file.read(_HEAD)) == _HEAD:
        (length,), at = struct.unpack("<I", head[4:]), file.tell()
        if head[:4] == b"ds64":
            long_length = int.from_bytes(file.read(16)[8:], "little")
        elif head[:4] == b"data":
            if length == _LENGTH_ELSEWHERE and long_length:
                length, unset = long_length, long_length >= _UNSET_64
            else:
                unset = any(abs(length - none) <= _NEAR for none in _NO_LENGTH)
            # some writers count the header in the length: then nothing is missing
            return at + length if held < length and not unset else None
        file.seek(at + length + length % 2)
    return None


def _boxes(file: BinaryIO, held: int) -> int | None:
    """Return where the first top-level box of an mp4 or mov that passes the end of the file ends."""
    end = 0
    while end < held and len(head := file.read(_HEAD)) == _HEAD:
        length = int.from_bytes(head[:4], "big")
        if length == 1:
            length = int.from_bytes(file.read(8), "big")
        if length < _HEAD:  # 0 is a box up to the end of the file; the others are no box
            return None
        end += length
        if end > held:
            return end if head[4:] in _MEDIA else None
        file.seek(end)
    return None


def _segment(file: BinaryIO) -> int | None:
    """Return where the first segment of an mkv or webm ends."""
    file.seek(4)
    header = _ebml_length(file)
    if header is None:
        return None
    file.seek(header + 4, os.SEEK_CUR)
    length = _ebml_length(file)
    return None if length is None else file.tell() + length


def _ebml_length(file: BinaryIO) -> int | None:
    """Return the EBML length at the position of `file`; None when it is the unknown one, or is missing."""
    first = file.read(1)
    if not first or not first[0]:
        return None
    more = 8 - first[0].bit_length()
    unknown = (1 << 7 * (more + 1)) - 1
    value = int.from_bytes(first + file.read(more), "big") & unknown
    return None if value == unknown else value
