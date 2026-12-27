"""A file that ends before its header says it does is told from one that is whole or states no length."""

import struct
from pathlib import Path

import pytest
from senselab_core.runtime.cut_files import cut

pytestmark = pytest.mark.logic

SOUND = bytes(4000)
FMT = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 16000, 2, 16)


def _wav(length: int = len(SOUND), *, form: bytes = b"RIFF", long: int | None = None, extra: bytes = b"") -> bytes:
    """Return a wav of `SOUND` whose sound chunk states `length`, and `long` in the chunk of 64-bit lengths."""
    ds64 = b"" if long is None else b"ds64" + struct.pack("<IQQQI", 28, 0, long, 0, 0)
    return form + bytes(4) + b"WAVE" + ds64 + FMT + extra + b"data" + struct.pack("<I", length) + SOUND


def _box(kind: bytes, body: bytes, *, long: bool = False) -> bytes:
    size = len(body) + (16 if long else 8)
    return (struct.pack(">I", 1) + kind + struct.pack(">Q", size) if long else struct.pack(">I", size) + kind) + body


def _mkv(length: bytes) -> bytes:
    """Return an mkv of one empty header and a segment of `SOUND` that states the EBML `length`."""
    return b"\x1aE\xdf\xa3\x80" + b"\x18S\x80g" + length + SOUND


MP4 = _box(b"ftyp", b"isom") + _box(b"moov", bytes(100)) + _box(b"mdat", SOUND)
WHOLE = {
    "wav": _wav(),
    "wav with a chunk before the sound": _wav(extra=b"LIST" + struct.pack("<I", 3) + bytes(4)),
    "wav with a chunk after the sound": _wav() + b"id3 " + struct.pack("<I", 4) + bytes(4),
    "rf64": _wav(0xFFFFFFFF, form=b"RF64", long=len(SOUND)),
    "bw64": _wav(0xFFFFFFFF, form=b"BW64", long=len(SOUND)),
    "mp4": MP4,
    "mp4 of long boxes": _box(b"ftyp", b"isom") + _box(b"mdat", SOUND, long=True) + _box(b"moov", bytes(100)),
    "fragmented mp4": MP4 + _box(b"moof", bytes(50)) + _box(b"mdat", SOUND),
    "mkv": _mkv(struct.pack(">Q", len(SOUND) | 1 << 56)),
}


def _file(directory: Path, data: bytes) -> Path:
    path = directory / "file"
    path.write_bytes(data)
    return path


@pytest.mark.parametrize("name", WHOLE)
def test_a_cut_file_is_told_from_the_whole_one(tmp_path: Path, name: str) -> None:
    """Whole it is none; without its second half it states what the whole one held."""
    data = WHOLE[name]
    assert cut(_file(tmp_path, data)) is None
    found = cut(_file(tmp_path, data[: len(data) // 2]))
    assert found is not None and found.held == len(data) // 2 < found.stated <= len(data)


@pytest.mark.parametrize(
    "data",
    [
        *(_wav(n) for n in (0, 0x7FFFEFFD, 0x7FFFF000, 0x7FFFFF00, 0x7FFFFFFF, 0x80000000, 0xFFFFFFD4, 0xFFFFFFFF)),
        _wav(0xFFFFFFFF, form=b"RF64", long=0),
        _wav(0xFFFFFFFF, form=b"RF64", long=2**64 - 1),
        _mkv(b"\x01" + b"\xff" * 7),
        _mkv(b"\xff"),
        _box(b"ftyp", b"isom") + struct.pack(">I", 0) + b"mdat" + SOUND,
    ],
)
def test_a_length_left_unset_states_nothing(tmp_path: Path, data: bytes) -> None:
    """What tools write that pipe a wav, unset 64-bit lengths, a live mkv, and a last box without a size."""
    assert cut(_file(tmp_path, data)) is None


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"RIFF",
        _wav()[:30],
        _wav(len(SOUND) + 44),
        MP4 + b"\x7f\xff\xff\xffsefd and more",
        MP4[:6],
        b"\x1aE\xdf\xa3",
        b"OggS" + bytes(50),
        b"\x00" * 40,
    ],
    ids=[
        "empty",
        "start alone",
        "no sound chunk",
        "header counted",
        "trailer",
        "short box",
        "ebml",
        "other",
        "zeros",
    ],
)
def test_what_is_no_cut_file_is_not_called_one(tmp_path: Path, data: bytes) -> None:
    """A header that does not read, a wav length that counts its header, a trailer that is no box, another format."""
    assert cut(_file(tmp_path, data)) is None


@pytest.mark.parametrize(
    ("length", "stated"),
    [
        (0x7FFEFFFF, True),
        (0x7FFF0000, False),
        (0x80010000, False),
        (0x80010001, True),
        (0xFFFEFFFF, True),
        (0xFFFF0000, False),
    ],
)
def test_a_long_wav_that_was_cut_is_seen_except_near_2_and_4_gib(tmp_path: Path, length: int, stated: bool) -> None:
    """Between the two, where a tool writes what it does not know, a length is a length."""
    assert (cut(_file(tmp_path, _wav(length))) is not None) is stated


def test_a_file_that_is_not_there_is_none(tmp_path: Path) -> None:
    """The check raises nothing: reading the file for the run does."""
    assert cut(tmp_path / "missing.wav") is None
