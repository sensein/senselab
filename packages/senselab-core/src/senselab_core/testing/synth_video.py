"""Deterministic synthetic video for tests: an uncompressed AVI of gradient frames and a tone."""

import atexit
import functools
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any, Final

import numpy

from senselab_core.kernel.media import Video
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime import video_io

AVI_WIDTH = 16
"""Frame width in pixels; a multiple of 4 keeps a 24-bit row free of padding."""
AVI_HEIGHT = 16
AVI_FPS = 25
"""Frames per second of a written file."""
AVI_AUDIO_RATE = 8000
"""Sampling rate of a written file's audio in Hz; a multiple of `AVI_FPS`, so each frame has whole samples."""
AVI_TONE_HZ = 440.0
AVI_BYTES_PER_PIXEL = 3
VIDEO_ALIGN = 4
"""The multiple a written file's side is rounded up to: a 24-bit AVI row is a whole number of 32-bit words."""
CONTRACT_FRAME_SPREAD = 4
"""How many frame counts the contract videos of a batch cycle through."""
PCM_BYTES: Final = 2  # invariant: bytes of one 16-bit PCM sample
PCM_FULL_SCALE = 2**15 - 1
AVI_AMPLITUDE = 0.5
BITMAP_INFO_HEADER_BYTES: Final = 40  # invariant: the size of a BITMAPINFOHEADER, a field of the AVI format
AVIF_HASINDEX = 0x10
AVIIF_KEYFRAME = 0x10
WAVE_FORMAT_PCM = 1


def _chunk(tag: bytes, body: bytes) -> bytes:
    return tag + struct.pack("<I", len(body)) + body + (b"\x00" if len(body) % 2 else b"")


def _list(kind: bytes, body: bytes) -> bytes:
    return _chunk(b"LIST", kind + body)


def _frame(index: int, seed: int, width: int, height: int) -> bytes:
    rows = (numpy.arange(width * height * AVI_BYTES_PER_PIXEL, dtype=numpy.uint32) + 7 * index + seed) % 256
    return rows.astype(numpy.uint8).tobytes()


def _tone(first: int, count: int) -> bytes:
    t = numpy.arange(first, first + count) / AVI_AUDIO_RATE
    wave = AVI_AMPLITUDE * numpy.sin(2 * numpy.pi * AVI_TONE_HZ * t)
    return numpy.round(wave * PCM_FULL_SCALE).astype("<i2").tobytes()


def avi_audio(frames: int) -> numpy.ndarray:
    """Return the `(1, samples)` float32 full-scale samples a decoder reads from the audio of `write_avi`."""
    pcm = numpy.frombuffer(_tone(0, frames * (AVI_AUDIO_RATE // AVI_FPS)), dtype="<i2")
    return (pcm.astype(numpy.float32) / numpy.float32(PCM_FULL_SCALE + 1))[None, :]


def write_avi(path: Path, *, frames: int, seed: int = 0, side: int = AVI_WIDTH, height: int | None = None) -> Path:
    """Write an AVI of `frames` 24-bit RGB frames and mono 16-bit audio of a tone, and return `path`.

    The video is `side` pixels wide (`AVI_WIDTH` by default, a multiple of 4) and as high unless `height` is given, at
    `AVI_FPS`; the audio is `AVI_AUDIO_RATE` Hz, each frame followed by its `AVI_AUDIO_RATE // AVI_FPS` samples. The
    bytes depend only on `frames`, `seed` (the frames' gradient phase), `side` and `height`.

    Raises:
        ValueError: if `frames` is below 1.
    """
    if frames < 1:
        raise ValueError(f"an AVI has at least one frame, got {frames}")
    per_frame = AVI_AUDIO_RATE // AVI_FPS
    height = side if height is None else height
    image = side * height * AVI_BYTES_PER_PIXEL
    main = struct.pack(
        "<14I",
        1_000_000 // AVI_FPS,
        0,
        0,
        AVIF_HASINDEX,
        frames,
        0,
        2,
        image,
        side,
        height,
        0,
        0,
        0,
        0,
    )
    video_header = struct.pack(
        "<4s4sIHHIIIIIIII4h",
        b"vids",
        b"DIB ",
        0,
        0,
        0,
        0,
        1,
        AVI_FPS,
        0,
        frames,
        image,
        0xFFFFFFFF,
        0,
        0,
        0,
        side,
        height,
    )
    video_format = struct.pack("<IiiHHIIiiII", BITMAP_INFO_HEADER_BYTES, side, height, 1, 24, 0, image, 0, 0, 0, 0)
    block = PCM_BYTES
    audio_header = struct.pack(
        "<4s4sIHHIIIIIIII4h",
        b"auds",
        b"\x00\x00\x00\x00",
        0,
        0,
        0,
        0,
        1,
        AVI_AUDIO_RATE,
        0,
        frames * per_frame,
        AVI_AUDIO_RATE,
        0xFFFFFFFF,
        block,
        0,
        0,
        0,
        0,
    )
    audio_format = struct.pack("<HHIIHH", WAVE_FORMAT_PCM, 1, AVI_AUDIO_RATE, AVI_AUDIO_RATE * block, block, 8 * block)
    header = _list(
        b"hdrl",
        _chunk(b"avih", main)
        + _list(b"strl", _chunk(b"strh", video_header) + _chunk(b"strf", video_format))
        + _list(b"strl", _chunk(b"strh", audio_header) + _chunk(b"strf", audio_format)),
    )
    movi = bytearray()
    index = bytearray()
    for n in range(frames):
        for tag, body in ((b"00db", _frame(n, seed, side, height)), (b"01wb", _tone(n * per_frame, per_frame))):
            index += tag + struct.pack("<III", AVIIF_KEYFRAME, 4 + len(movi), len(body))
            movi += _chunk(tag, body)
    body = b"AVI " + header + _list(b"movi", bytes(movi)) + _chunk(b"idx1", bytes(index))
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def synth_video(  # noqa: PLR0913 - the fields of `write_avi`, and whether to write
    path: Path, *, frames: int, seed: int = 0, write: bool = True, side: int = AVI_WIDTH, height: int | None = None
) -> Video:
    """Return the `Video` of an AVI of `frames` frames at `path`, written first unless `write` is False."""
    if write:
        write_avi(path, frames=frames, seed=seed, side=side, height=height)
    return video_io.open_video(path)


@functools.cache
def scratch_directory() -> Path:
    """Return a directory for synthetic videos, made on first use and removed at exit."""
    path = Path(tempfile.mkdtemp(prefix="senselab-video-"))
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


def contract_outputs() -> Path:
    """Return the directory a contract request names for a worker's output files, in `scratch_directory`."""
    path = scratch_directory() / "outputs"
    path.mkdir(exist_ok=True)
    return path


def contract_frames(digits: int) -> int:
    """Return the frame count of the contract video `digits` picks: one second and up to `CONTRACT_FRAME_SPREAD - 1`."""
    return AVI_FPS + digits % CONTRACT_FRAME_SPREAD


def contract_video(item: str, port: str, digits: int, side: int = AVI_WIDTH) -> dict[str, Any]:
    """Return the wire form of a synthetic video for `item` and `port`, its file in `scratch_directory`.

    `digits` picks its length, from one second to `CONTRACT_FRAME_SPREAD - 1` frames over it, and its pattern: items of
    one batch differ; a second is as long as the contract's spans are.
    `side` is its width and height in pixels.
    """
    frames = contract_frames(digits)
    path = scratch_directory() / f"{item}-{port}-{digits}-{side}.avi"
    return wire_form(synth_video(path, frames=frames, seed=digits, side=side))
