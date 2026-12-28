"""Deterministic synthetic video for tests: an uncompressed AVI of gradient frames and a tone."""

import atexit
import functools
import shutil
import struct
import tempfile
from collections.abc import Collection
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


def _frame(index: int, seed: int, pixels: int) -> bytes:
    rows = (numpy.arange(pixels * AVI_BYTES_PER_PIXEL, dtype=numpy.uint32) + 7 * index + seed) % 256
    return rows.astype(numpy.uint8).tobytes()


def _tone(first: int, count: int, rate: int = AVI_AUDIO_RATE, channels: int = 1, hz: float = AVI_TONE_HZ) -> bytes:
    t = numpy.arange(first, first + count).repeat(channels) / rate
    wave = AVI_AMPLITUDE * numpy.sin(2 * numpy.pi * hz * t)
    return numpy.round(wave * PCM_FULL_SCALE).astype("<i2").tobytes()


def avi_audio(frames: int) -> numpy.ndarray:
    """Return the `(1, samples)` float32 full-scale samples a decoder reads from the audio of `write_avi`."""
    pcm = numpy.frombuffer(_tone(0, frames * (AVI_AUDIO_RATE // AVI_FPS)), dtype="<i2")
    return (pcm.astype(numpy.float32) / numpy.float32(PCM_FULL_SCALE + 1))[None, :]


def _audio_stream(samples: int, rate: int, channels: int) -> bytes:
    """Return the `strl` list of `samples` 16-bit samples of each of `channels` at `rate` Hz."""
    block = PCM_BYTES * channels
    audio_header = struct.pack(
        "<4s4sIHHIIIIIIII4h",
        b"auds",
        b"\x00\x00\x00\x00",
        0,
        0,
        0,
        0,
        1,
        rate,
        0,
        samples,
        rate,
        0xFFFFFFFF,
        block,
        0,
        0,
        0,
        0,
    )
    audio_format = struct.pack("<HHIIHH", WAVE_FORMAT_PCM, channels, rate, rate * block, block, 8 * PCM_BYTES)
    return _list(b"strl", _chunk(b"strh", audio_header) + _chunk(b"strf", audio_format))


def _header(frames: int, fps: int, size: tuple[int, int], sound: tuple[int, int] | None) -> bytes:
    """Return the `hdrl` list of an AVI of `frames` frames of `size`, width and height, at `fps`.

    `sound` is the rate and the channels of its audio, None for a file without.
    """
    width, height = size
    image = width * height * AVI_BYTES_PER_PIXEL
    main = struct.pack(
        "<14I",
        1_000_000 // fps,
        0,
        0,
        AVIF_HASINDEX,
        frames,
        0,
        2 if sound else 1,
        image,
        width,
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
        fps,
        0,
        frames,
        image,
        0xFFFFFFFF,
        0,
        0,
        0,
        width,
        height,
    )
    video_format = struct.pack("<IiiHHIIiiII", BITMAP_INFO_HEADER_BYTES, width, height, 1, 24, 0, image, 0, 0, 0, 0)
    streams = [_list(b"strl", _chunk(b"strh", video_header) + _chunk(b"strf", video_format))]
    if sound:
        rate, channels = sound
        streams.append(_audio_stream(frames * (rate // fps), rate, channels))
    return _list(b"hdrl", _chunk(b"avih", main) + b"".join(streams))


def write_avi(  # noqa: PLR0913 - one argument per property of the synthetic video
    path: Path,
    *,
    frames: int,
    seed: int = 0,
    side: int = AVI_WIDTH,
    height: int | None = None,
    fps: int = AVI_FPS,
    sound: bool = True,
    dropped: Collection[int] = (),
    audio_rate: int = AVI_AUDIO_RATE,
    audio_channels: int = 1,
    tone_hz: float = AVI_TONE_HZ,
) -> Path:
    """Write an AVI of `frames` 24-bit RGB frames and 16-bit audio of a tone, and return `path`.

    The video is `side` pixels wide (a multiple of 4) and `height` high (`side` when None), at `fps`; the audio has
    `audio_rate` Hz and the same tone of `tone_hz` in each of `audio_channels`, each frame followed by its
    samples. Without `sound` there is no audio stream. The frames numbered in `dropped` are left out and those after
    them keep their times, so the frame rate is uneven. The bytes depend only on the arguments; `seed` is the frames'
    gradient phase.

    Raises:
        ValueError: if `frames` is below 1, or `audio_rate` is no multiple of `fps`.
    """
    if frames < 1:
        raise ValueError(f"an AVI has at least one frame, got {frames}")
    if audio_rate % fps:
        raise ValueError(f"fps divides the sampling rate of the audio, {audio_rate}, got {fps}")
    per_frame, height = audio_rate // fps, side if height is None else height
    header = _header(frames, fps, (side, height), (audio_rate, audio_channels) if sound else None)
    movi = bytearray()
    index = bytearray()
    for n in range(frames):
        chunks = [(b"00db", b"" if n in dropped else _frame(n, seed, side * height))]
        if sound:
            chunks.append((b"01wb", _tone(n * per_frame, per_frame, audio_rate, audio_channels, tone_hz)))
        for tag, body in chunks:
            index += tag + struct.pack("<III", AVIIF_KEYFRAME, 4 + len(movi), len(body))
            movi += _chunk(tag, body)
    body = b"AVI " + header + _list(b"movi", bytes(movi)) + _chunk(b"idx1", bytes(index))
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def sound_form(path: Path) -> tuple[int, int] | None:
    """Return the sampling rate and the channels the header of a `write_avi` file says, None for one without sound."""
    _, stream, rest = path.read_bytes().partition(b"auds")
    if not stream:
        return None
    channels, rate = struct.unpack_from("<HI", rest.partition(b"strf")[2], 6)
    return rate, channels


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
