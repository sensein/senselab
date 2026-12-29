"""Container files through PyAV: the streams of a file and the samples of one of its audio streams.

Imports are stdlib and numpy; `av` loads when a function first needs it. A source is a binary file open at its
start, so a caller can hand over a file whose reads it checks.
"""

import importlib
import itertools
import re
import struct
import sys
from collections.abc import Callable, Iterator, Mapping
from fractions import Fraction
from typing import Any, BinaryIO, NamedTuple

import numpy

from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

__all__ = [
    "Decoded",
    "MissingDecoder",
    "NotAContainer",
    "SEEKABLE",
    "SEEKABLE_FORMATS",
    "UnreadableContainer",
    "Window",
    "decodable",
    "decode_audio",
    "jitter_ns",
    "library_version",
    "load_av",
    "open_container",
    "probe",
    "streams",
    "streams_of",
    "ticks_ns",
    "unknown_streams",
]


class NotAContainer(ContentFault):
    """The file is not a container PyAV opens."""


class UnreadableContainer(NotAContainer):
    """The file's bytes are no container: FFmpeg found invalid data when it opened them."""


class MissingDecoder(ContentFault):
    """This build of FFmpeg has no decoder for the stream that is read; the file may be fine."""


class Decoded(NamedTuple):
    """The samples of an audio stream and their layout."""

    samples: numpy.ndarray
    """Float32 full-scale samples, `(channels, frames)`."""
    sampling_rate: float
    first_ns: int | None
    """The timestamp of the first frame on the container's timeline, None when frames carry none."""


def load_av() -> Any:  # noqa: ANN401 - the av module
    """Return the `av` module.

    Raises:
        ModuleNotFoundError: if `av` is not installed.
    """
    try:
        return importlib.import_module("av")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "reading a video container needs the `av` package; install it or run in the pyav env"
        ) from exc


def jitter_ns(sampling_rate: float, time_base: Fraction) -> Fraction:
    """Return how far a frame's timestamp may be from where its samples lie: a sample period plus a tick of `time_base`.

    A timestamp is the true time rounded to a tick, so it is off by up to a tick; the samples are placed to a sample.
    """
    return Fraction(NS_PER_S) / Fraction(sampling_rate) + Fraction(time_base) * NS_PER_S


def library_version() -> str | None:
    """Return the installed `av` version, or None when it is not installed."""
    try:
        return str(load_av().__version__)
    except ModuleNotFoundError:
        return None


def ticks_ns(ticks: int | None, time_base: Fraction | None) -> int | None:
    """Return `ticks` of `time_base` seconds as integer nanoseconds, rounded half to even; None when either is None."""
    if ticks is None or time_base is None:
        return None
    return round(Fraction(ticks) * Fraction(time_base) * NS_PER_S)


def open_container(av: Any, source: BinaryIO) -> Any:  # noqa: ANN401 - an av container
    """Return the container `av` opens on `source`.

    Raises:
        UnreadableContainer: if its bytes are no container.
        NotAContainer: if PyAV cannot open it for another cause.
    """
    try:
        return av.open(source)
    except av.error.InvalidDataError as exc:
        raise UnreadableContainer(f"not a container: {exc}") from exc
    except av.error.FFmpegError as exc:
        raise NotAContainer(f"not a container PyAV opens: {exc}") from exc


def _stream(av: Any, s: Any) -> dict[str, Any] | None:  # noqa: ANN401 - av objects
    """Return the plain form of stream `s`, or None for a kind a video does not hold."""
    if s.type not in {"video", "audio"}:
        return None
    context = s.codec_context
    base = {
        "index": s.index,
        "codec": None if context is None else context.name,
        "start_ns": ticks_ns(s.start_time, s.time_base) or 0,
        "duration_ns": ticks_ns(s.duration, s.time_base),
    }
    if s.type == "video":
        base["cover"] = bool(s.disposition & av.stream.Disposition.attached_pic)
    if context is None:
        return {**base, "kind": s.type}
    if s.type == "video":
        stated = next((r for r in (s.guessed_rate, s.base_rate, s.average_rate) if r), None)
        rate = None if stated is None else Fraction(stated.numerator, stated.denominator)
        return {
            **base,
            "kind": "video",
            "stored_width": context.width,
            "stored_height": context.height,
            "frame_rate": rate,
            "frames": s.frames or None,
        }
    return {
        **base,
        "kind": "audio",
        "sampling_rate": float(context.sample_rate),
        "channels": context.layout.nb_channels,
    }


_TURNS = {(0, 0, 0, 0): 0, (1, 0, 0, 1): 0, (0, -1, 1, 0): 90, (-1, 0, 0, -1): 180, (0, 1, -1, 0): 270}
"""The degrees counterclockwise a display matrix turns a frame, by the signs of its first two rows and columns.

One of zeros turns nothing, as FFmpeg reads it.
"""


def display_matrix(frame: Any) -> tuple[int, int, int, int] | None:  # noqa: ANN401 - a decoded video frame
    """Return the signs of the turn, the first two rows and columns, in the display matrix `frame` states, if any."""
    stated = frame.side_data.get("DISPLAYMATRIX")
    if stated is None:
        return None
    a, b, _, c, d, *_ = struct.unpack("=9i", bytes(stated))
    signs = [(v > 0) - (v < 0) for v in (a, b, c, d)]
    return signs[0], signs[1], signs[2], signs[3]


def rotation_of(matrix: tuple[int, int, int, int] | None) -> int | None:
    """Return the degrees counterclockwise, a multiple of 90, that show a stored frame as `matrix` states.

    0 without a matrix; None when it mirrors the frame or turns it by another angle.
    """
    return 0 if matrix is None else _TURNS.get(matrix)


def first_frame(av: Any, opened: Any, stream: Any) -> Any:  # noqa: ANN401 - av objects
    """Return the next frame that `stream` of `opened` decodes to, the first of a container just opened.

    None if it holds none or the next one does not decode.
    """
    try:
        return next(iter(opened.decode(stream)), None)
    except av.error.FFmpegError:
        return None


def _upright_size(av: Any, opened: Any, stream: Mapping[str, Any]) -> dict[str, int | None]:  # noqa: ANN401 - av objects
    """Return the rotation of a video `stream`'s first frame and the size of its upright frames, or None for each."""
    held = opened.streams[stream["index"]]
    frame = None if stream["cover"] else first_frame(av, opened, held)
    rotation = None if frame is None else rotation_of(display_matrix(frame))
    if rotation is None:
        return {"rotation": None, "width": None, "height": None}
    width, height = stream["stored_width"], stream["stored_height"]
    if rotation in {90, 270}:
        width, height = height, width
    return {"rotation": rotation, "width": width, "height": height}


def probe(source: BinaryIO) -> list[dict[str, Any]]:
    """Return the video and audio streams of the container open on `source`, as `streams` does, with upright sizes.

    One frame of a video stream is decoded for its `rotation`, the degrees counterclockwise that make its frames
    upright as the file states, and for the `width` and `height` of the upright frames. The three are None when no
    frame decodes, when the file states a mirroring or an angle that is no multiple of 90 degrees, and for an attached
    picture, such as a cover, which is not decoded.

    Raises:
        NotAContainer: if PyAV cannot open it.
        ModuleNotFoundError: if `av` is not installed.
    """
    av = load_av()
    with open_container(av, source) as opened:
        found = streams_of(opened)
        return [
            {**s, **_upright_size(av, opened, s)} if s["kind"] == "video" and s["codec"] is not None else s
            for s in found
        ]


def streams(source: BinaryIO) -> list[dict[str, Any]]:
    """Return the video and audio streams of the container open on `source`, as `streams_of` does.

    Raises:
        NotAContainer: if PyAV cannot open it.
        ModuleNotFoundError: if `av` is not installed.
    """
    with open_container(load_av(), source) as opened:
        return streams_of(opened)


def streams_of(opened: Any) -> list[dict[str, Any]]:  # noqa: ANN401 - an av container
    """Return the video and audio streams of the open container `opened`, each as plain fields; no frame is decoded.

    A stream with no start time starts at zero. A video stream's `stored_width` and `stored_height` are those of its
    frames as stored, before any rotation the file states. A stream that this build of FFmpeg has no decoder for has
    `codec` None and no field of its frames or samples: `decodable` refuses it where it is the one to read. `cover`
    says of a video stream whether it is an attached picture and no moving one.
    """
    av = load_av()
    return [found for s in opened.streams if (found := _stream(av, s)) is not None]


def decodable(stream: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return `stream`, a plain form of `streams_of`.

    Raises:
        MissingDecoder: if this build of FFmpeg has no decoder for it.
    """
    if stream["codec"] is None:
        raise MissingDecoder(
            f"stream {stream['index']}, of kind {stream['kind']}, has a codec that this build of FFmpeg cannot decode"
        )
    return stream


def unknown_streams(source: BinaryIO) -> list[int]:
    """Return the index of each stream of the container open on `source` of which FFmpeg does not know the kind.

    Such a one may be sound. Timecode, chapters and a camera's data have a kind of their own.

    Raises:
        NotAContainer: if PyAV cannot open it.
        ModuleNotFoundError: if `av` is not installed.
    """
    with open_container(load_av(), source) as opened:
        return [s.index for s in opened.streams if s.type == "unknown"]


def _frames(opened: Any, index: int) -> Iterator[Any]:  # noqa: ANN401 - an av container and its decoded frames
    """Yield the frames of stream `index` of `opened`.

    Raises:
        ContentFault: if one does not decode.
    """
    try:
        yield from opened.decode(opened.streams[index])
    except load_av().error.FFmpegError as exc:
        if isinstance(exc, MemoryError):
            raise
        raise ContentFault(f"stream {index} does not decode to its end: {exc}") from exc


Window = Callable[[int | None], tuple[int, int]]
"""Return the first sample wanted of a stream and the one after the last, given the timestamp of its first frame."""
SEEKABLE = re.compile(r"pcm_|(?:flac|alac)$")
"""The codecs whose frames each decode alone, to the same samples after a seek as in a whole decode."""
SEEKABLE_FORMATS = frozenset({"mov,mp4,m4a,3gp,3g2,mj2", "avi"})
"""FFmpeg's names of the containers in which a seek lands where the timestamps say: MP4 with its family, and AVI."""


def decode_audio(source: BinaryIO, index: int, window: Window | None = None) -> Decoded:
    """Return the samples of the audio stream `index` of the container open on `source`, in its rate and channels.

    Integer samples are divided by their full scale, as a sound file's are. A frame's timestamp may differ from the
    samples before it by `jitter_ns`: a sample period plus one tick of the frame's time base. `first_ns` is the first
    frame's timestamp.

    With `window` only the samples it names are kept, equal to those of the whole; there are fewer, or none, past the
    stream's end. A `SEEKABLE` codec in one of `SEEKABLE_FORMATS`, its timestamps whole samples, is read from a seek
    to the first of them. Any other is decoded from the stream's start. Nothing after the last is decoded, so no
    fault there is seen.

    Raises:
        NotAContainer: if PyAV cannot open it.
        ContentFault: if the stream does not decode, a timestamp jumps or overlaps by more than `jitter_ns`, the stream
            holds no samples, or after a seek it cannot be read from its start again.
        ModuleNotFoundError: if `av` is not installed.
    """
    av = load_av()
    with open_container(av, source) as opened:
        stream = opened.streams[index]
        rate = float(stream.codec_context.sample_rate)
        frames = _frames(opened, index)
        head = next(frames, None)
        if head is None:
            raise ContentFault(f"audio stream {index} holds no samples")
        first_ns = ticks_ns(head.pts, head.time_base)
        low, high = (0, sys.maxsize) if window is None else window(first_ns)
        held, frames = _reaching(opened, index, head, low) or (0, itertools.chain([head], frames))
        resampler = av.AudioResampler(format="fltp", layout=head.layout, rate=head.rate)
        parts: list[numpy.ndarray] = []
        for frame in frames:
            at = ticks_ns(frame.pts, frame.time_base)
            if at is not None:
                first_ns = at if first_ns is None else first_ns
                drift = abs(at - first_ns - Fraction(held) * NS_PER_S / Fraction(rate))
                if drift > jitter_ns(rate, frame.time_base):
                    raise ContentFault(f"audio stream {index} has a timestamp jump of {drift} ns after {held} samples")
            if held + frame.samples > low:
                for out in resampler.resample(frame):
                    parts.append(out.to_ndarray()[:, max(low - held, 0) : max(high - held, 0)])
                    held += out.samples
            else:
                held += frame.samples
            if held >= high:
                break
        if not parts:
            parts = [out.to_ndarray()[:, :0] for out in resampler.resample(head)]
        return Decoded(numpy.concatenate(parts, axis=1).astype(numpy.float32), rate, first_ns)


def _reaching(opened: Any, index: int, head: Any, low: int) -> tuple[int, Iterator[Any]] | None:  # noqa: ANN401
    """Return the frames of stream `index` from the one that holds sample `low` on, and its first sample.

    None when they are to be read on from the stream's first frame, `head`: it reaches `low`, its codec is not
    `SEEKABLE` or its container none of `SEEKABLE_FORMATS`, or its timestamps do not say which sample a frame starts
    at. Where a seek finds no such frame, as behind the cut of a file, they are the frames from `head` on.

    Raises:
        ContentFault: if the stream cannot be read from its start again.
    """
    context = opened.streams[index].codec_context
    exact = opened.format.name in SEEKABLE_FORMATS and SEEKABLE.match(context.name)
    if low < head.samples or head.pts is None or not exact:
        return None
    ticks = 1 / (Fraction(head.time_base) * Fraction(context.sample_rate))
    if ticks.denominator != 1:
        return None
    found = _sought(opened, index, head, int(ticks), low) or _sought(opened, index, head, int(ticks), 0)
    if found is None:
        raise ContentFault(f"audio stream {index} cannot be read from its start again after a seek")
    return found


def _sought(opened: Any, index: int, head: Any, ticks: int, low: int) -> tuple[int, Iterator[Any]] | None:  # noqa: ANN401
    """Return the frames after a seek to sample `low` and the sample they start at; None if it is not `low` or before.

    A sample is `ticks` of the stream's time base, the first that of `head`. It is None too if a block of FLAC or ALAC
    does not start a whole number of blocks after `head`: its timestamp is off.
    """
    opened.seek(head.pts + low * ticks, stream=opened.streams[index])
    frames = _frames(opened, index)
    landed = next(frames, None)
    if landed is None or landed.pts is None:
        return None
    start, rest = divmod(landed.pts - head.pts, ticks)
    blocks = not opened.streams[index].codec_context.name.startswith("pcm_")
    off = blocks and (start - head.samples) % max(head.samples, landed.samples)
    return None if rest or off or not 0 <= start <= low else (start, itertools.chain([landed], frames))
