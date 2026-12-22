"""Container files through PyAV: the streams of a file and the samples of one of its audio streams.

Imports are stdlib and numpy; `av` loads when a function first needs it. A source is a binary file open at its
start, so a caller can hand over a file whose reads it checks.
"""

import importlib
from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction
from typing import Any, BinaryIO, NamedTuple

import numpy

from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

__all__ = [
    "Decoded",
    "NotAContainer",
    "Lattice",
    "decode_audio",
    "frame_lattice",
    "jitter_ns",
    "library_version",
    "load_av",
    "open_container",
    "probe",
    "streams_of",
    "ticks_ns",
]


class NotAContainer(ContentFault):
    """The file is not a container PyAV opens."""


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
        NotAContainer: if PyAV cannot open it.
    """
    try:
        return av.open(source)
    except av.error.FFmpegError as exc:
        raise NotAContainer(f"not a container PyAV opens: {exc}") from exc


def _stream(s: Any) -> dict[str, Any] | None:  # noqa: ANN401 - an av stream
    """Return the plain form of stream `s`, or None for a kind a video does not hold."""
    start = ticks_ns(s.start_time, s.time_base) or 0
    base = {
        "index": s.index,
        "codec": s.codec_context.name,
        "start_ns": start,
        "duration_ns": ticks_ns(s.duration, s.time_base),
    }
    context = s.codec_context
    if s.type == "video":
        rate = None if s.average_rate is None else float(s.average_rate)
        return {
            **base,
            "kind": "video",
            "width": context.width,
            "height": context.height,
            "frame_rate": rate,
            "frames": s.frames or None,
        }
    if s.type == "audio":
        return {
            **base,
            "kind": "audio",
            "sampling_rate": float(context.sample_rate),
            "channels": context.layout.nb_channels,
        }
    return None


def probe(source: BinaryIO) -> list[dict[str, Any]]:
    """Return the video and audio streams of the container open on `source`, as stream fields.

    Each stream is the fields of a `VideoStream` or an `AudioStream`.
    A stream with no start time starts at zero. Frames are not decoded.

    Raises:
        NotAContainer: if PyAV cannot open it.
        ModuleNotFoundError: if `av` is not installed.
    """
    av = load_av()
    with open_container(av, source) as opened:
        return streams_of(opened)


def streams_of(opened: Any) -> list[dict[str, Any]]:  # noqa: ANN401 - an av container
    """Return the video and audio streams of the open container `opened`, as `probe` does."""
    return [found for s in opened.streams if (found := _stream(s)) is not None]


Packets = Callable[[Any, Any], Iterable[Any]]
"""What picks the packets to decode: given the open container and the stream, the packets in order."""


def _frames(opened: Any, index: int, packets: Packets | None) -> Iterator[Any]:  # noqa: ANN401 - av objects
    stream = opened.streams[index]
    if packets is None:
        yield from opened.decode(stream)
        return
    for packet in packets(opened, stream):
        yield from stream.decode(packet)
    yield from stream.decode(None)


class Lattice(NamedTuple):
    """Where an audio stream's decoded frames fall: its first frame's time and samples, the next's, and its tick."""

    first_ns: int
    """The first decoded frame's timestamp on the container's timeline."""
    first_samples: int
    """The samples of the first decoded frame."""
    samples: int
    """The samples of the second, the stream's frame size when it has one."""
    tick_ns: Fraction
    """The stream's time base, in ns."""
    delay: int
    """The samples a decoder drops from the start of the first packet it decodes (the codec's delay)."""


def frame_lattice(source: BinaryIO, index: int) -> Lattice:
    """Return the `Lattice` of the audio stream `index` of the container open on `source`, from its first two frames.

    Raises:
        NotAContainer: if PyAV cannot open it.
        ContentFault: if the stream decodes to fewer than two timed frames.
        ModuleNotFoundError: if `av` is not installed.
    """
    av = load_av()
    with open_container(av, source) as opened:
        stream = opened.streams[index]
        found = []
        for frame in _frames(opened, index, None):
            found.append(frame)
            if len(found) == 2:  # noqa: PLR2004 - the first frame and the one after it
                break
        first = None if not found else ticks_ns(found[0].pts, found[0].time_base)
        if len(found) < 2 or first is None:  # noqa: PLR2004 - as above
            raise ContentFault(f"audio stream {index} decodes to fewer than two timed frames")
        tick = Fraction(stream.time_base) * NS_PER_S
        return Lattice(first, found[0].samples, found[1].samples, tick, int(stream.codec_context.delay or 0))


def decode_audio(source: BinaryIO, index: int, start_ns: int | None = None, packets: Packets | None = None) -> Decoded:
    """Return the samples of the audio stream `index` of the container open on `source`, in its rate and channels.

    Integer samples are divided by their full scale, as a sound file's are. A frame's timestamp may differ from the
    samples before it by `jitter_ns`: a sample period plus one tick of the frame's time base. `first_ns` is the first
    frame's timestamp. With `packets`, only the packets it picks are decoded, by a decoder that saw no other.

    Raises:
        NotAContainer: if PyAV cannot open it.
        ContentFault: if a timestamp jumps or overlaps by more than `jitter_ns`, the first frame starts further than
            that from `start_ns` (when given), or the stream holds no samples.
        ModuleNotFoundError: if `av` is not installed.
    """
    av = load_av()
    with open_container(av, source) as opened:
        stream = opened.streams[index]
        rate = float(stream.codec_context.sample_rate)
        resampler = None
        parts: list[numpy.ndarray] = []
        first_ns: int | None = None
        held = 0
        for frame in _frames(opened, index, packets):
            at = ticks_ns(frame.pts, frame.time_base)
            if at is not None:
                jitter = jitter_ns(rate, frame.time_base)
                if first_ns is None and start_ns is not None and abs(at - start_ns) > jitter:
                    raise ContentFault(f"audio stream {index} decodes from {at} ns but starts at {start_ns} ns")
                first_ns = at if first_ns is None else first_ns
                drift = abs(at - first_ns - Fraction(held) * NS_PER_S / Fraction(rate))
                if drift > jitter:
                    raise ContentFault(f"audio stream {index} has a timestamp jump of {drift} ns after {held} samples")
            resampler = resampler or av.AudioResampler(format="fltp", layout=frame.layout, rate=frame.rate)
            for out in resampler.resample(frame):
                parts.append(out.to_ndarray())
                held += out.samples
        if not parts:
            raise ContentFault(f"audio stream {index} holds no samples")
        return Decoded(numpy.concatenate(parts, axis=1).astype(numpy.float32), rate, first_ns)
