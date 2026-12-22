"""Video frames inside a worker: their times, the sampling rule, and the digest that names a clip of a video.

A clip is a span of its source's first video stream: the frames at or after the span's start and before its end, and
each audio stream's packets through the span's end on the grid from its pre-roll (`audio_window`). Imports are stdlib,
numpy and `senselab_worker`; `av` loads when a container is first read. `StubFrames` reads the uncompressed AVI of
`senselab_core.testing.synth_video`, so the fake stack needs no container library.
"""

import struct
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from typing import Any, BinaryIO, NamedTuple

import numpy
from senselab_worker import container
from senselab_worker.canonical import jcs_dumps
from senselab_worker.chunked import through_checked
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.hashing import DEFAULT_CHUNK_SIZE, chunk_digest, content_root
from senselab_worker.units import NS_PER_S

__all__ = [
    "PREROLL_NS",
    "TIME_GRID_NS",
    "FrameDigest",
    "audio_window",
    "PyAvFrames",
    "Range",
    "StubFrames",
    "Timeline",
    "check_init",
    "clip_timeline",
    "digested",
    "load",
    "on_grid",
    "require_grid",
    "require_video",
    "sample",
    "timeline_of",
]

INT64 = "<q"
"""The struct format of a frame's time in the digested stream."""
PACKET = "<qI"
"""The struct format of an audio packet's time and byte length in the digested stream."""
TIME_GRID_NS = 1_000_000  # invariant: the grid of `video-frames@4`, a millisecond
PREROLL_NS = 320_000_000  # invariant: the audio pre-roll of `video-frames@4`, a decoder's convergence
EARLIEST_TICKS = -(1 << 62)  # invariant: a timestamp before any container's first packet, within int64
PREROLL_PACKETS = 2  # invariant: the packet holding a span's start and the one before it, which primes its decode

Span = tuple[int, int]
"""A clip's `[start, end)` in ns on its source container's clock."""
Range = tuple[int, int]
"""The frames `[first, stop)` of a timeline."""
Frame = tuple[int, str, tuple[int, int], numpy.ndarray]
"""A decoded frame: its time in ns on the container's clock, pixel layout, (width, height) and pixels."""
Packet = tuple[int, bytes]
"""An audio packet: its time in ns on the container's clock and its bytes."""


class Timeline(NamedTuple):
    """The frames of a whole video's first video stream on the container's clock, or of a clip on its own clock."""

    times_ns: numpy.ndarray
    """Each frame's time in ns from the video's zero, ascending."""
    step_ns: int
    """The frame step: the median spacing, so a frame lasts this long."""
    end_ns: int
    """The video's end: its last frame's time plus the step, or a clip's length."""
    origin_ns: int = 0
    """The container's start in stream time, which container times are counted from."""
    stream: int = 0
    """The stream's index in the container."""
    source_ns: numpy.ndarray | None = None
    """A clip's frame times on its source container's clock; None for a whole video, whose `times_ns` they are."""
    span_ns: Span | None = None
    """A clip's span on its source container's clock; None for a whole video."""

    def on_source(self) -> tuple[numpy.ndarray, Span]:
        """Return the frame times and the span on the source container's clock."""
        if self.source_ns is None or self.span_ns is None:
            return self.times_ns, (0, self.end_ns)
        return self.source_ns, self.span_ns


def timeline_of(
    times_ns: Sequence[int] | numpy.ndarray, rate: float | None, origin_ns: int = 0, stream: int = 0
) -> Timeline:
    """Return the timeline of frames at `times_ns`; a lone frame takes its step from the declared `rate`.

    Raises:
        ContentFault: if there is no frame, or one frame and no rate.
    """
    times = numpy.sort(numpy.asarray(times_ns, dtype=numpy.int64))
    if times.size == 0:
        raise ContentFault("the video has no frame")
    if times.size > 1:
        step = round(float(numpy.median(numpy.diff(times))))
    elif rate is None:
        raise ContentFault("a video of one frame has no frame step: its stream declares no frame rate")
    else:
        step = round(Fraction(NS_PER_S) / Fraction(rate))
    step = max(step, 1)
    return Timeline(times, step, int(times[-1]) + step, origin_ns, stream)


def on_grid(t_ns: int) -> int:
    """Return `t_ns` rounded to `TIME_GRID_NS`, half up."""
    return (t_ns + TIME_GRID_NS // 2) // TIME_GRID_NS * TIME_GRID_NS


def clip_timeline(source_ns: Sequence[int], span: Span, origin_ns: int = 0, stream: int = 0) -> Timeline:
    """Return the timeline of a clip whose frames are at `source_ns` on its source's clock, over `span`.

    The clip's zero is its span's start; times and the end are taken on the grid, then from the zero, as the digest
    takes them. The step is the median spacing, or the clip's length for one frame.

    Raises:
        ContentFault: if the span holds no frame.
    """
    raw = numpy.asarray(source_ns, dtype=numpy.int64)
    if raw.size == 0:
        raise ContentFault(f"the clip's span {list(span)} holds no frame")
    zero = on_grid(span[0])
    times = numpy.array([on_grid(int(t)) - zero for t in raw], dtype=numpy.int64)
    end = on_grid(span[1]) - zero
    step = round(float(numpy.median(numpy.diff(times)))) if times.size > 1 else end
    return Timeline(times, max(step, 1), end, origin_ns, stream, raw, span)


def sample(times_ns: Sequence[int] | numpy.ndarray, fps: float, end_ns: int | None = None) -> numpy.ndarray:
    """Return the index of the frame each instant of a constant `fps` takes: the nearest earlier frame.

    Instants run from the first frame's time, every `1/fps` s, while a whole period fits before `end_ns` (default: the
    last frame's time plus the median step).

    Raises:
        ContentFault: if `fps` is not positive, or `end_ns` is not given for a lone frame.
    """
    if not fps > 0:
        raise ContentFault(f"the frame rate must be positive, got {fps}")
    times = numpy.asarray(times_ns, dtype=numpy.int64)
    end = timeline_of(times, None).end_ns if end_ns is None else end_ns
    rate = Fraction(fps)
    first = int(times[0])
    count = (Fraction(end - first) * rate / NS_PER_S).__floor__()
    instants = numpy.array([first + round(Fraction(k * NS_PER_S) / rate) for k in range(count)], dtype=numpy.int64)
    return numpy.maximum(numpy.searchsorted(times, instants, side="right") - 1, 0).astype(numpy.int64)


class FrameDigest:
    """The content root of a clip: its frames and audio packets, on the chunk grid of a file's content identity.

    The digested stream is a header (the grid, the pixel layout and frame size), then each frame's time and its pixel
    bytes as decoded, then per audio stream its description and each packet's time, byte length and bytes, then the
    clip's length and counts. A time is in ns from the clip's zero, both rounded to `TIME_GRID_NS` first, as
    little-endian int64. The stream is cut into `chunk_size`-byte chunks, each digested as a file's chunk is, and
    `finish` returns `content_root` over them.
    """

    def __init__(self, zero_ns: int, chunk_size: int = DEFAULT_CHUNK_SIZE) -> None:
        """Start the stream of a clip whose zero is `zero_ns` on its source's clock."""
        self._zero = on_grid(zero_ns)
        self._chunk_size = chunk_size
        self._buffer = bytearray()
        self._chunks: list[str] = []
        self._shape: tuple[str, tuple[int, int]] | None = None
        self._frames = 0
        self._packets = 0

    @staticmethod
    def stream_header(layout: str, size: tuple[int, int]) -> bytes:
        """Return the bytes the stream starts with."""
        return jcs_dumps({"grid_ns": TIME_GRID_NS, "layout": layout, "size": list(size)})

    def frame(self, layout: str, size: tuple[int, int], t_ns: int, pixels: numpy.ndarray) -> None:
        """Add the frame at `t_ns` on the source's clock, of pixel `layout` and `size` (width, height).

        Raises:
            ContentFault: if its layout or size is not the first frame's, or an audio stream was begun.
        """
        if self._shape is None:
            self._shape = (layout, size)
            self._buffer += self.stream_header(layout, size)
        elif self._shape != (layout, size) or self._packets:
            raise ContentFault(f"a frame of {layout} {list(size)} in a clip of {self._shape[0]} {list(self._shape[1])}")
        self._buffer += struct.pack(INT64, on_grid(t_ns) - self._zero)
        self._buffer += numpy.ascontiguousarray(pixels).tobytes()
        self._frames += 1
        self._flush(False)

    def audio(self, description: Mapping[str, Any]) -> None:
        """Begin the packets of an audio stream described by `description` (index, codec, rate, channels, setup)."""
        self._buffer += jcs_dumps({"audio": dict(description)})

    def packet(self, t_ns: int, data: bytes) -> None:
        """Add the audio packet at `t_ns` on the source's clock, holding `data`."""
        self._buffer += struct.pack(PACKET, on_grid(t_ns) - self._zero, len(data)) + data
        self._packets += 1
        self._flush(False)

    @property
    def frames(self) -> int:
        """The frames added."""
        return self._frames

    def finish(self, end_ns: int) -> str:
        """Return the root of the clip that ends at `end_ns` on the source's clock; the digest takes nothing more."""
        trailer = {"end_ns": on_grid(end_ns) - self._zero, "frames": self._frames, "packets": self._packets}
        self._buffer += jcs_dumps(trailer)
        self._flush(True)
        return content_root(self._chunk_size, self._chunks)

    def _flush(self, last: bool) -> None:
        while len(self._buffer) >= self._chunk_size or (last and self._buffer):
            self._chunks.append(chunk_digest(bytes(self._buffer[: self._chunk_size])))
            del self._buffer[: self._chunk_size]


def audio_window(times_ns: Sequence[int], span: Span) -> tuple[int, int]:
    """Return the packets `[first, stop)` of a clip's audio stream among packets at `times_ns`, in time order.

    They run through the last packet at or before the span's end on the grid, from the pre-roll: the packets in the
    `PREROLL_NS` before the span's start on the grid, and at least `PREROLL_PACKETS` before the first packet in it.
    """
    grid = [on_grid(int(t)) for t in times_ns]
    start = on_grid(span[0])
    first = bisect_left(grid, start)
    by_time = bisect_left(grid, start - PREROLL_NS)
    return max(0, min(by_time, first - PREROLL_PACKETS)), bisect_right(grid, on_grid(span[1]))


def digested(
    spans: Sequence[Span], frames: Iterable[Frame], audio: Sequence[tuple[Mapping[str, Any], Sequence[Packet]]] = ()
) -> list[tuple[list[int], str | None]]:
    """Return each span's frame times and root (None for a span with no frame) from one pass over `frames` and `audio`.

    `frames` are in time order and cover the spans; each audio stream's packets are its description and its packets in
    time order, from the earliest span's pre-roll (`audio_window`).
    """
    digests = [FrameDigest(start) for start, _ in spans]
    times: list[list[int]] = [[] for _ in spans]
    for t, layout, size, pixels in frames:
        for i, (start, end) in enumerate(spans):
            if start <= t < end:
                digests[i].frame(layout, size, t, pixels)
                times[i].append(t)
    for description, packets in audio:
        for digest in digests:
            digest.audio(description)
        times_ns = [t for t, _ in packets]
        for digest, span in zip(digests, spans, strict=True):
            first, stop = audio_window(times_ns, span)
            for t, data in packets[first:stop]:
                digest.packet(t, data)
    return [
        (found, digest.finish(end) if digest.frames else None)
        for found, digest, (_, end) in zip(times, digests, spans, strict=True)
    ]


def _check_root(video: Mapping[str, Any], found: str | None) -> None:
    """Raise a content fault if `found`, the root of the clip's span of its source, is not the one it states."""
    if video["frames_root"] != found:
        raise ContentFault("the frames of the clip's span are not the frames root it carries")


def _span(video: Mapping[str, Any]) -> Span | None:
    span = video.get("span")
    return None if span is None else (int(span["start_ns"]), int(span["end_ns"]))


class StubFrames:
    """The fake stack's frames: the video of the uncompressed AVI of `synth_video`; its clips hold no audio."""

    LAYOUT = "bgr24"

    @staticmethod
    def read(data: bytes) -> tuple[Timeline, list[numpy.ndarray]]:
        """Return the timeline and the `(height, width, 3)` frames of the AVI in `data`."""
        main = data.index(b"avih") + 8
        (micros,) = struct.unpack_from("<I", data, main)
        width, height = struct.unpack_from("<II", data, main + 32)
        found: list[numpy.ndarray] = []
        at = data.index(b"movi") + 4
        while at + 8 <= len(data):
            tag, size = data[at : at + 4], struct.unpack_from("<I", data, at + 4)[0]
            if tag == b"00db":
                found.append(numpy.frombuffer(data, numpy.uint8, size, at + 8).reshape(height, width, 3))
            at += 8 + size + (size & 1)
        step = micros * 1000
        return timeline_of([i * step for i in range(len(found))], NS_PER_S / step), found

    def frames(self, data: bytes, start_ns: int, end_ns: int) -> Iterator[Frame]:
        """Yield the frames of the AVI in `data` at or after `start_ns` and before `end_ns`."""
        line, found = self.read(data)
        for t, pixels in zip(line.times_ns.tolist(), found, strict=True):
            if start_ns <= t < end_ns:
                yield t, self.LAYOUT, (pixels.shape[1], pixels.shape[0]), pixels

    def timeline(self, video: Mapping[str, Any]) -> Timeline:
        """Return the timeline of the checked file `video` names, or of its span for a clip, whose root is checked.

        Raises:
            ContentFault: if the file differs from its stamp, or a clip's frames are not the root it states.
        """
        data = through_checked(video, lambda file: file.read())
        span = _span(video)
        if span is None:
            return self.read(data)[0]
        [(times, root)] = digested([span], self.frames(data, *span))
        _check_root(video, root)
        return clip_timeline(times, span)

    def roots(self, video: Mapping[str, Any], spans: Sequence[Span]) -> list[tuple[list[int], str | None]]:
        """Return the frame times and root of each span of the source of the checked file `video` names."""
        data = through_checked(video, lambda file: file.read())
        return digested(spans, self.frames(data, min(s for s, _ in spans), max(e for _, e in spans)))


def require_grid(line: Timeline) -> None:
    """Refuse a video whose frames a clip would time on one grid cell.

    Raises:
        UnsupportedInput: naming the grid and the frame rate, if two frames round to one time on `TIME_GRID_NS`.
    """
    times = line.on_source()[0]
    if numpy.any(numpy.diff((times + TIME_GRID_NS // 2) // TIME_GRID_NS) == 0):
        rate = round(NS_PER_S / line.step_ns)
        raise UnsupportedInput(
            f"frames about {line.step_ns} ns apart ({rate} fps) fall in one cell of the {TIME_GRID_NS} ns grid "
            "clips are timed on, so a clip would merge them"
        )


def require_video(value: object) -> None:
    """Refuse an input that is not a `video@` wire form.

    Raises:
        UnsupportedInput: naming the format it is.
    """
    found = value.get("format") if isinstance(value, Mapping) else None
    if not (isinstance(found, str) and found.startswith("video@")):
        raise UnsupportedInput(f"the pyav backend cuts a video, this input is {found!r}; a series is cut by `numpy`")


INIT_KEYS = frozenset({"stub", "device", "array_dir", "model"})


def check_init(init: Mapping[str, Any]) -> bool:
    """Return whether `init` asks for the stub engine.

    Raises:
        ValueError: on an unknown key or a `model`.
    """
    unknown = sorted(init.keys() - INIT_KEYS)
    if unknown:
        raise ValueError(f"pyav init takes only {sorted(INIT_KEYS)}, got {unknown}")
    if init.get("model") is not None:
        raise ValueError(f"pyav loads no model, got {init['model']!r}")
    return bool(init.get("stub"))


def load(init: Mapping[str, Any]) -> "StubFrames | PyAvFrames":
    """Return the worker's engine from `init`: the stub under `"stub": True`, else PyAV.

    Raises:
        ValueError: as `check_init`.
    """
    return StubFrames() if check_init(init) else PyAvFrames()


class PyAvFrames:
    """PyAV over the checked container: decoded frame times for a timeline, a seek and a decode of a span for a clip."""

    def timeline(self, video: Mapping[str, Any]) -> Timeline:
        """Return the timeline of the first video stream of the checked file `video` names, or of a clip's span.

        A clip's span alone is decoded, and its root is checked.

        Raises:
            ContentFault: if the file has no video stream or no frame, differs from its stamp, or a clip's frames are
                not the root it states.
        """
        span = _span(video)
        if span is not None:
            [(times, root)], stream, origin = through_checked(video, lambda file: _spans_of(file, [span]))
            _check_root(video, root)
            return clip_timeline(times, span, origin, stream)
        streams = through_checked(video, container.probe)
        found = _video_stream(streams)
        origin = _origin(streams)
        times = through_checked(video, lambda file: _times(file, found["index"], origin))
        return timeline_of(times, found["frame_rate"], origin, found["index"])

    def roots(self, video: Mapping[str, Any], spans: Sequence[Span]) -> list[tuple[list[int], str | None]]:
        """Return the frame times and root of each span of the source of the checked file `video` names.

        Raises:
            ContentFault: if the file differs from its stamp, or a frame carries no time.
        """
        return through_checked(video, lambda file: _spans_of(file, spans))[0]


def _video_stream(streams: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    found = next((s for s in streams if s["kind"] == "video"), None)
    if found is None:
        raise ContentFault("the video has no video stream")
    return found


def _origin(streams: Sequence[Mapping[str, Any]]) -> int:
    """Return the container's start: the earliest stream's."""
    return min(int(s["start_ns"]) for s in streams)


def _times(source: BinaryIO, stream: int, origin_ns: int) -> list[int]:
    """Return the times of the frames the stream decodes to, from `origin_ns`.

    Raises:
        ContentFault: if a frame carries no time.
    """
    av = container.load_av()
    with container.open_container(av, source) as opened:
        return [t for t, _ in _decoded(opened, opened.streams[stream], origin_ns)]


def _decoded(opened: Any, stream: Any, origin_ns: int) -> Iterator[tuple[int, Any]]:  # noqa: ANN401 - av objects
    """Yield each frame the stream decodes to from where `opened` is, with its time from `origin_ns`."""
    for index, frame in enumerate(opened.decode(stream)):
        ticks = container.ticks_ns(frame.pts, frame.time_base)
        if ticks is None:
            raise ContentFault(f"frame {index} of the stream carries no time")
        yield ticks - origin_ns, frame


def _seek(opened: Any, stream: Any, origin_ns: int, t_ns: int) -> None:  # noqa: ANN401 - av objects
    """Seek `opened` on `stream` to the last point at or before `t_ns` from the container's start `origin_ns`.

    A time at or before the container's start seeks before its first packet, priming packets included, or to the
    stream's start where the container refuses a time before it.
    """
    if t_ns > 0:
        ticks = Fraction(origin_ns + t_ns, NS_PER_S) / stream.time_base
        opened.seek(int(ticks), stream=stream, backward=True, any_frame=False)
        return
    try:
        opened.seek(EARLIEST_TICKS, stream=stream, backward=True, any_frame=False)
    except container.load_av().error.FFmpegError:
        opened.seek(stream.start_time or 0, stream=stream, backward=True, any_frame=False)


def _spans_of(source: BinaryIO, spans: Sequence[Span]) -> tuple[list[tuple[list[int], str | None]], int, int]:
    """Return each span's frame times and root, the video stream's index and the container's start.

    The video stream is decoded from a seek to the earliest start up to the latest end; each audio stream's packets
    are read from a seek of their own.
    """
    av = container.load_av()
    lo, hi = min(s for s, _ in spans), max(e for _, e in spans)
    with container.open_container(av, source) as opened:
        streams = container.streams_of(opened)
        found = _video_stream(streams)
        origin = _origin(streams)
        video = opened.streams[found["index"]]
        audio = [opened.streams[s["index"]] for s in streams if s["kind"] == "audio"]

        def frames() -> Iterator[Frame]:
            _seek(opened, video, origin, lo)
            for t, frame in _decoded(opened, video, origin):
                if t >= hi:
                    return
                if t >= lo:
                    yield t, frame.format.name, (frame.width, frame.height), frame.to_ndarray()

        described = [
            (_described(s), [(t, bytes(p)) for t, p in clip_packets(opened, s, (lo, hi), origin)]) for s in audio
        ]
        return digested(spans, frames(), described), found["index"], origin


def _described(stream: Any) -> dict[str, Any]:  # noqa: ANN401 - an av stream
    """Return what an audio stream's packets are decoded with: its index, codec, rate, channels and setup bytes."""
    context = stream.codec_context
    return {
        "index": stream.index,
        "codec": context.name,
        "rate": context.sample_rate,
        "channels": context.layout.nb_channels,
        "setup": (context.extradata or b"").hex(),
    }


def clip_packets(opened: Any, stream: Any, span: Span, origin_ns: int) -> list[tuple[int, Any]]:  # noqa: ANN401 - av objects
    """Return the time from `origin_ns` and the packet of each packet of audio `stream` of the clip over `span`.

    They are `audio_window`'s, read from a seek far enough back to hold the whole pre-roll: a seek that lands too late
    is repeated twice as far back.
    """
    back = PREROLL_NS
    while True:
        _seek(opened, stream, origin_ns, span[0] - back)
        found: list[tuple[int, Any]] = []
        for packet in opened.demux(stream):
            ticks = container.ticks_ns(packet.pts, packet.time_base)
            if ticks is None:
                continue
            if on_grid(ticks - origin_ns) > on_grid(span[1]):
                break
            found.append((ticks - origin_ns, packet))
        first, stop = audio_window([t for t, _ in found], span)
        if first > 0 or span[0] - back <= 0:
            return found[first:stop]
        back *= 2
