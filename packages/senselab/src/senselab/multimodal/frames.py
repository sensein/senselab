"""Video frames inside a worker: their times, the sampling rule, and the digest that names a clip of a video.

A clip is a span of its source's first video stream: the frames at or after the span's start and before its end; its
audio is the crop of its source's demuxed audio. Imports are stdlib, numpy and `senselab_worker`; `av` loads when a
container is first read. `StubFrames` reads the uncompressed AVI of
`senselab_core.testing.synth_video`, so the fake stack needs no container library.
"""

import struct
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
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
    "RATE_DENOMINATOR_MAX",
    "TIME_GRID_NS",
    "FrameDigest",
    "PyAvFrames",
    "Range",
    "StubFrames",
    "Timeline",
    "check_init",
    "clip_timeline",
    "declared",
    "digested",
    "load",
    "on_grid",
    "picked",
    "require_grid",
    "require_video",
    "rgb_of",
    "native_rate",
    "no_rate",
    "sample",
    "stride",
    "stride_or_refuse",
    "scaled_size",
    "timeline_of",
]

INT64 = "<q"
"""The struct format of a frame's time in the digested stream."""
TIME_GRID_NS = 1_000_000  # invariant: the grid of `video-frames@6`, a millisecond
EARLIEST_TICKS = -(1 << 62)  # invariant: a timestamp before any container's first packet, within int64

Span = tuple[int, int]
"""A clip's `[start, end)` in ns on its source container's clock."""
Range = tuple[int, int]
"""The frames `[first, stop)` of a timeline."""
Frame = tuple[int, str, tuple[int, int], numpy.ndarray]
"""A decoded frame: its time in ns on the container's clock, pixel layout, (width, height) and pixels."""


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
    declared_rate: Fraction | None = None
    """The video stream's declared frame rate as the exact ratio it states; None when it declares none."""

    def on_source(self) -> tuple[numpy.ndarray, Span]:
        """Return the frame times and the span on the source container's clock."""
        if self.source_ns is None or self.span_ns is None:
            return self.times_ns, (0, self.end_ns)
        return self.source_ns, self.span_ns


RATE_DENOMINATOR_MAX = 1001  # invariant: the denominator of the broadcast rates (30000/1001, 24000/1001, 60000/1001)


def declared(rate: Fraction | float | None) -> Fraction | None:
    """Return the ratio a stream declares: `rate` when it is a `Fraction`; a float is no declared ratio."""
    return rate if isinstance(rate, Fraction) and rate > 0 else None


def timeline_of(
    times_ns: Sequence[int] | numpy.ndarray, rate: Fraction | float | None, origin_ns: int = 0, stream: int = 0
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
    return Timeline(times, step, int(times[-1]) + step, origin_ns, stream, None, None, declared(rate))


def on_grid(t_ns: int) -> int:
    """Return `t_ns` rounded to `TIME_GRID_NS`, half up."""
    return (t_ns + TIME_GRID_NS // 2) // TIME_GRID_NS * TIME_GRID_NS


def clip_timeline(
    source_ns: Sequence[int], span: Span, origin_ns: int = 0, stream: int = 0, rate: Fraction | float | None = None
) -> Timeline:
    """Return the timeline of a clip whose frames are at `source_ns` on its source's clock, over `span`.

    The clip's zero is its span's start; times and the end are taken on the grid, then from the zero, as the digest
    takes them. The step is the median spacing, or the clip's length for one frame. `rate` is the stream's declared
    frame rate.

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
    return Timeline(times, max(step, 1), end, origin_ns, stream, raw, span, declared(rate))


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


DIVISORS = 6  # invariant: how many divisors of the native rate a refusal lists, as examples
REPRODUCE_NS = 2 * TIME_GRID_NS  # invariant: a clip's times carry two roundings to the grid, of up to half a cell each


def mean_step(line: Timeline) -> float:
    """Return the mean spacing of the item's frames in ns (its median step for one frame): grid rounding spares it."""
    times = line.times_ns
    return float(times[-1] - times[0]) / (times.size - 1) if times.size > 1 else float(line.step_ns)


def reproduces(times: numpy.ndarray, rate: Fraction) -> bool:
    """Return whether frames at `rate` from the first one's time lie within `REPRODUCE_NS` of every frame time."""
    ideal = times[0] + numpy.arange(times.size) * (NS_PER_S / float(rate))
    return bool(numpy.abs(times - ideal).max() <= REPRODUCE_NS)


def is_standard(rate: Fraction) -> bool:
    """Return whether `rate` is a whole rate or a whole rate over `RATE_DENOMINATOR_MAX` (the broadcast family)."""
    return rate.denominator == 1 or (rate * RATE_DENOMINATOR_MAX) % 1000 == 0


def native_rate(line: Timeline) -> Fraction | None:
    """Return the item's frame rate as a ratio that reproduces every frame time, or None.

    The candidates are the stream's stated ratio and, from the mean spacing, the whole rate and the whole number of
    1000/1001 nearest it; only those that reproduce the times stay. A stated standard rate is kept. A stated rate that
    is no standard rate (a container deriving it from coarse timestamps) gives way to the standard rate that
    reproduces the times and lies nearest it, and is kept when none does. Without a stated rate, two standard rates
    that both reproduce cannot be told apart.
    """
    times = line.times_ns
    stated = line.declared_rate if line.declared_rate is not None and reproduces(times, line.declared_rate) else None
    if stated is not None and is_standard(stated):
        return stated
    measured = NS_PER_S / mean_step(line)
    near = {Fraction(round(measured)), Fraction(round(measured * 1.001) * 1000, RATE_DENOMINATOR_MAX)}
    standard = [r for r in near if r > 0 and times.size > 1 and reproduces(times, r)]
    if stated is not None:
        return min(standard, key=lambda r: abs(r - stated), default=stated)
    return standard[0] if len(standard) == 1 else None


def stride(line: Timeline, fps: Fraction) -> int | None:
    """Return the whole number `d` of frames between the instants of `fps`, or None when `fps` is no divisor.

    `fps` divides the item's rate (`native_rate`) when `fps * d` is that rate for a whole `d`, exactly. None when the
    rate cannot be recovered.
    """
    rate = native_rate(line)
    if rate is None:
        return None
    ratio = rate / fps
    return int(ratio) if ratio.denominator == 1 else None


def stride_or_refuse(line: Timeline, fps: Fraction) -> int:
    """Return `stride(line, fps)`.

    Raises:
        UnsupportedInput: when `fps` is no divisor of the item's frame rate, or the rate cannot be recovered.
    """
    found = stride(line, fps)
    if found is None:
        raise UnsupportedInput(refusal(line, fps))
    return found


def no_rate(line: Timeline) -> str:
    """Return why the item has no recoverable frame rate, the mean rate measured, and what to run first."""
    measured = NS_PER_S / mean_step(line)
    even = reproduces(line.times_ns, Fraction(measured))
    why = "the video's frame times fit no single standard frame rate" if even else "the video has uneven frame times"
    return f"{why}, measured {measured:.5g} fps; run `video.standardize(fps=...)` first"


def refusal(line: Timeline, fps: Fraction) -> str:
    """Return the refusal of a sampling rate that is no divisor of the item's frame rate, naming the rates that are."""
    rate = native_rate(line)
    if rate is None:
        return f"{fps} fps cannot be taken: {no_rate(line)}"
    rates = ", ".join(str(rate / d) for d in range(1, DIVISORS + 1))
    return (
        f"{fps} fps is no exact divisor of the item's frame rate, {rate} fps; give the native rate or one that divides "
        f"it exactly, as a fraction ({rates}, ...): a clip holds only its span's frames"
    )


class FrameDigest:
    """The content root of a clip: its frames, on the chunk grid of a file's content identity.

    The digested stream is a header (the grid, the pixel layout and frame size), then each frame's time and its pixel
    bytes as decoded, then the clip's length and frame count. A time is in ns from the clip's zero, both rounded to
    `TIME_GRID_NS` first, as little-endian int64. The stream is cut into `chunk_size`-byte chunks, each digested as a
    file's chunk is, and `finish` returns `content_root` over them.
    """

    def __init__(self, zero_ns: int, chunk_size: int = DEFAULT_CHUNK_SIZE) -> None:
        """Start the stream of a clip whose zero is `zero_ns` on its source's clock."""
        self._zero = on_grid(zero_ns)
        self._chunk_size = chunk_size
        self._buffer = bytearray()
        self._chunks: list[str] = []
        self._shape: tuple[str, tuple[int, int]] | None = None
        self._frames = 0

    @staticmethod
    def stream_header(layout: str, size: tuple[int, int]) -> bytes:
        """Return the bytes the stream starts with."""
        return jcs_dumps({"grid_ns": TIME_GRID_NS, "layout": layout, "size": list(size)})

    def frame(self, layout: str, size: tuple[int, int], t_ns: int, pixels: numpy.ndarray) -> None:
        """Add the frame at `t_ns` on the source's clock, of pixel `layout` and `size` (width, height).

        Raises:
            ContentFault: if its layout or size is not the first frame's.
        """
        if self._shape is None:
            self._shape = (layout, size)
            self._buffer += self.stream_header(layout, size)
        elif self._shape != (layout, size):
            raise ContentFault(f"a frame of {layout} {list(size)} in a clip of {self._shape[0]} {list(self._shape[1])}")
        self._buffer += struct.pack(INT64, on_grid(t_ns) - self._zero)
        self._buffer += numpy.ascontiguousarray(pixels).tobytes()
        self._frames += 1
        self._flush(False)

    @property
    def frames(self) -> int:
        """The frames added."""
        return self._frames

    def finish(self, end_ns: int) -> str:
        """Return the root of the clip that ends at `end_ns` on the source's clock; the digest takes nothing more."""
        trailer = {"end_ns": on_grid(end_ns) - self._zero, "frames": self._frames}
        self._buffer += jcs_dumps(trailer)
        self._flush(True)
        return content_root(self._chunk_size, self._chunks)

    def _flush(self, last: bool) -> None:
        while len(self._buffer) >= self._chunk_size or (last and self._buffer):
            self._chunks.append(chunk_digest(bytes(self._buffer[: self._chunk_size])))
            del self._buffer[: self._chunk_size]


def digested(spans: Sequence[Span], frames: Iterable[Frame]) -> list[tuple[list[int], str | None]]:
    """Return each span's frame times and root (None for a span with no frame) from one pass over `frames`.

    `frames` are in time order and cover the spans.
    """
    digests = [FrameDigest(start) for start, _ in spans]
    times: list[list[int]] = [[] for _ in spans]
    for t, layout, size, pixels in frames:
        for i, (start, end) in enumerate(spans):
            if start <= t < end:
                digests[i].frame(layout, size, t, pixels)
                times[i].append(t)
    return [
        (found, digest.finish(end) if digest.frames else None)
        for found, digest, (_, end) in zip(times, digests, spans, strict=True)
    ]


def picked(decoded: Iterable[tuple[int, Any]], span: Span | None, indices: numpy.ndarray) -> Iterator[tuple[int, Any]]:  # noqa: ANN401
    """Yield `(position, frame)` at each distinct position of `indices`, ascending, of the frames `decoded`.

    `decoded` are `(time_ns, frame)` in time order. With a `span`, position 0 is the first frame at or after its start
    and the frames at or after its end are not read; frames before the start (where a seek landed) are dropped.
    Decoding stops after the last index.

    Raises:
        ContentFault: if the times do not ascend, or an index is past the last frame.
    """
    needed = set(numpy.asarray(indices, dtype=numpy.int64).tolist())
    last = max(needed, default=-1)
    position, previous = 0, None
    for t, frame in decoded if needed else ():
        if previous is not None and t < previous:
            raise ContentFault("the video's frames are not in time order, so their positions are not defined")
        previous = t
        if span is not None:
            if t >= span[1]:
                break
            if t < span[0]:
                continue
        if position in needed:
            yield position, frame
        position += 1
        if position > last:
            break
    if position <= last:
        raise ContentFault(f"the item holds {position} frames, position {last} was asked")


def rgb_of(decoded: Iterable[tuple[int, Any]], span: Span | None, indices: numpy.ndarray) -> numpy.ndarray:  # noqa: ANN401
    """Return the `(len(indices), height, width, 3)` uint8 RGB frames at `indices` of the frames `decoded`.

    `decoded` and `span` are as `picked` takes them, a frame having `to_ndarray(format="rgb24")`; a frame taken more
    than once is converted once.

    Raises:
        ContentFault: as `picked`.
    """
    wanted = numpy.asarray(indices, dtype=numpy.int64)
    held = {position: frame.to_ndarray(format="rgb24") for position, frame in picked(decoded, span, wanted)}
    return numpy.stack([held[i] for i in wanted.tolist()]) if wanted.size else numpy.zeros((0, 0, 0, 3), numpy.uint8)


def scaled_size(width: int, height: int, scale: float) -> tuple[int, int]:
    """Return the sides of a frame at `scale`, each the nearest even number and at least 2; as they are at 1.

    Raises:
        ValueError: if `scale` is not in `(0, 1]`.
    """
    if not 0 < scale <= 1:
        raise ValueError(f"a frame is read at a scale in (0, 1], got {scale}")
    if scale == 1:
        return width, height
    return max(1, round(width * scale / 2)) * 2, max(1, round(height * scale / 2)) * 2


Visit = Callable[[int, numpy.ndarray], None]
"""Takes a frame's position and its pixels: `(height, width, 3)` for `rgb24`, `(height, width)` for `gray`, uint8."""


def _check_root(video: Mapping[str, Any], found: str | None) -> None:
    """Raise a content fault if `found`, the root of the clip's span of its source, is not the one it states."""
    if video["frames_root"] != found:
        raise ContentFault("the frames of the clip's span are not the frames root it carries")


def _span(video: Mapping[str, Any]) -> Span | None:
    span = video.get("span")
    return None if span is None else (int(span["start_ns"]), int(span["end_ns"]))


class _Rgb:
    """A decoded stub frame of BGR pixels, read as RGB, or as gray: the mean of its channels."""

    def __init__(self, pixels: numpy.ndarray) -> None:
        self._pixels = pixels

    def to_ndarray(self, format: str, width: int | None = None, height: int | None = None) -> numpy.ndarray:  # noqa: A002 - PyAV's keyword
        """Return the pixels in `format` at `width` by `height`, each the source pixel its place falls on."""
        own_height, own_width = self._pixels.shape[:2]
        rows = numpy.arange(height or own_height) * own_height // (height or own_height)
        columns = numpy.arange(width or own_width) * own_width // (width or own_width)
        rgb = self._pixels[rows][:, columns, ::-1]
        assert format in ("rgb24", "gray")
        return rgb if format == "rgb24" else numpy.asarray(rgb.mean(axis=2), dtype=numpy.uint8)


class StubFrames:
    """The fake stack's frames: the video of the uncompressed AVI of `synth_video`."""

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
        return timeline_of([i * step for i in range(len(found))], Fraction(NS_PER_S, step)), found

    def frames(self, data: bytes, start_ns: int, end_ns: int) -> Iterator[Frame]:
        """Yield the frames of the AVI in `data` at or after `start_ns` and before `end_ns`."""
        line, found = self.read(data)
        for t, pixels in zip(line.times_ns.tolist(), found, strict=True):
            if start_ns <= t < end_ns:
                yield t, self.LAYOUT, (pixels.shape[1], pixels.shape[0]), pixels

    def pixels(self, video: Mapping[str, Any], indices: numpy.ndarray) -> numpy.ndarray:
        """Return the RGB frames at `indices` of the checked file `video` names, or of its span for a clip.

        Raises:
            ContentFault: if the file differs from its stamp or an index is past the last frame.
        """
        data = through_checked(video, lambda file: file.read())
        span = _span(video)
        start, end = (0, 1 << 62) if span is None else span
        found = [(t, _Rgb(pixels)) for t, _, _, pixels in self.frames(data, start, end)]
        return rgb_of(found, None, indices)

    def size(self, video: Mapping[str, Any]) -> tuple[int, int]:
        """Return the `(width, height)` in pixels of the frames of the checked file `video` names."""
        height, width = self.read(through_checked(video, lambda file: file.read()))[1][0].shape[:2]
        return width, height

    def scan(  # noqa: PLR0913 - as `PyAvFrames.scan`
        self,
        video: Mapping[str, Any],
        line: Timeline,
        indices: numpy.ndarray,
        visit: Visit,
        *,
        layout: str = "rgb24",
        scale: float = 1.0,
        sparse: bool = False,  # noqa: ARG002 - the stub holds every frame
    ) -> None:
        """Give `visit` each frame at `indices`, as `PyAvFrames.scan`."""
        data = through_checked(video, lambda file: file.read())
        _, (start, end) = line.on_source()
        held = [(t, _Rgb(pixels)) for t, _, _, pixels in self.frames(data, start, end)]
        for position, frame in picked(held, None, indices):
            visit(position, _converted(frame, self.size(video), layout, scale))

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
        return clip_timeline(times, span, rate=self.read(data)[0].declared_rate)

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
            [(times, root)], found, origin = through_checked(video, lambda file: _spans_of(file, [span]))
            _check_root(video, root)
            return clip_timeline(times, span, origin, found["index"], found["frame_rate"])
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

    def pixels(self, video: Mapping[str, Any], indices: numpy.ndarray) -> numpy.ndarray:
        """Return the RGB frames at `indices` of the checked file `video` names, or of its span for a clip.

        A clip is read from a seek to its span's start and decoding stops after the last index; the clip's root is
        checked by `timeline`, which the caller has read.

        Raises:
            ContentFault: if the file differs from its stamp, has no video stream, or an index is past the last frame.
        """
        span = _span(video)
        return through_checked(video, lambda file: _rgb_frames(file, span, indices))

    def size(self, video: Mapping[str, Any]) -> tuple[int, int]:
        """Return the `(width, height)` in pixels the video stream of the checked file `video` names declares.

        Raises:
            ContentFault: if the file differs from its stamp or has no video stream.
        """
        found = _video_stream(through_checked(video, container.probe))
        return int(found["width"]), int(found["height"])

    def scan(  # noqa: PLR0913 - what to read and how to give it
        self,
        video: Mapping[str, Any],
        line: Timeline,
        indices: numpy.ndarray,
        visit: Visit,
        *,
        layout: str = "rgb24",
        scale: float = 1.0,
        sparse: bool = False,
    ) -> None:
        """Give `visit` each frame at `indices` of the item `line` is the timeline of, one at a time in time order.

        A position asked more than once is given once. Frames are in the pixel `layout` (`rgb24` or `gray`) at
        `scaled_size` of `scale`. The frames up to the last index are decoded in order; `sparse` seeks to each index
        instead, for a few frames spread over a long video.

        Raises:
            ContentFault: if the file differs from its stamp, or an index is past the last frame.
        """
        through_checked(video, lambda file: _scan(file, line, numpy.unique(indices), visit, layout, scale, sparse))


def _converted(frame: Any, size: tuple[int, int], layout: str, scale: float) -> numpy.ndarray:  # noqa: ANN401 - a decoded frame
    """Return the pixels of `frame`, of `size` (width, height), in `layout` at `scale`."""
    width, height = scaled_size(*size, scale)
    if (width, height) == size:
        return numpy.asarray(frame.to_ndarray(format=layout))
    return numpy.asarray(frame.to_ndarray(format=layout, width=width, height=height))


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

    A time at or before the container's start seeks before its first packet, or to the stream's start where the
    container refuses a time before it.
    """
    if t_ns > 0:
        ticks = Fraction(origin_ns + t_ns, NS_PER_S) / stream.time_base
        opened.seek(int(ticks), stream=stream, backward=True, any_frame=False)
        return
    try:
        opened.seek(EARLIEST_TICKS, stream=stream, backward=True, any_frame=False)
    except container.load_av().error.FFmpegError:
        opened.seek(stream.start_time or 0, stream=stream, backward=True, any_frame=False)


def _spans_of(
    source: BinaryIO, spans: Sequence[Span]
) -> tuple[list[tuple[list[int], str | None]], Mapping[str, Any], int]:
    """Return each span's frame times and root, the video stream's plain form and the container's start.

    The video stream is decoded from a seek to the earliest start up to the latest end.
    """
    av = container.load_av()
    lo, hi = min(s for s, _ in spans), max(e for _, e in spans)
    with container.open_container(av, source) as opened:
        streams = container.streams_of(opened)
        found = _video_stream(streams)
        origin = _origin(streams)
        video = opened.streams[found["index"]]

        def frames() -> Iterator[Frame]:
            _seek(opened, video, origin, lo)
            for t, frame in _decoded(opened, video, origin):
                if t >= hi:
                    return
                if t >= lo:
                    yield t, frame.format.name, (frame.width, frame.height), frame.to_ndarray()

        return digested(spans, frames()), found, origin


def _rgb_frames(source: BinaryIO, span: Span | None, indices: numpy.ndarray) -> numpy.ndarray:
    """Return the RGB frames at `indices` of the video stream of `source`, or of `span` of it."""
    av = container.load_av()
    with container.open_container(av, source) as opened:
        streams = container.streams_of(opened)
        found = _video_stream(streams)
        origin = _origin(streams)
        video = opened.streams[found["index"]]
        if span is not None:
            _seek(opened, video, origin, span[0])
        return rgb_of(_decoded(opened, video, origin), span, indices)


def _sought(
    opened: Any,  # noqa: ANN401 - an av container
    stream: Any,  # noqa: ANN401 - its video stream
    line: Timeline,
    indices: numpy.ndarray,
) -> Iterator[tuple[int, Any]]:
    """Yield `(position, frame)` at each of `indices` of `line`, read from a seek to its time."""
    times = line.on_source()[0]
    for position in indices.tolist():
        if position >= times.size:
            raise ContentFault(f"the item holds {times.size} frames, position {position} was asked")
        at = int(times[position])
        _seek(opened, stream, line.origin_ns, at)
        found = next((f for t, f in _decoded(opened, stream, line.origin_ns) if t >= at), None)
        if found is None:
            raise ContentFault(f"no frame of the stream is at {at} ns, position {position}, after a seek to it")
        yield position, found


def _scan(  # noqa: PLR0913 - `PyAvFrames.scan`'s, over the open file
    source: BinaryIO,
    line: Timeline,
    indices: numpy.ndarray,
    visit: Visit,
    layout: str,
    scale: float,
    sparse: bool,
) -> None:
    """Give `visit` each frame at `indices` (distinct, ascending) of the video stream of `source`, as `line` counts."""
    if not indices.size:
        return
    av = container.load_av()
    with container.open_container(av, source) as opened:
        stream = opened.streams[line.stream]
        stream.codec_context.thread_type = "AUTO"
        if sparse:
            frames = _sought(opened, stream, line, indices)
        else:
            if line.span_ns is not None:
                _seek(opened, stream, line.origin_ns, line.span_ns[0])
            frames = picked(_decoded(opened, stream, line.origin_ns), line.span_ns, indices)
        for position, frame in frames:
            visit(position, _converted(frame, (frame.width, frame.height), layout, scale))
