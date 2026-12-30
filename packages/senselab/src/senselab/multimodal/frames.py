"""Video frames inside a worker: their times, the choice at a rate, and the digest that names a clip of a video.

A clip is a span of its source's first video stream: the frames at or after the span's start and before its end; its
audio is the crop of its source's demuxed audio. Imports are stdlib, numpy and `senselab_worker`; `av` loads when a
container is first read. `StubFrames` reads the uncompressed AVI of
`senselab_core.testing.synth_video`, so the fake stack needs no container library.
"""

import itertools
import math
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from typing import Any, BinaryIO, Final, NamedTuple, TypeVar

import numpy
from senselab_worker import container
from senselab_worker.canonical import jcs_dumps
from senselab_worker.chunked import through_checked
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.hashing import DEFAULT_CHUNK_SIZE, chunk_digest, content_root
from senselab_worker.units import NS_PER_S

__all__ = [
    "EARLY_NS",
    "RATE_DENOMINATOR_MAX",
    "TIME_GRID_NS",
    "FrameDigest",
    "PyAvFrames",
    "Range",
    "Regular",
    "StubFrames",
    "Taken",
    "Timeline",
    "at_rate",
    "check_init",
    "clip_timeline",
    "declared",
    "digested",
    "early_of",
    "gray",
    "load",
    "on_grid",
    "require_grid",
    "require_video",
    "rgb",
    "rgb_of",
    "native_rate",
    "near_misses",
    "stored",
    "timeline_of",
]

NOT_ASCENDING = "the video's frames are not in time order, so their positions are not defined"
INT64 = "<q"
"""The struct format of a frame's time in the digested stream."""
TIME_GRID_NS = 1_000_000  # invariant: the grid of `video-frames@7`, a millisecond
BYTE_BITS = 8  # invariant: the bits of a byte
EARLIEST_TICKS = -(1 << 62)  # invariant: a timestamp before any container's first packet, within int64

Read = TypeVar("Read")
Span = tuple[int, int]
"""A clip's `[start, end)` in ns on its source container's clock."""
Range = tuple[int, int]
"""The frames `[first, stop)` of a timeline."""
See = Callable[[int, int, Any, Fraction], bool]
"""What `visit` calls with each frame's index, its time in ns from the video's zero, the decoded frame (`rgb` reads
it) and how long before an instant it may read and be its frame (`early_of`); False stops the pass."""
Frame = tuple[int, str, tuple[int, int], numpy.ndarray]
"""A decoded frame: its time in ns on the container's clock, pixel layout, (width, height) and pixels."""


EARLY_NS: Final = 100_000  # invariant: derivation in config-derivations.md, under multimodal/frames.py
"""The least time, in ns, by which a frame may read before an instant and still be its frame."""


def on_period(elapsed_ns: int, rate: Fraction | None) -> bool:
    """Return whether `elapsed_ns` is a whole number of frames at `rate`, to the ns; False for no rate."""
    if rate is None:
        return False
    frames = round(elapsed_ns * rate / NS_PER_S)
    return abs(elapsed_ns - frames * NS_PER_S / rate) <= 1


def early_of(tick_ns: Fraction | int, exact: bool) -> Fraction:
    """Return how long before an instant a frame may read and be its frame: the times' rounding error, or `EARLY_NS`.

    The larger of the two. The error is half of `tick_ns`, the container's tick, and zero for `exact` times: those all
    whole frames of the stream's stated rate apart (`on_period`).
    """
    return Fraction(EARLY_NS) if exact else max(Fraction(EARLY_NS), Fraction(tick_ns) / 2)


def _early(times: numpy.ndarray, tick_ns: Fraction | int, rate: Fraction | None) -> Fraction:
    """Return `early_of` for frames at `times` of a stream that states `rate`."""
    return early_of(tick_ns, all(on_period(t, rate) for t in (times - times[0]).tolist()))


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
    early_ns: Fraction = Fraction(EARLY_NS)
    """How long before an instant a frame may read and be its frame (`early_of` the container's tick)."""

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
    times_ns: Sequence[int] | numpy.ndarray,
    rate: Fraction | float | None,
    origin_ns: int = 0,
    stream: int = 0,
    tick_ns: Fraction | int = 0,
) -> Timeline:
    """Return the timeline of frames at `times_ns`; a lone frame takes its step from the declared `rate`.

    `tick_ns` is the container's tick, which the times are rounded to; 0 for exact times.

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
    step, stated = max(step, 1), declared(rate)
    return Timeline(
        times, step, int(times[-1]) + step, origin_ns, stream, None, None, stated, _early(times, tick_ns, stated)
    )


def on_grid(t_ns: int) -> int:
    """Return `t_ns` rounded to `TIME_GRID_NS`, half up."""
    return (t_ns + TIME_GRID_NS // 2) // TIME_GRID_NS * TIME_GRID_NS


def clip_timeline(  # noqa: PLR0913 - the clip, and what its container states of the stream
    source_ns: Sequence[int],
    span: Span,
    origin_ns: int = 0,
    stream: int = 0,
    rate: Fraction | float | None = None,
    tick_ns: Fraction | int = 0,
) -> Timeline:
    """Return the timeline of a clip whose frames are at `source_ns` on its source's clock, over `span`.

    The clip's zero is its span's start; times and the end are taken on the grid, then from the zero, as the digest
    takes them. The step is the median spacing, or the clip's length for one frame. `rate` is the stream's declared
    frame rate and `tick_ns` the container's tick.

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
    stated = declared(rate)
    return Timeline(times, max(step, 1), end, origin_ns, stream, raw, span, stated, _early(raw, tick_ns, stated))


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


class Regular:
    """Chooses frames at a constant rate by their own times: the first at or after each instant `start + k / fps`.

    A frame up to `early_ns` before an instant is at it. A frame is chosen once: one that comes after several instants
    is the frame of the last of them, and the others have none.
    """

    def __init__(self, fps: Fraction, start_ns: Fraction | int = 0) -> None:
        """Choose at `fps`, instant 0 at `start_ns`.

        Raises:
            ContentFault: if `fps` is not positive.
        """
        if not fps > 0:
            raise ContentFault(f"the frame rate must be positive, got {fps}")
        self._per_ns = fps / NS_PER_S
        self._start = start_ns
        self._next = 0

    def reached(self, t_ns: Fraction | int, early_ns: Fraction | int = EARLY_NS) -> int:
        """Return the last instant at or before `t_ns`, or up to `early_ns` after it."""
        return math.floor((t_ns + early_ns - self._start) * self._per_ns)

    def takes(self, t_ns: Fraction | int, early_ns: Fraction | int = EARLY_NS) -> int | None:
        """Return the instant the frame that reads `t_ns` is chosen for, or None; frames come in time order."""
        instant = self.reached(t_ns, early_ns)
        if instant < self._next:
            return None
        self._next = instant + 1
        return instant


class Taken(NamedTuple):
    """The frames of a timeline chosen at a constant rate."""

    frames: numpy.ndarray
    """The index of each frame taken, ascending."""
    instants: numpy.ndarray
    """The instant of each, counted from the first frame: `k` is `k / fps` after it. A gap skips instants."""
    whole: int
    """How many periods of `1 / fps` fit between the first frame and the end."""
    late: numpy.ndarray
    """The instants whose frame may be one too late by the rounding of the times: the frame before it reads before the
    instant by more than the tolerance and at most twice it. Empty unless the tolerance is half a tick."""
    passed_over: numpy.ndarray
    """The same where the tolerance is `EARLY_NS`, so the rounding does not explain it. Both are empty for frames at a
    constant rate."""


def near_misses(
    times: Sequence[Fraction | int], found: Iterable[tuple[int, int]], fps: Fraction, early: Fraction | int
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return `Taken.late` and `Taken.passed_over` of the frames `found`, `(index, instant)`, chosen with `early`.

    `times` are counted from instant 0.
    """
    near = numpy.array(
        [k for i, k in found if i and times[i] >= (at := k * NS_PER_S / fps) + 1 and at - times[i - 1] <= 2 * early],
        dtype=numpy.int64,
    )
    none = numpy.empty(0, dtype=numpy.int64)
    return (near, none) if early > EARLY_NS else (none, near)


def at_rate(line: Timeline, fps: Fraction) -> Taken:
    """Return the frames `Regular` chooses from `line` at `fps`, instant 0 at its first frame.

    Frames at a constant rate (`native_rate`) are at the exact times their rounded ones stand for, so a rate that
    divides it takes every `d`th; other frames are at the times read from the container, early by up to
    `line.early_ns`. A rate above the frames' own takes every frame.

    Raises:
        ContentFault: if `fps` is not positive.
    """
    rate, (read, (_, stop)) = native_rate(line), line.on_source()
    times: Sequence[Fraction | int]
    if rate is None:
        times, end, early = (read - read[0]).tolist(), Fraction(int(stop - read[0])), line.early_ns
    else:
        times, end = [i * NS_PER_S / rate for i in range(read.size)], read.size * NS_PER_S / rate
        early = Fraction(EARLY_NS)
    regular = Regular(fps)
    found = [(index, instant) for index, t in enumerate(times) if (instant := regular.takes(t, early)) is not None]
    late, passed_over = near_misses(times, found if rate is None else (), fps, early)
    taken = numpy.array(found, dtype=numpy.int64)
    return Taken(taken[:, 0], taken[:, 1], regular.reached(end, early), late, passed_over)


class FrameDigest:
    """The content root of a clip: its frames, on the chunk grid of a file's content identity.

    The digested stream is a header (the grid, the pixel layout, with the rotation the file states if any, and the
    stored frame size), then each frame's time and its pixel bytes as decoded, then the clip's length and frame count.
    A time is in ns from the clip's zero, both rounded to `TIME_GRID_NS` first, as little-endian int64. The stream is
    cut into `chunk_size`-byte chunks, each digested as a file's chunk is, and `finish` returns `content_root` over
    them.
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


def reduced(width: int, height: int, long_side: float) -> tuple[int, int]:
    """Return the `(width, height)` of a frame reduced to `long_side` on its longer side, each even and at least 2."""
    longest = max(width, height)
    even = [max(2, round(side * long_side / longest / 2) * 2) for side in (width, height)]
    return even[0], even[1]


def stored(frame: Any) -> numpy.ndarray:  # noqa: ANN401 - a decoded frame
    """Return the bytes of a decoded `frame`'s pixels in its own layout.

    The planes come in order, each row without the padding after its last pixel, then the palette of a layout that has
    one.

    Raises:
        ContentFault: naming the layout, if the frame holds no plane.
    """
    if not frame.planes:
        raise ContentFault(f"a frame of layout {frame.format.name!r} holds no pixels that can be read")
    planes = [_plane(frame, i) for i in range(len(frame.planes))]
    if frame.format.has_palette:
        _, palette = frame.to_ndarray()
        planes.append(numpy.asarray(palette).reshape(-1))
    return numpy.concatenate(planes)


class Upright:
    """A decoded frame whose file states a rotation, read turned by it: its size and pixels are the upright ones."""

    def __init__(self, frame: Any, degrees: int) -> None:  # noqa: ANN401 - a decoded frame
        """Turn `frame`, kept as it is stored, by `degrees` counterclockwise, a multiple of 90."""
        self.frame, self.degrees = frame, degrees
        self._swapped = degrees % 180 != 0
        self.width, self.height = self._turned(frame.width, frame.height)

    def _turned(self, width: int, height: int) -> tuple[int, int]:
        return (height, width) if self._swapped else (width, height)

    @property
    def key_frame(self) -> bool:
        """Whether the frame is a keyframe."""
        return bool(self.frame.key_frame)

    def to_ndarray(  # noqa: D102 - PyAV's method
        self,
        format: str,  # noqa: A002 - PyAV's keyword
        width: int | None = None,
        height: int | None = None,
    ) -> numpy.ndarray:
        across, down = self._turned(width or self.width, height or self.height)
        pixels = self.frame.to_ndarray(format=format, width=across, height=down)
        return numpy.ascontiguousarray(numpy.rot90(pixels, self.degrees // 90))


class _Fitted:
    """A decoded frame read at the size of another."""

    def __init__(self, frame: Any, size: tuple[int, int]) -> None:  # noqa: ANN401 - a decoded frame
        self.frame, (self.width, self.height) = frame, size

    def to_ndarray(  # noqa: D102 - PyAV's method
        self,
        format: str,  # noqa: A002 - PyAV's keyword
        width: int | None = None,
        height: int | None = None,
    ) -> numpy.ndarray:
        return numpy.asarray(
            self.frame.to_ndarray(format=format, width=width or self.width, height=height or self.height)
        )


def fitted(frame: Any, size: tuple[int, int]) -> Any:  # noqa: ANN401 - a decoded frame
    """Return a decoded `frame` as one of `size` (width, height): itself, or read scaled to it.

    Raises:
        UnsupportedInput: if its shape is another, by more than a side's two pixels of rounding.
    """
    (width, height), found = size, (frame.width, frame.height)
    if found == size:
        return frame
    if abs(found[0] * height - found[1] * width) > 2 * max(size):
        raise UnsupportedInput(
            f"the video's frames change their shape, from {width} x {height} to {found[0]} x {found[1]} pixels"
        )
    return _Fitted(frame, size)


FLIPPED = (1, 0, 0, -1)  # invariant: the display matrix that mirrors top to bottom and turns nothing


def upright(frame: Any, held: int | None) -> tuple[Any, int]:  # noqa: ANN401 - a decoded frame
    """Return a decoded `frame` as its stream says it is shown, itself without a rotation, else `Upright`, and the turn.

    A rotation belongs to the stream, and only some of its frames may state it: `held` is the turn of the frames before
    this one, in degrees counterclockwise, which a frame that states none has too; None at the stream's first frame.

    Raises:
        UnsupportedInput: if the display matrix the file states mirrors the frame, or turns it by no multiple of 90
            degrees, or by another angle than `held`.
    """
    matrix = container.display_matrix(frame)
    degrees = held if matrix is None and held is not None else container.rotation_of(matrix)
    if degrees is None:
        way = "" if matrix == FLIPPED else ": make it upright first with `video.standardize`"
        raise UnsupportedInput(
            f"the video's display matrix mirrors its frames or turns them by no multiple of 90 degrees{way}"
        )
    if held is not None and degrees != held:
        raise UnsupportedInput(f"the video's rotation changes from {held} to {degrees} degrees; only one can be read")
    return (Upright(frame, degrees) if degrees else frame), degrees


def _form(t_ns: int, frame: Any) -> Frame:  # noqa: ANN401 - a decoded frame
    """Return a frame as `digested` takes it: as stored, a rotation named with its layout."""
    held, turn = (frame.frame, f", turned {frame.degrees}") if isinstance(frame, Upright) else (frame, "")
    return t_ns, f"{held.format.name}{turn}", (held.width, held.height), stored(held)


CHROMA_PROBE = 64  # invariant: a multiple of every layout's chroma group


def _plane(frame: Any, index: int) -> numpy.ndarray:  # noqa: ANN401 - a decoded frame
    """Return the bytes of plane `index` of `frame` without its rows' padding.

    A row of the only plane is whole chroma groups, so the last pixels of an odd width keep their chroma.
    """
    plane, layout = frame.planes[index], frame.format
    if len(frame.planes) == 1:
        group = CHROMA_PROBE // (layout.chroma_width(CHROMA_PROBE) or CHROMA_PROBE)
        row = -(-(-(-plane.width // group) * group) * layout.padded_bits_per_pixel // BYTE_BITS)
    else:
        row = plane.width * sum(-(-c.bits // BYTE_BITS) for c in layout.components if c.plane == index)
    rows = numpy.frombuffer(plane, numpy.uint8, plane.line_size * plane.height).reshape(plane.height, plane.line_size)
    return rows[:, :row].reshape(-1)


def rgb(frame: Any, long_side: float | None = None) -> numpy.ndarray:  # noqa: ANN401 - a decoded frame
    """Return the `(height, width, 3)` uint8 RGB pixels of a decoded `frame`.

    A frame with a longer side over `long_side` is `reduced` to it; any other, and every frame when it is None, is read
    as it is.
    """
    return _pixels_in("rgb24", frame, long_side)


def gray(frame: Any, long_side: float | None = None) -> numpy.ndarray:  # noqa: ANN401 - a decoded frame
    """Return the `(height, width)` uint8 brightness of a decoded `frame`, reduced as by `rgb`."""
    return _pixels_in("gray", frame, long_side)


def _pixels_in(layout: str, frame: Any, long_side: float | None) -> numpy.ndarray:  # noqa: ANN401 - a decoded frame
    """Return the pixels of `frame` in `layout`, reduced as by `rgb`."""
    if long_side is None or max(frame.width, frame.height) <= long_side:
        return numpy.asarray(frame.to_ndarray(format=layout))
    width, height = reduced(frame.width, frame.height, long_side)
    return numpy.asarray(frame.to_ndarray(format=layout, width=width, height=height))


def _ascending(decoded: Iterable[tuple[int, Any]]) -> Iterator[tuple[int, Any]]:
    """Yield the `(time_ns, frame)` of `decoded`.

    Raises:
        ContentFault: at a time before the last one.
    """
    previous = None
    for t, frame in decoded:
        if previous is not None and t < previous:
            raise ContentFault(NOT_ASCENDING)
        previous = t
        yield t, frame


def rgb_of(
    decoded: Iterable[tuple[int, Any]],  # noqa: ANN401
    span: Span | None,
    indices: numpy.ndarray,
    long_side: int | None = None,
) -> numpy.ndarray:
    """Return the `(len(indices), height, width, 3)` uint8 RGB frames at `indices` of the frames `decoded`.

    `decoded` are `(time_ns, frame)` in time order; each frame taken is read by `rgb`. With a `span`, position
    0 is the first frame at or after its start and the frames at or after its end are not read; frames before the start
    (where a seek landed) are dropped. Decoding stops after the last index, and a frame taken more than once is
    converted once.

    Raises:
        ContentFault: if the times do not ascend, or an index is past the last frame.
    """
    wanted = numpy.asarray(indices, dtype=numpy.int64)
    last = int(wanted.max()) if wanted.size else -1
    needed = set(wanted.tolist())
    held: dict[int, numpy.ndarray] = {}
    position = 0
    for t, frame in _ascending(decoded):
        if span is not None:
            if t >= span[1]:
                break
            if t < span[0]:
                continue
        if position in needed:
            held[position] = rgb(frame, long_side)
        position += 1
        if position > last:
            break
    if position <= last:
        raise ContentFault(f"the item holds {position} frames, position {last} was asked")
    return numpy.stack([held[i] for i in wanted.tolist()]) if wanted.size else numpy.zeros((0, 0, 0, 3), numpy.uint8)


def _shown(decoded: Iterable[tuple[int, Any]], see: See, tick_ns: Fraction | int, rate: Fraction | None) -> list[int]:
    """Show `see` each `(time_ns, frame)` of `decoded` until it returns False, and return the times shown.

    The times are rounded to `tick_ns` and the stream states `rate`; they count as exact until a frame is off a period.

    Raises:
        ContentFault: if the times do not ascend.
    """
    times: list[int] = []
    exact = True
    for t, frame in _ascending(decoded):
        times.append(t)
        exact = exact and on_period(t - times[0], rate)
        if not see(len(times) - 1, t, frame, early_of(tick_ns, exact)):
            break
    return times


def _shown_at(line: Timeline, indices: numpy.ndarray, frame_at: Callable[[int], Any], see: See) -> None:
    """Show `see` the frames at the distinct `indices` of `line`, ascending, until it returns False.

    `frame_at` takes a frame's position; it is asked for each once, ascending.

    Raises:
        ContentFault: if an index is past the last frame.
    """
    size = line.times_ns.size
    for index in numpy.unique(indices).tolist():
        if index >= size:
            raise ContentFault(f"the item holds {size} frames, position {index} was asked")
        if not see(index, int(line.times_ns[index]), frame_at(index), line.early_ns):
            return


def _inside(decoded: Iterable[tuple[int, Any]], span: Span) -> Iterator[tuple[int, Any]]:
    """Yield the `(time_ns, frame)` of `decoded` at or after the start of `span` and before its end.

    Raises:
        ContentFault: if the times do not ascend.
    """
    read = itertools.takewhile(lambda f: f[0] < span[1], _ascending(decoded))
    return ((t, frame) for t, frame in read if t >= span[0])


def _on_clip(decoded: Iterable[tuple[int, Any]], span: Span) -> Iterator[tuple[int, Any]]:
    """Yield the frames of `decoded` inside `span`, each with its time on the clip's own clock."""
    zero = on_grid(span[0])
    return ((on_grid(t) - zero, frame) for t, frame in _inside(decoded, span))


def _shown_whole(
    frames: Iterable[tuple[Frame, Any]], span: Span, see: See, rate: Fraction | None
) -> tuple[list[int], str | None]:
    """Show `see` the frames of a clip as `_shown` does, and return the span's frame times and root.

    `frames` are the span's, each as `digested` takes it, with the frame `see` is given. All of the span is read, also
    when `see` stops. `rate` is the one the stream states.
    """
    digest, zero = FrameDigest(span[0]), on_grid(span[0])
    times: list[int] = []

    def passing() -> Iterator[tuple[int, Any]]:
        for (t, layout, size, pixels), frame in frames:
            digest.frame(layout, size, t, pixels)
            times.append(t)
            yield on_grid(t) - zero, frame

    rest = passing()
    _shown(rest, see, TIME_GRID_NS, rate)
    for _ in rest:
        pass
    return times, digest.finish(span[1]) if digest.frames else None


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
        self.height, self.width = pixels.shape[:2]

    def to_ndarray(  # noqa: D102 - PyAV's method
        self,
        format: str,  # noqa: A002 - PyAV's keyword
        width: int | None = None,
        height: int | None = None,
    ) -> numpy.ndarray:
        assert format in ("rgb24", "gray")
        rows = numpy.arange(height or self.height) * self.height // (height or self.height)
        columns = numpy.arange(width or self.width) * self.width // (width or self.width)
        found = self._pixels[numpy.ix_(rows, columns)][..., ::-1]
        return found if format == "rgb24" else numpy.asarray(found.mean(axis=2), dtype=numpy.uint8)


class StubFrames:
    """The fake stack's frames: the video of the uncompressed AVI of `synth_video`."""

    LAYOUT = "bgr24"

    @staticmethod
    def read(data: bytes) -> tuple[Timeline, list[numpy.ndarray]]:
        """Return the timeline and the `(height, width, 3)` frames of the AVI in `data`."""
        if b"avih" not in data:
            raise container.UnreadableContainer("not the AVI of `synth_video`")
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

    def pixels(self, video: Mapping[str, Any], indices: numpy.ndarray, long_side: int | None = None) -> numpy.ndarray:
        """Return the RGB frames at `indices` of the checked file `video` names, or of its span for a clip.

        Each is reduced to `long_side` as `rgb` does.

        Raises:
            ContentFault: if the file differs from its stamp or an index is past the last frame.
        """
        data = through_checked(video, lambda file: file.read())
        span = _span(video)
        start, end = (0, 1 << 62) if span is None else span
        found = [(t, _Rgb(pixels)) for t, _, _, pixels in self.frames(data, start, end)]
        return rgb_of(found, None, indices, long_side)

    def visit(self, video: Mapping[str, Any], see: See, line: Timeline | None = None) -> Timeline:
        """Show `see` the frames in order and return the timeline, as `PyAvFrames.visit`."""
        data = through_checked(video, lambda file: file.read())
        whole, found = self.read(data)
        span = _span(video)
        if span is not None and line is None:
            frames = ((form, _Rgb(form[3])) for form in self.frames(data, *span))
            times, root = _shown_whole(frames, span, see, whole.declared_rate)
            _check_root(video, root)
            return clip_timeline(times, span, rate=whole.declared_rate)
        decoded = list(zip(whole.times_ns.tolist(), map(_Rgb, found), strict=True))
        if span is None:
            shown = _shown(decoded, see, 0, whole.declared_rate)
        else:
            shown = _shown(_on_clip(decoded, span), see, TIME_GRID_NS, whole.declared_rate)
        return timeline_of(shown, whole.declared_rate) if line is None else line

    def visit_at(self, video: Mapping[str, Any], see: See, line: Timeline, indices: numpy.ndarray) -> None:
        """Show `see` the frames at `indices`, as `PyAvFrames.visit_at`."""
        data = through_checked(video, lambda file: file.read())
        held = [_Rgb(pixels) for *_, pixels in self.frames(data, *line.on_source()[1])]
        _shown_at(line, indices, held.__getitem__, see)

    def size(self, video: Mapping[str, Any]) -> tuple[int, int]:
        """Return the `(width, height)` in pixels of the frames of the checked file `video` names."""
        height, width = self.read(through_checked(video, lambda file: file.read()))[1][0].shape[:2]
        return width, height

    def square(self, video: Mapping[str, Any]) -> bool:
        """Return True: the stub's pixels are as wide as high."""
        return True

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
    """PyAV over the checked container: decoded frame times for a timeline, a seek and a decode of a span for a clip.

    Frames are upright: a rotation the file states, as many phone videos do, is applied. Every method raises
    `UnsupportedInput` for a file that states a mirroring, an angle that is no multiple of 90 degrees, or a rotation
    that changes among the frames read.
    """

    def timeline(self, video: Mapping[str, Any]) -> Timeline:
        """Return the timeline of the first video stream of the checked file `video` names, or of a clip's span.

        A clip's span alone is decoded, and its root is checked.

        Raises:
            ContentFault: if the file has no video stream or no frame, differs from its stamp, or a clip's frames are
                not in time order or not the root it states.
        """
        span = _span(video)
        if span is not None:
            [(times, root)], found, origin = through_checked(video, lambda file: _spans_of(file, [span]))
            _check_root(video, root)
            return clip_timeline(times, span, origin, found["index"], found["frame_rate"], found[TICK])
        times, found, origin = through_checked(
            video, lambda file: _visited(file, None, lambda frames, _: [t for t, _ in frames])
        )
        return timeline_of(times, found["frame_rate"], origin, found["index"], found[TICK])

    def visit(self, video: Mapping[str, Any], see: See, line: Timeline | None = None) -> Timeline:
        """Show `see` the frames of the checked file `video` names, or of its span for a clip, in order; one is held.

        The result is the timeline: of the frames shown for a whole video, of the clip for a clip. One decode gives
        both and checks a clip's root, so a clip's span is read to its end. Given the `line` that `timeline` read, it
        is returned as it is, the root is not checked again and decoding stops when `see` does.

        Raises:
            ContentFault: as `timeline`, or if the frame times do not ascend.
        """
        span = _span(video)
        if span is not None and line is None:
            (times, root), found, origin = through_checked(
                video,
                lambda file: _visited(
                    file,
                    span,
                    lambda frames, of: _shown_whole(_formed(frames, span), span, see, declared(of["frame_rate"])),
                ),
            )
            _check_root(video, root)
            return clip_timeline(times, span, origin, found["index"], found["frame_rate"], found[TICK])

        def show(frames: Iterator[tuple[int, Any]], of: Mapping[str, Any]) -> list[int]:
            rate = declared(of["frame_rate"])
            if span is None:
                return _shown(frames, see, of[TICK], rate)
            return _shown(_on_clip(frames, span), see, TIME_GRID_NS, rate)

        shown, found, origin = through_checked(video, lambda file: _visited(file, span, show))
        return timeline_of(shown, found["frame_rate"], origin, found["index"], found[TICK]) if line is None else line

    def visit_at(self, video: Mapping[str, Any], see: See, line: Timeline, indices: numpy.ndarray) -> None:
        """Show `see` the frames at the distinct `indices` of the item `line` is the timeline of, ascending.

        Each is read from a seek to it, for a few frames spread over a long video. From the first that needs a read
        from the start on, all come from that one read. False from `see` ends it.

        Raises:
            ContentFault: if the file differs from its stamp, an index is past the last frame or a seek finds no frame.
        """
        through_checked(video, lambda file: _seen_at(file, see, line, indices))

    def size(self, video: Mapping[str, Any]) -> tuple[int, int]:
        """Return the `(width, height)` in pixels of the upright first frame of the checked file `video` names.

        Raises:
            ContentFault: if the file differs from its stamp or has no video stream or no frame.
        """
        return through_checked(video, lambda file: _visited(file, None, lambda frames, _: _size_of(frames))[0])

    def square(self, video: Mapping[str, Any]) -> bool:
        """Return whether the pixels of the checked file `video` names are as wide as high, or it does not say."""
        return through_checked(video, _square)

    def roots(self, video: Mapping[str, Any], spans: Sequence[Span]) -> list[tuple[list[int], str | None]]:
        """Return the frame times and root of each span of the source of the checked file `video` names.

        Raises:
            ContentFault: if the file differs from its stamp, a frame carries no time, or its frames are not in time
                order.
        """
        return through_checked(video, lambda file: _spans_of(file, spans))[0]

    def pixels(self, video: Mapping[str, Any], indices: numpy.ndarray, long_side: int | None = None) -> numpy.ndarray:
        """Return the RGB frames at `indices` of the checked file `video` names, or of its span for a clip.

        Each is reduced to `long_side` as `rgb` does.

        A clip is read from a seek to its span's start and decoding stops after the last index; the clip's root is
        checked by `timeline`, which the caller has read.

        Raises:
            ContentFault: if the file differs from its stamp, has no video stream, its frames are not in time order, or
                an index is past the last frame.
        """
        span = _span(video)
        return through_checked(video, lambda file: _rgb_frames(file, span, indices, long_side))


TICK = "tick_ns"
"""The key, in a decoded video stream's plain form, of its time base in ns."""


def _video_stream(streams: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    found = next((s for s in streams if s["kind"] == "video"), None)
    if found is None:
        raise ContentFault("the video has no video stream")
    return container.decodable(found)


def _origin(streams: Sequence[Mapping[str, Any]]) -> int:
    """Return the container's start: the earliest stream's."""
    return min(int(s["start_ns"]) for s in streams)


def _time_of(frame: Any, index: int, origin_ns: int) -> int:  # noqa: ANN401 - a decoded frame
    """Return the time of the decoded `frame` from `origin_ns`; `index` names it in a fault."""
    ticks = container.ticks_ns(frame.pts, frame.time_base)
    if ticks is None:
        raise ContentFault(f"frame {index} of the stream carries no time")
    return ticks - origin_ns


def _decoded(
    opened: Any,  # noqa: ANN401 - av objects
    stream: Any,  # noqa: ANN401
    origin_ns: int,
    turn: int | None = None,
) -> Iterator[tuple[int, Any]]:
    """Yield each frame the stream decodes to from where `opened` is, `upright`, with its time from `origin_ns`.

    `turn` is the stream's rotation where it is known; without it, that of the first frame read.
    """
    for index, frame in enumerate(opened.decode(stream)):
        t = _time_of(frame, index, origin_ns)
        shown, turn = upright(frame, turn)
        yield t, shown


class _Sought:
    """The frames of an open container's video stream from any time on, as a read of the whole stream gives them."""

    def __init__(self, av: Any, opened: Any, stream: Any, origin_ns: int) -> None:  # noqa: ANN401 - av objects
        """Take `opened`, just opened, whose container starts at `origin_ns`; its first frame is decoded.

        Raises:
            ContentFault: if the first frame carries no time.
            UnsupportedInput: as `upright`.
        """
        self._av, self._opened, self._stream, self._origin = av, opened, stream, origin_ns
        self._first: int | None = None
        self._turn: int | None = None
        """The time and the turn of the first frame; None for one that does not decode."""
        self.reached = True
        """Whether each time asked for after the first frame's was reached by a seek, not by a read from the start."""
        if (first := container.first_frame(av, opened, stream)) is not None:
            _, self._turn = upright(first, None)
            self._first = _time_of(first, 0, origin_ns)

    def since(self, t_ns: int, end_ns: int) -> Iterator[tuple[int, Any]]:
        """Yield `(time_ns, frame)` in order from a frame before `t_ns` on, or from the stream's first frame.

        So every frame at `t_ns` is among them, also where several share that time. A seek that lands too late is
        repeated from further back. The stream is read from its start where that finds nothing, where frames decode
        without a keyframe, and where the file does not state the time of each frame up to `end_ns`.

        Raises:
            ContentFault: if the stream cannot be read from its start again.
        """
        tick_ns = Fraction(self._stream.time_base) * NS_PER_S
        back: Fraction | int = 0
        while t_ns - back > (self._first or 0):
            read, landed = self._landed(t_ns - back)
            if landed is not None and not landed[1].key_frame:
                break
            if landed is not None and landed[0] < t_ns:
                if self._stated(t_ns - back, end_ns):
                    read, again = self._landed(t_ns - back)
                    if again is not None and again[0] == landed[0]:
                        return itertools.chain([again], read)
                break
            back = max(2 * back, tick_ns, 0 if landed is None else landed[0] - t_ns)
        self.reached = self.reached and t_ns <= (self._first or 0)
        return self._from_the_start()

    def _seek(self, at_ns: Fraction | int) -> None:
        ticks = Fraction(self._origin + at_ns, NS_PER_S) / self._stream.time_base
        self._opened.seek(int(ticks), stream=self._stream, backward=True, any_frame=False)

    def _landed(self, at_ns: Fraction | int) -> tuple[Iterator[tuple[int, Any]], tuple[int, Any] | None]:
        """Seek to `at_ns`; return the first frame that decodes there, None if none does, after those that follow it."""
        read = _decoded(self._opened, self._stream, self._origin, self._turn)
        try:
            self._seek(at_ns)
            return read, next(read, None)
        except self._av.error.FFmpegError:
            return read, None

    def _stated(self, at_ns: Fraction | int, end_ns: int) -> bool:
        """Return whether the file states a time for each packet from a seek to `at_ns` up to `end_ns`.

        A packet that shares its time with others in the file has no position of its own.
        """
        until = Fraction(self._origin + end_ns, NS_PER_S) / self._stream.time_base
        packets = (p for p in self._opened.demux(self._stream) if p.size)
        try:
            self._seek(at_ns)
            return all(
                p.pos is not None for p in itertools.takewhile(lambda p: p.dts is None or p.dts < until, packets)
            )
        except self._av.error.FFmpegError:
            return False

    def _from_the_start(self) -> Iterator[tuple[int, Any]]:
        try:
            self._opened.seek(EARLIEST_TICKS, stream=self._stream, backward=True, any_frame=False)
        except self._av.error.FFmpegError:
            self._opened.seek(self._stream.start_time or 0, stream=self._stream, backward=True, any_frame=False)
        read = _decoded(self._opened, self._stream, self._origin, self._turn)
        first = next(read, None)
        if self._first is not None and (first is None or first[0] != self._first):
            found = "no frame" if first is None else f"one at {first[0]} ns"
            raise ContentFault(f"the video's first frame is at {self._first} ns, and a seek to its start gives {found}")
        return itertools.chain([] if first is None else [first], read)


def _formed(decoded: Iterable[tuple[int, Any]], span: Span) -> Iterator[tuple[Frame, Any]]:
    """Yield the frames of `decoded` inside `span` as `digested` takes them, each with the frame itself."""
    for t, frame in _inside(decoded, span):
        yield _form(t, frame), frame


def _spans_of(
    source: BinaryIO, spans: Sequence[Span]
) -> tuple[list[tuple[list[int], str | None]], Mapping[str, Any], int]:
    """Return each span's frame times and root, the video stream's plain form and the container's start.

    The video stream is decoded from a seek to the earliest start up to the latest end.
    """
    whole = min(s for s, _ in spans), max(e for _, e in spans)
    return _visited(source, whole, lambda frames, _: digested(spans, (form for form, _ in _formed(frames, whole))))


def _visited(
    source: BinaryIO, span: Span | None, read: Callable[[Iterator[tuple[int, Any]], Mapping[str, Any]], Read]
) -> tuple[Read, Mapping[str, Any], int]:
    """Return `read` of the decoded frames of `source`'s video stream, from one before `span`'s start when given.

    The stream's rotation is that of its first frame, which is read before the seek: the frames from there on may not
    state it. `read` is also given the video stream's plain form with its `TICK`, which is returned next, then the
    container's start.
    """
    av = container.load_av()
    with container.open_container(av, source) as opened:
        streams = container.streams_of(opened)
        found = _video_stream(streams)
        origin = _origin(streams)
        video = opened.streams[found["index"]]
        found = {**found, TICK: Fraction(video.time_base) * NS_PER_S}
        if span is None or span[0] <= 0:
            frames = _decoded(opened, video, origin)
        else:
            frames = _Sought(av, opened, video, origin).since(*span)
        return read(frames, found), found, origin


def _rgb_frames(source: BinaryIO, span: Span | None, indices: numpy.ndarray, long_side: int | None) -> numpy.ndarray:
    """Return the RGB frames at `indices` of the video stream of `source`, or of `span` of it."""
    return _visited(source, span, lambda frames, _: rgb_of(frames, span, indices, long_side))[0]


def _size_of(decoded: Iterator[tuple[int, Any]]) -> tuple[int, int]:
    """Return the `(width, height)` of the first frame of `decoded`.

    Raises:
        ContentFault: if there is none.
    """
    found = next(decoded, None)
    if found is None:
        raise ContentFault("the video has no frame")
    return int(found[1].width), int(found[1].height)


def _square(source: BinaryIO) -> bool:
    """Return whether the pixels of the first video stream of `source` are shown square, or it does not say."""
    with container.open_container(container.load_av(), source) as opened:
        stream = opened.streams[_video_stream(container.streams_of(opened))["index"]]
        return (stream.sample_aspect_ratio or 1) == 1


def _numbered(decoded: Iterable[tuple[int, Any]]) -> Iterator[tuple[tuple[int, int], Any]]:
    """Yield each frame of `decoded` with its time and how many before it share that time."""
    for _, alike in itertools.groupby(_ascending(decoded), key=lambda f: f[0]):
        yield from (((t, number), frame) for number, (t, frame) in enumerate(alike))


def _seen_at(source: BinaryIO, see: See, line: Timeline, indices: numpy.ndarray) -> None:
    """Show `see` the frames at `indices` of the video stream of `source`, as `PyAvFrames.visit_at`."""
    av, times = container.load_av(), line.on_source()[0]
    with container.open_container(av, source) as opened:
        frames = _Sought(av, opened, opened.streams[line.stream], line.origin_ns)
        read: Iterator[tuple[tuple[int, int], Any]] = iter(())

        def sought(index: int) -> Any:  # noqa: ANN401 - a decoded frame
            nonlocal read
            at_ns = int(times[index])
            wanted = at_ns, index - int(numpy.searchsorted(times, at_ns, "left"))
            if frames.reached:
                read = _numbered(frames.since(at_ns, at_ns + 1))
            place, found = next((f for f in read if f[0] >= wanted), (None, None))
            if place != wanted:
                raise ContentFault(f"no frame of the stream is at {at_ns} ns after a seek to it")
            return found

        _shown_at(line, indices, sought, see)
