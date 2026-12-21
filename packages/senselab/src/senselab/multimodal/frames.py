"""Video frames inside a worker: their times, the sampling rule, clips cut from them and the digest that names a clip.

Imports are stdlib, numpy and `senselab_worker`; `av` loads when a container is first read. `StubFrames` reads the
uncompressed AVI of `senselab_core.testing.synth_video`, so the fake stack needs no container library.
"""

import json
import struct
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO, NamedTuple

import numpy
from senselab_worker import container
from senselab_worker.canonical import jcs_dumps
from senselab_worker.chunked import through_checked
from senselab_worker.faults import ContentFault
from senselab_worker.hashing import DEFAULT_CHUNK_SIZE, chunk_digest, content_root
from senselab_worker.units import NS_PER_S

__all__ = [
    "FrameDigest",
    "PyAvFrames",
    "Range",
    "StubFrames",
    "Timeline",
    "check_init",
    "load",
    "sample",
    "timeline_of",
]

INT64 = "<q"
"""The struct format of a frame's time in the digested stream."""
STUB_MAGIC = b"SLVC\n"


class Timeline(NamedTuple):
    """The frames of a video's first video stream on the container's clock."""

    times_ns: numpy.ndarray
    """Each frame's time in ns from the container's start, ascending."""
    step_ns: int
    """The frame step: the median spacing, so a frame lasts this long."""
    end_ns: int
    """The video's end: its last frame's time plus the step."""
    origin_ns: int = 0
    """The container's start in stream time, which `times_ns` are counted from."""
    stream: int = 0
    """The stream's index in the container."""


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
    """The content root of a clip's decoded frames, on the chunk grid of a file's content identity.

    The digested stream is a header (the pixel layout and frame size), then each frame's time in ns from the first
    frame as little-endian int64 and its pixel bytes, then the frame count. It is cut into `chunk_size`-byte chunks,
    each digested as a file's chunk is, and `finish` returns `content_root` over them.
    """

    def __init__(self, layout: str, size: tuple[int, int], chunk_size: int = DEFAULT_CHUNK_SIZE) -> None:
        """Start the stream of frames of `size` (width, height) in pixel format `layout`."""
        self._chunk_size = chunk_size
        self._buffer = bytearray(self.stream_header(layout, size))
        self._chunks: list[str] = []
        self._count = 0

    @staticmethod
    def stream_header(layout: str, size: tuple[int, int]) -> bytes:
        """Return the bytes the stream starts with."""
        return jcs_dumps({"layout": layout, "size": list(size)})

    def update(self, t_ns: int, pixels: numpy.ndarray) -> None:
        """Add the frame at `t_ns` from the first frame, whose pixels are `pixels`."""
        self._buffer += struct.pack(INT64, t_ns)
        self._buffer += numpy.ascontiguousarray(pixels).tobytes()
        self._count += 1
        self._flush(False)

    def finish(self) -> str:
        """Return the root over the stream's chunks; the digest takes no more frames."""
        self._buffer += jcs_dumps({"frames": self._count})
        self._flush(True)
        return content_root(self._chunk_size, self._chunks)

    def _flush(self, last: bool) -> None:
        while len(self._buffer) >= self._chunk_size or (last and self._buffer):
            self._chunks.append(chunk_digest(bytes(self._buffer[: self._chunk_size])))
            del self._buffer[: self._chunk_size]


Range = tuple[int, int]
"""The frames `[first, stop)` of a timeline that a clip holds."""


class StubFrames:
    """The fake stack's frames: the uncompressed AVI of `synth_video`, cut into files of a stub format."""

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

    def timeline(self, video: Mapping[str, Any]) -> Timeline:
        """Return the timeline of the checked AVI `video` names."""
        return self.read(through_checked(video, lambda file: file.read()))[0]

    def cut(
        self,
        video: Mapping[str, Any],
        ranges: Sequence[Range],
        paths: Sequence[Path],
        settings: Mapping[str, Any],
        line: Timeline,
    ) -> list[str]:
        """Write each range of the AVI's frames to its path and return the frames' root, one per range."""
        found = self.read(through_checked(video, lambda file: file.read()))[1]
        roots = []
        for (first, stop), path in zip(ranges, paths, strict=True):
            origin = int(line.times_ns[first])
            height, width, _ = found[first].shape
            digest = FrameDigest("bgr24", (width, height))
            times = [int(line.times_ns[i]) - origin for i in range(first, stop)]
            for t, pixels in zip(times, found[first:stop], strict=True):
                digest.update(t, pixels)
            head = json.dumps({"settings": dict(settings), "times_ns": times}, sort_keys=True).encode()
            path.write_bytes(STUB_MAGIC + head + b"\n" + b"".join(p.tobytes() for p in found[first:stop]))
            roots.append(digest.finish())
        return roots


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
    """PyAV over the checked container: packet times for a timeline, one pass of decoding for the clips."""

    def timeline(self, video: Mapping[str, Any]) -> Timeline:
        """Return the timeline of the first video stream of the checked file `video` names.

        Raises:
            ContentFault: if the file has no video stream or no frame, or differs from its stamp.
        """
        streams = through_checked(video, container.probe)
        found = next((s for s in streams if s["kind"] == "video"), None)
        if found is None:
            raise ContentFault("the video has no video stream")
        origin = min(int(s["start_ns"]) for s in streams)
        times = through_checked(video, lambda file: _packet_times(file, found["index"]))
        return timeline_of([t - origin for t in times], found["frame_rate"], origin, found["index"])

    def cut(
        self,
        video: Mapping[str, Any],
        ranges: Sequence[Range],
        paths: Sequence[Path],
        settings: Mapping[str, Any],
        line: Timeline,
    ) -> list[str]:
        """Write each range of the stream's frames to its path as H.264 and return their decoded frames' root.

        One pass decodes the stream; a frame goes to every clip whose range holds it. The root of a clip is of the
        frames its file decodes to, so it names what was kept.

        Raises:
            ContentFault: if the decoded frames are not the timeline's, or a frame has an odd side.
        """
        through_checked(video, lambda file: _cut(file, ranges, paths, settings, line))
        return [_decoded_root(path) for path in paths]


def _packet_times(source: BinaryIO, index: int) -> list[int]:
    av = container.load_av()
    with container.open_container(av, source) as opened:
        stream = opened.streams[index]
        return [int(container.ticks_ns(p.pts, p.time_base) or 0) for p in opened.demux(stream) if p.pts is not None]


def _cut(
    source: BinaryIO, ranges: Sequence[Range], paths: Sequence[Path], settings: Mapping[str, Any], line: Timeline
) -> None:
    av = container.load_av()
    pending = sorted(range(len(ranges)), key=lambda i: ranges[i][0])
    clips: dict[int, _Clip] = {}
    last = max(stop for _, stop in ranges)
    seen = 0
    try:
        with container.open_container(av, source) as opened:
            for index, frame in enumerate(opened.decode(opened.streams[line.stream])):
                at = int(container.ticks_ns(frame.pts, frame.time_base) or 0) - line.origin_ns
                expected = int(line.times_ns[index]) if index < line.times_ns.size else None
                if at != expected:
                    raise ContentFault(f"frame {index} decodes at {at} ns, the container lists {expected}")
                while pending and ranges[pending[0]][0] == index:
                    i = pending.pop(0)
                    clips[i] = _Clip(av, paths[i], frame, settings, line, at)
                for i, clip in list(clips.items()):
                    clip.write(frame, at)
                    if ranges[i][1] == index + 1:
                        clip.close()
                        del clips[i]
                seen = index + 1
                if seen >= last:
                    break
    finally:
        for clip in clips.values():
            clip.close()
    if seen < last:
        raise ContentFault(f"the stream decodes {seen} frames, the container lists {line.times_ns.size}")


class _Clip:
    """One clip's H.264 file in an MP4, its frames timed from the clip's first frame in ticks of `ticks_per_second`."""

    def __init__(  # noqa: PLR0913 - the library, the file, its first frame, the settings, the timeline and the origin
        self,
        av: Any,  # noqa: ANN401 - the av module
        path: Path,
        frame: Any,  # noqa: ANN401 - a decoded av frame
        settings: Mapping[str, Any],
        line: Timeline,
        origin_ns: int,
    ) -> None:
        if frame.width % 2 or frame.height % 2:
            raise ContentFault(f"a clip needs an even width and height, the frame is {frame.width}x{frame.height}")
        self._ticks = int(settings["ticks_per_second"])
        self._origin = origin_ns
        self._out = av.open(str(path), "w", format="mp4")
        self._stream = self._out.add_stream("libx264", rate=Fraction(NS_PER_S, line.step_ns))
        cctx = self._stream.cctx
        cctx.width, cctx.height, cctx.pix_fmt = frame.width, frame.height, "yuv420p"
        cctx.time_base = Fraction(1, self._ticks)
        cctx.options = {
            "crf": str(settings["crf"]),
            "preset": str(settings["preset"]),
            "threads": str(settings["threads"]),
        }

    def write(self, frame: Any, at_ns: int) -> None:  # noqa: ANN401 - a decoded av frame
        """Encode `frame`, which is at `at_ns` on the container's clock."""
        out = frame.reformat(format="yuv420p")
        out.pts = round(Fraction(at_ns - self._origin) * self._ticks / NS_PER_S)
        out.time_base = Fraction(1, self._ticks)
        for packet in self._stream.encode(out):
            self._out.mux(packet)

    def close(self) -> None:
        """Flush the encoder and finish the file."""
        for packet in self._stream.encode():
            self._out.mux(packet)
        self._out.close()


def _decoded_root(path: Path) -> str:
    """Return the `FrameDigest` root of the frames the file at `path` decodes to."""
    av = container.load_av()
    with av.open(str(path)) as opened:
        stream = opened.streams.video[0]
        digest: FrameDigest | None = None
        first = 0
        for frame in opened.decode(stream):
            at = int(container.ticks_ns(frame.pts, frame.time_base) or 0)
            if digest is None:
                digest, first = FrameDigest(frame.format.name, (frame.width, frame.height)), at
            digest.update(at - first, frame.to_ndarray())
    if digest is None:
        raise ContentFault(f"the clip {path.name} decodes to no frame")
    return digest.finish()
