"""A stand-in for the `av` module: streams and decoded audio frames, for tests of `senselab_worker.container`.

`install(monkeypatch, Container(streams, frames))` makes `av.open` return that container, whatever the source.
"""

import struct
import sys
import types
from collections.abc import Iterator, Sequence
from enum import IntFlag
from fractions import Fraction
from typing import Any, Protocol

import numpy

RATE = 8000
BLOCK = 1024
CHANNELS = 2


class Error(Exception):
    """The stand-in's `av.error.FFmpegError`."""


class InvalidDataError(Error):
    """The stand-in's `av.error.InvalidDataError`."""


class Disposition(IntFlag):
    """The one of PyAV's stream dispositions that is read: a picture attached to the file, such as a cover."""

    attached_pic = 1024


class Layout:
    """A channel layout of `CHANNELS` channels."""

    nb_channels = CHANNELS


class Context:
    """A stream's codec context: its `layout` and the codec fields given."""

    def __init__(self, name: str, **fields: Any) -> None:  # noqa: ANN401 - a stream's codec fields
        """Name the codec and set `fields` on it."""
        self.name = name
        self.layout = Layout()
        self.__dict__.update(fields)


class Stream:
    """A stream of `index` and `kind` (`"video"`, `"audio"`, ...), with PyAV's stream fields; others go to its codec.

    With `codec` None it has no codec context, as a stream PyAV has no decoder for.
    """

    def __init__(self, index: int, kind: str, **fields: Any) -> None:  # noqa: ANN401 - a stream's fields
        """Make the stream; its own are its times, rates and base, `frames` and `disposition`."""
        self.index, self.type = index, kind
        self.start_time, self.duration = fields.pop("start_time", None), fields.pop("duration", None)
        self.time_base = fields.pop("time_base", Fraction(1, 1000))
        self.average_rate, self.frames = fields.pop("average_rate", None), fields.pop("frames", 0)
        self.guessed_rate, self.base_rate = fields.pop("guessed_rate", None), fields.pop("base_rate", None)
        self.disposition = fields.pop("disposition", Disposition(0))
        codec = fields.pop("codec", "c")
        self.codec_context = None if codec is None else Context(codec, **fields)


class Frame:
    """A decoded audio frame of `samples` samples per channel, all `value`, stamped `pts` ticks of `time_base`."""

    def __init__(
        self,
        pts: int | None,
        samples: int = BLOCK,
        value: float = 0.25,
        time_base: Fraction = Fraction(1, RATE),
        rate: int = RATE,
    ) -> None:
        """Make a frame; `pts` is None for one with no timestamp."""
        self.pts, self.time_base, self.samples, self.rate, self.layout = pts, time_base, samples, rate, "stereo"
        self.value = value

    def to_ndarray(self) -> numpy.ndarray:
        """Return the samples, channels first."""
        return numpy.full((CHANNELS, self.samples), self.value, dtype=numpy.float32)


class Picture:
    """A decoded video frame that states the nine values of `matrix` as its display matrix, or none."""

    def __init__(self, matrix: tuple[int, ...] | None = None) -> None:
        """Hold `matrix` as PyAV's side data holds it: packed 32-bit integers in the machine's order."""
        self.side_data = {} if matrix is None else {"DISPLAYMATRIX": struct.pack("=9i", *matrix)}


class Resampler:
    """An `av.AudioResampler` that returns each frame as it is; `built` holds the fields of each one made."""

    built: list[dict[str, Any]] = []

    def __init__(self, **fields: Any) -> None:  # noqa: ANN401 - the resampler's format, layout and rate
        """Record `fields`."""
        Resampler.built.append(fields)

    def resample(self, frame: Frame) -> list[Frame]:
        """Return `frame`."""
        return [frame]


MP4 = "mov,mp4,m4a,3gp,3g2,mj2"
"""FFmpeg's name of MP4 and the formats read as it."""


class Container:
    """An opened container of `streams`, of FFmpeg's format `name`, whose every decode yields `frames`, or raises one.

    After a seek it yields them from the frame it landed on.

    `decoded` counts the frames yielded and `sought` holds the ticks of each seek.
    """

    def __init__(self, streams: list[Stream], frames: Sequence[Frame | Picture | Exception], name: str = MP4) -> None:
        """Hold `streams`, `frames` and the format's `name`."""
        self.format = types.SimpleNamespace(name=name)
        self.streams, self._frames, self._at = streams, frames, 0
        self.decoded = 0
        self.sought: list[int] = []

    def __enter__(self) -> "Container":
        """Return the container."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close nothing."""
        return None

    def decode(self, stream: Stream) -> Iterator[Frame | Picture]:
        """Yield the frames."""
        for frame in self._frames[self._at :]:
            if isinstance(frame, Exception):
                raise frame
            self.decoded += 1
            yield frame

    def seek(self, ticks: int, *, stream: Stream) -> None:  # noqa: ARG002 - the frames are of one stream
        """Go to the last audio frame stamped at `ticks` or before."""
        self.sought.append(ticks)
        self._at = max(i for i, f in enumerate(self._frames) if isinstance(f, Frame) and (f.pts or 0) <= ticks)


class Patcher(Protocol):
    """What `install` needs of a test's `monkeypatch`."""

    def setitem(self, dic: Any, name: str, value: Any) -> None:  # noqa: ANN401 - pytest's own signature
        """Set `dic[name]` until the test ends."""


def install(monkeypatch: Patcher, opened: Container | None, refusal: Exception | None = None) -> None:
    """Make `import av` give the stand-in, whose `open` returns `opened`.

    When that is None it raises `refusal`, by default an `InvalidDataError`.
    """

    def open_(source: object) -> Container:
        if opened is None:
            raise refusal or InvalidDataError("Invalid data found when processing input")
        return opened

    fake = types.SimpleNamespace(
        open=open_,
        error=types.SimpleNamespace(FFmpegError=Error, InvalidDataError=InvalidDataError),
        AudioResampler=Resampler,
        __version__="0.0",
        stream=types.SimpleNamespace(Disposition=Disposition),
    )
    Resampler.built = []
    monkeypatch.setitem(sys.modules, "av", fake)
