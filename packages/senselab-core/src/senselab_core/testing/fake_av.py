"""A stand-in for the `av` module that opens any file as a container of given streams, for tests that probe."""

import types
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from senselab_worker.units import NS_PER_S

NS_BASE = Fraction(1, NS_PER_S)
"""The time base of the stand-in's streams: a nanosecond, so a stream's start is its tick count."""


class _FFmpegError(Exception):
    """The stand-in's `av.error.FFmpegError`."""


class _Layout:
    def __init__(self, channels: int) -> None:
        self.nb_channels = channels


class _Context:
    def __init__(self, plain: Mapping[str, Any]) -> None:
        self.name = plain["codec"]
        self.width, self.height = plain.get("width"), plain.get("height")
        self.sample_rate = plain.get("sampling_rate")
        self.layout = _Layout(plain.get("channels", 0))


class _Stream:
    def __init__(self, plain: Mapping[str, Any]) -> None:
        self.index, self.type = plain["index"], plain["kind"]
        self.start_time, self.duration, self.time_base = plain["start_ns"], plain["duration_ns"], NS_BASE
        rate = plain.get("frame_rate")
        self.average_rate = None if rate is None else Fraction(rate)
        self.frames = plain.get("frames") or 0
        self.codec_context = _Context(plain)


class _Container:
    def __init__(self, streams: Sequence[Mapping[str, Any]]) -> None:
        self.streams = [_Stream(s) for s in streams]

    def __enter__(self) -> "_Container":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def fake_av(streams: Sequence[Mapping[str, Any]] | None, version: str = "0.0") -> types.SimpleNamespace:
    """Return an `av` module whose `open` gives a container of `streams` (plain stream fields), or fails when None."""

    def open_(source: object) -> _Container:
        if streams is None:
            raise _FFmpegError("Invalid data found when processing input")
        return _Container(streams)

    return types.SimpleNamespace(open=open_, error=types.SimpleNamespace(FFmpegError=_FFmpegError), __version__=version)
