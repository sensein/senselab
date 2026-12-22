"""Container probing and audio decoding, against a stand-in for the `av` module."""

import io
import sys
import types
from collections.abc import Iterator
from fractions import Fraction
from typing import Any

import numpy
import pytest
from senselab_worker import container
from senselab_worker.faults import ContentFault

pytestmark = pytest.mark.logic

RATE = 8000
BLOCK = 1024


class _Error(Exception):
    pass


class _Layout:
    nb_channels = 2


class _Context:
    def __init__(self, name: str, **fields: Any) -> None:  # noqa: ANN401 - a stream's codec fields
        self.name = name
        self.layout = _Layout()
        self.__dict__.update(fields)


class _Stream:
    def __init__(self, index: int, kind: str, **fields: Any) -> None:  # noqa: ANN401 - a stream's fields
        self.index, self.type = index, kind
        self.start_time, self.duration = fields.pop("start_time", None), fields.pop("duration", None)
        self.time_base = fields.pop("time_base", Fraction(1, 1000))
        self.average_rate, self.frames = fields.pop("average_rate", None), fields.pop("frames", 0)
        self.guessed_rate, self.base_rate = fields.pop("guessed_rate", None), fields.pop("base_rate", None)
        self.codec_context = _Context(fields.pop("codec", "c"), **fields)


class _Frame:
    def __init__(
        self,
        pts: int | None,
        samples: int = BLOCK,
        value: float = 0.25,
        time_base: Fraction = Fraction(1, RATE),
        rate: int = RATE,
    ) -> None:
        self.pts, self.time_base, self.samples, self.rate, self.layout = pts, time_base, samples, rate, "stereo"
        self.value = value

    def to_ndarray(self) -> numpy.ndarray:
        return numpy.full((2, self.samples), self.value, dtype=numpy.float32)


class _Resampler:
    built: list[dict[str, Any]] = []

    def __init__(self, **fields: Any) -> None:  # noqa: ANN401 - the resampler's format, layout and rate
        _Resampler.built.append(fields)

    def resample(self, frame: _Frame) -> list[_Frame]:
        return [frame]


class _Container:
    def __init__(self, streams: list[_Stream], frames: list[_Frame]) -> None:
        self.streams, self._frames = streams, frames

    def __enter__(self) -> "_Container":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def decode(self, stream: _Stream) -> Iterator[_Frame]:
        yield from self._frames


def _install(monkeypatch: pytest.MonkeyPatch, opened: _Container | None) -> None:
    def open_(source: object) -> _Container:
        if opened is None:
            raise _Error("Invalid data found when processing input")
        return opened

    fake = types.SimpleNamespace(
        open=open_, error=types.SimpleNamespace(FFmpegError=_Error), AudioResampler=_Resampler, __version__="0.0"
    )
    _Resampler.built = []
    monkeypatch.setitem(sys.modules, "av", fake)


def test_probe_gives_each_stream_in_nanoseconds_on_the_containers_timeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Starts and durations are integer nanoseconds of the stream's own time base; a missing start is zero."""
    streams = [
        _Stream(
            0,
            "video",
            start_time=3600,
            duration=90000,
            time_base=Fraction(1, 90000),
            average_rate=Fraction(25),
            frames=0,
            codec="h264",
            width=640,
            height=480,
        ),
        _Stream(1, "audio", start_time=None, duration=None, codec="aac", sample_rate=RATE),
        _Stream(2, "subtitle"),
    ]
    _install(monkeypatch, _Container(streams, []))
    video, audio = container.probe(io.BytesIO())
    assert video == {
        "kind": "video",
        "index": 0,
        "codec": "h264",
        "start_ns": 40_000_000,
        "duration_ns": 1_000_000_000,
        "width": 640,
        "height": 480,
        "frame_rate": 25.0,
        "frames": None,
    }
    assert audio == {
        "kind": "audio",
        "index": 1,
        "codec": "aac",
        "start_ns": 0,
        "duration_ns": None,
        "sampling_rate": float(RATE),
        "channels": 2,
    }


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"average_rate": Fraction(8960, 299), "guessed_rate": Fraction(30000, 1001)}, Fraction(30000, 1001)),
        ({"average_rate": Fraction(8960, 299), "base_rate": Fraction(30000, 1001)}, Fraction(30000, 1001)),
        (
            {"average_rate": Fraction(1), "guessed_rate": Fraction(24000, 1001), "base_rate": Fraction(48000, 1001)},
            Fraction(24000, 1001),
        ),
        ({"average_rate": Fraction(8960, 299)}, Fraction(8960, 299)),
        ({}, None),
    ],
)
def test_a_videos_rate_is_its_nominal_ratio_as_the_container_states_it(
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any], expected: Fraction | None
) -> None:
    """The guessed rate, else the base rate, else the average: a `Fraction` as PyAV gives it, never a float."""
    _install(monkeypatch, _Container([_Stream(0, "video", codec="h264", width=2, height=2, **fields)], []))
    [video] = container.probe(io.BytesIO())
    assert video["frame_rate"] == expected and (expected is None or isinstance(video["frame_rate"], Fraction))


def test_a_start_between_nanoseconds_rounds_half_to_even(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tick that is half a nanosecond rounds to the even one, in either direction."""
    streams = [
        _Stream(0, "video", start_time=ticks, time_base=Fraction(1, 2 * 10**9), codec="c", width=1, height=1)
        for ticks in (1, 3)
    ]
    _install(monkeypatch, _Container(streams, []))
    assert [s["start_ns"] for s in container.probe(io.BytesIO())] == [0, 2]


def test_a_file_av_cannot_open_is_not_a_container(monkeypatch: pytest.MonkeyPatch) -> None:
    """PyAV's error becomes `NotAContainer`, a content fault."""
    _install(monkeypatch, None)
    with pytest.raises(container.NotAContainer) as raised:
        container.probe(io.BytesIO())
    assert isinstance(raised.value, ContentFault)
    with pytest.raises(container.NotAContainer):
        container.decode_audio(io.BytesIO(), 0)


def test_decoding_joins_the_frames_as_float32_in_the_streams_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every frame of the stream is converted to planar float32 once and joined in order."""
    frames = [_Frame(n * BLOCK, value=n) for n in range(3)]
    _install(monkeypatch, _Container([_Stream(0, "audio", sample_rate=RATE)], frames))
    decoded = container.decode_audio(io.BytesIO(), 0)
    assert decoded.samples.dtype == numpy.float32 and decoded.samples.shape == (2, 3 * BLOCK)
    assert decoded.sampling_rate == RATE and decoded.samples[0, ::BLOCK].tolist() == [0.0, 1.0, 2.0]
    assert _Resampler.built == [{"format": "fltp", "layout": "stereo", "rate": RATE}]


def test_a_timestamp_jump_is_a_content_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """A frame that starts later than the samples before it end is refused, not placed as if it were contiguous."""
    frames = [_Frame(0), _Frame(BLOCK), _Frame(3 * BLOCK)]
    _install(monkeypatch, _Container([_Stream(0, "audio", sample_rate=RATE)], frames))
    with pytest.raises(ContentFault, match="timestamp jump"):
        container.decode_audio(io.BytesIO(), 0)


def test_a_one_sample_offset_is_not_a_jump(monkeypatch: pytest.MonkeyPatch) -> None:
    """A timestamp within one sample of where the samples before it end is rounding, not a jump."""
    frames = [_Frame(0), _Frame(BLOCK + 1)]
    _install(monkeypatch, _Container([_Stream(0, "audio", sample_rate=RATE)], frames))
    assert container.decode_audio(io.BytesIO(), 0).samples.shape == (2, 2 * BLOCK)


def test_a_stream_without_samples_is_a_content_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stream that decodes to nothing is refused."""
    _install(monkeypatch, _Container([_Stream(0, "audio", sample_rate=RATE)], []))
    with pytest.raises(ContentFault, match="no samples"):
        container.decode_audio(io.BytesIO(), 0)


def test_a_missing_av_names_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without `av`, a read names the package and `library_version` is None."""
    monkeypatch.setitem(sys.modules, "av", None)
    assert container.library_version() is None
    with pytest.raises(ModuleNotFoundError, match="av"):
        container.probe(io.BytesIO())


MS = Fraction(1, 1000)
"""A Matroska time base: a millisecond."""


def _millisecond_frames(rate: int, block: int, count: int) -> list[_Frame]:
    """Frames of `block` samples timestamped as Matroska stores them: the true time rounded to a millisecond."""
    return [_Frame(round(Fraction(n * block, rate) / MS), samples=block, time_base=MS, rate=rate) for n in range(count)]


@pytest.mark.parametrize(("rate", "block"), [(44_100, 1024), (48_000, 960), (48_000, 648)])
def test_timestamps_rounded_to_a_tick_are_not_a_jump(monkeypatch: pytest.MonkeyPatch, rate: int, block: int) -> None:
    """A millisecond time base puts each frame up to half a millisecond from its samples: 22 samples at 44.1 kHz."""
    frames = _millisecond_frames(rate, block, 40)
    _install(monkeypatch, _Container([_Stream(0, "audio", sample_rate=rate)], frames))
    assert container.decode_audio(io.BytesIO(), 0).samples.shape == (2, 40 * block)


def test_a_jump_is_measured_against_the_streams_own_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a millisecond time base a 5 ms gap is a jump, though it is under a tick of a coarser base."""
    frames = _millisecond_frames(44_100, 1024, 4)
    late = _Frame(int(frames[3].pts or 0) + 5, samples=1024, time_base=MS, rate=44_100)
    _install(monkeypatch, _Container([_Stream(0, "audio", sample_rate=44_100)], [*frames[:3], late]))
    with pytest.raises(ContentFault, match="timestamp jump"):
        container.decode_audio(io.BytesIO(), 0)


def test_the_jitter_is_a_sample_plus_a_tick() -> None:
    """The tolerance is one sample period and one tick of the time base, in nanoseconds."""
    assert container.jitter_ns(8000.0, Fraction(1, 1000)) == 125_000 + 1_000_000
    assert container.jitter_ns(48_000.0, Fraction(1, 90_000)) == Fraction(10**9, 48_000) + Fraction(10**9, 90_000)


def test_the_first_timestamp_is_returned_and_must_match_the_streams_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first frame's time is reported; a stream that decodes from later than it starts is a content fault."""
    frames = [_Frame(8000, value=1.0)]
    _install(monkeypatch, _Container([_Stream(0, "audio", sample_rate=RATE)], frames))
    assert container.decode_audio(io.BytesIO(), 0, start_ns=10**9).first_ns == 10**9
    assert container.decode_audio(io.BytesIO(), 0, start_ns=10**9 - 100_000).first_ns == 10**9
    with pytest.raises(ContentFault, match="starts at"):
        container.decode_audio(io.BytesIO(), 0, start_ns=0)
