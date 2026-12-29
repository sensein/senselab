"""Container probing and audio decoding, against a stand-in for the `av` module."""

import io
import sys
from fractions import Fraction
from typing import Any

import numpy
import pytest
from senselab_worker import container, fake_av
from senselab_worker.fake_av import BLOCK, MP4, RATE, Container, Frame, Picture, Resampler, Stream, install
from senselab_worker.faults import ContentFault

pytestmark = pytest.mark.logic


def test_probe_gives_each_stream_in_nanoseconds_on_the_containers_timeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Starts and durations are integer nanoseconds of the stream's own time base; a missing start is zero."""
    streams = [
        Stream(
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
        Stream(1, "audio", start_time=None, duration=None, codec="aac", sample_rate=RATE),
        Stream(2, "subtitle"),
    ]
    install(monkeypatch, Container(streams, [Picture()]))
    video, audio = container.probe(io.BytesIO())
    assert video == {
        "kind": "video",
        "index": 0,
        "codec": "h264",
        "start_ns": 40_000_000,
        "duration_ns": 1_000_000_000,
        "stored_width": 640,
        "stored_height": 480,
        "cover": False,
        "rotation": 0,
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
    ("turn", "expected"),
    [
        ((1, 0, 0, 1), (0, 640, 480)),
        ((0, -1, 1, 0), (90, 480, 640)),
        ((-1, 0, 0, -1), (180, 640, 480)),
        ((0, 1, -1, 0), (270, 480, 640)),
        ((-1, 0, 0, 1), (None, None, None)),
        ((1, 0, 0, -1), (None, None, None)),
        ((0, -1, -1, 0), (None, None, None)),
        ((0.866, -0.5, 0.5, 0.866), (None, None, None)),
        ((0, 0, 0, 0), (0, 640, 480)),
    ],
)
def test_a_videos_size_is_that_of_its_upright_frames(
    monkeypatch: pytest.MonkeyPatch, turn: tuple[float, ...], expected: tuple[int | None, ...]
) -> None:
    """A quarter turn swaps the sides; a mirroring or another angle has no upright size, and the stored one stays."""
    a, b, c, d = (round(v * 65536) for v in turn)
    stream = Stream(0, "video", codec="h264", width=640, height=480)
    install(monkeypatch, Container([stream], [Picture((a, b, 0, c, d, 0, 0, 0, 1 << 30))]))
    [video] = container.probe(io.BytesIO())
    assert (video["rotation"], video["width"], video["height"]) == expected
    assert (video["stored_width"], video["stored_height"]) == (640, 480)


def test_streams_are_read_without_a_decode_and_a_cover_is_never_decoded(monkeypatch: pytest.MonkeyPatch) -> None:
    """`streams` decodes nothing, and `probe` leaves an attached picture without an upright size."""

    class Sealed(Container):
        def decode(self, stream: Stream) -> Any:  # noqa: ANN401 - never returns
            raise AssertionError(f"stream {stream.index} was decoded")

    cover = Stream(0, "video", codec="mjpeg", width=2, height=4, disposition=fake_av.Disposition.attached_pic)
    install(monkeypatch, Sealed([cover, Stream(1, "video", codec="h264", width=6, height=8)], []))
    first, second = container.streams(io.BytesIO())
    assert [first["stored_width"], second["stored_width"]] == [2, 6] and "rotation" not in second
    assert (first["cover"], second["cover"]) == (True, False)
    install(monkeypatch, Sealed([cover], []))
    [found] = container.probe(io.BytesIO())
    assert (found["rotation"], found["width"], found["height"], found["stored_width"]) == (None, None, None, 2)


def test_a_video_no_frame_of_which_decodes_is_probed_without_an_upright_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """The streams of a file whose video cannot be decoded are still told, so its audio can be read."""

    class Broken(Container):
        def decode(self, stream: Stream) -> Any:  # noqa: ANN401 - never returns
            raise fake_av.Error("invalid data")

    for opened in (Broken, Container):
        install(
            monkeypatch,
            opened([Stream(0, "video", codec="h264", width=2, height=4), Stream(1, "audio", sample_rate=RATE)], []),
        )
        video, audio = container.probe(io.BytesIO())
        assert (video["rotation"], video["width"], video["stored_width"], audio["kind"]) == (None, None, 2, "audio")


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
    install(monkeypatch, Container([Stream(0, "video", codec="h264", width=2, height=2, **fields)], []))
    [video] = container.probe(io.BytesIO())
    assert video["frame_rate"] == expected and (expected is None or isinstance(video["frame_rate"], Fraction))


def test_a_start_between_nanoseconds_rounds_half_to_even(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tick that is half a nanosecond rounds to the even one, in either direction."""
    streams = [
        Stream(0, "video", start_time=ticks, time_base=Fraction(1, 2 * 10**9), codec="c", width=1, height=1)
        for ticks in (1, 3)
    ]
    install(monkeypatch, Container(streams, []))
    assert [s["start_ns"] for s in container.probe(io.BytesIO())] == [0, 2]


def test_a_file_av_cannot_open_is_not_a_container(monkeypatch: pytest.MonkeyPatch) -> None:
    """PyAV's error becomes `NotAContainer`, a content fault."""
    install(monkeypatch, None)
    with pytest.raises(container.NotAContainer) as raised:
        container.probe(io.BytesIO())
    assert isinstance(raised.value, ContentFault)
    with pytest.raises(container.NotAContainer):
        container.decode_audio(io.BytesIO(), 0)


def test_only_data_that_is_no_container_is_unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    """FFmpeg's "invalid data" at the open says so of the bytes; another error does not, nor does a read that failed."""
    install(monkeypatch, None, fake_av.InvalidDataError("Invalid data found when processing input"))
    with pytest.raises(container.UnreadableContainer):
        container.streams(io.BytesIO())
    install(monkeypatch, None, fake_av.Error("Input/output error"))
    with pytest.raises(container.NotAContainer) as raised:
        container.streams(io.BytesIO())
    assert not isinstance(raised.value, container.UnreadableContainer)
    install(monkeypatch, None, OSError("the disk is gone"))
    with pytest.raises(OSError, match="the disk is gone"):
        container.streams(io.BytesIO())


@pytest.mark.parametrize("kind", ["video", "audio"])
def test_a_stream_without_a_decoder_is_refused_where_it_is_read(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """PyAV gives it no codec context: it is listed without one, and it faults its own file alone, not the env."""
    install(monkeypatch, Container([Stream(0, kind, codec=None)], []))
    [found] = container.probe(io.BytesIO())
    assert (found["kind"], found["codec"]) == (kind, None)
    with pytest.raises(container.MissingDecoder, match="stream 0") as raised:
        container.decodable(found)
    assert isinstance(raised.value, ContentFault)


def test_a_track_of_other_data_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """A camera's timecode track has no codec context either, and is no stream of a video; one of no kind is told."""
    streams = [Stream(0, "audio", sample_rate=RATE), Stream(1, "data", codec=None), Stream(2, "unknown", codec=None)]
    install(monkeypatch, Container(streams, []))
    assert [s["index"] for s in container.streams(io.BytesIO())] == [0]
    assert container.unknown_streams(io.BytesIO()) == [2]


def test_decoding_joins_the_frames_as_float32_in_the_streams_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every frame of the stream is converted to planar float32 once and joined in order."""
    frames = [Frame(n * BLOCK, value=n) for n in range(3)]
    install(monkeypatch, Container([Stream(0, "audio", sample_rate=RATE)], frames))
    decoded = container.decode_audio(io.BytesIO(), 0)
    assert decoded.samples.dtype == numpy.float32 and decoded.samples.shape == (2, 3 * BLOCK)
    assert decoded.sampling_rate == RATE and decoded.samples[0, ::BLOCK].tolist() == [0.0, 1.0, 2.0]
    assert Resampler.built == [{"format": "fltp", "layout": "stereo", "rate": RATE}]


def test_a_timestamp_jump_is_a_content_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """A frame that starts later than the samples before it end is refused, not placed as if it were contiguous."""
    frames = [Frame(0), Frame(BLOCK), Frame(3 * BLOCK)]
    install(monkeypatch, Container([Stream(0, "audio", sample_rate=RATE)], frames))
    with pytest.raises(ContentFault, match="timestamp jump"):
        container.decode_audio(io.BytesIO(), 0)


def test_a_one_sample_offset_is_not_a_jump(monkeypatch: pytest.MonkeyPatch) -> None:
    """A timestamp within one sample of where the samples before it end is rounding, not a jump."""
    frames = [Frame(0), Frame(BLOCK + 1)]
    install(monkeypatch, Container([Stream(0, "audio", sample_rate=RATE)], frames))
    assert container.decode_audio(io.BytesIO(), 0).samples.shape == (2, 2 * BLOCK)


def test_a_stream_without_samples_is_a_content_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stream that decodes to nothing is refused."""
    install(monkeypatch, Container([Stream(0, "audio", sample_rate=RATE)], []))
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


def _millisecond_frames(rate: int, block: int, count: int) -> list[Frame]:
    """Frames of `block` samples timestamped as Matroska stores them: the true time rounded to a millisecond."""
    return [Frame(round(Fraction(n * block, rate) / MS), samples=block, time_base=MS, rate=rate) for n in range(count)]


@pytest.mark.parametrize(("rate", "block"), [(44_100, 1024), (48_000, 960), (48_000, 648)])
def test_timestamps_rounded_to_a_tick_are_not_a_jump(monkeypatch: pytest.MonkeyPatch, rate: int, block: int) -> None:
    """A millisecond time base puts each frame up to half a millisecond from its samples: 22 samples at 44.1 kHz."""
    frames = _millisecond_frames(rate, block, 40)
    install(monkeypatch, Container([Stream(0, "audio", sample_rate=rate)], frames))
    assert container.decode_audio(io.BytesIO(), 0).samples.shape == (2, 40 * block)


def test_a_jump_is_measured_against_the_streams_own_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a millisecond time base a 5 ms gap is a jump, though it is under a tick of a coarser base."""
    frames = _millisecond_frames(44_100, 1024, 4)
    late = Frame(int(frames[3].pts or 0) + 5, samples=1024, time_base=MS, rate=44_100)
    install(monkeypatch, Container([Stream(0, "audio", sample_rate=44_100)], [*frames[:3], late]))
    with pytest.raises(ContentFault, match="timestamp jump"):
        container.decode_audio(io.BytesIO(), 0)


def test_the_jitter_is_a_sample_plus_a_tick() -> None:
    """The tolerance is one sample period and one tick of the time base, in nanoseconds."""
    assert container.jitter_ns(8000.0, Fraction(1, 1000)) == 125_000 + 1_000_000
    assert container.jitter_ns(48_000.0, Fraction(1, 90_000)) == Fraction(10**9, 48_000) + Fraction(10**9, 90_000)


def test_first_ns_is_the_first_frames_timestamp_on_a_millisecond_time_base(monkeypatch: pytest.MonkeyPatch) -> None:
    """`first_ns` is the first frame's pts in nanoseconds, however late it falls in the stream."""
    install(monkeypatch, Container([Stream(0, "audio", sample_rate=RATE)], [Frame(3, time_base=MS)]))
    decoded = container.decode_audio(io.BytesIO(), 0)
    assert decoded.first_ns == 3_000_000 and decoded.samples.shape == (2, BLOCK)


def _numbered(count: int, first: int = 0) -> list[Frame]:
    """Return `count` contiguous frames from tick `first` on, each holding its own number."""
    return [Frame(first + n * BLOCK, value=n) for n in range(count)]


def _reading(monkeypatch: pytest.MonkeyPatch, codec: str, frames: list[Frame], name: str = MP4) -> Container:
    opened = Container([Stream(0, "audio", sample_rate=RATE, codec=codec)], frames, name)
    install(monkeypatch, opened)
    return opened


RANGES = [
    (0, 10),
    (BLOCK - 3, BLOCK + 3),
    (5 * BLOCK, 6 * BLOCK),
    (19 * BLOCK + 9, 20 * BLOCK),
    (19 * BLOCK, 99 * BLOCK),
]
"""Ranges of samples of 20 frames: the start, across two frames, one frame, the end, and past it."""


@pytest.mark.parametrize(
    ("codec", "name", "exact"),
    [
        ("pcm_s16le", MP4, True),
        ("pcm_s16le", "avi", True),
        ("flac", MP4, True),
        ("alac", MP4, True),
        ("aac", MP4, False),
        ("opus", MP4, False),
        ("mp3", MP4, False),
        ("adpcm_ima_qt", MP4, False),
        ("pcm_s16le", "mxf", False),
        ("pcm_s16le", "wav", False),
        ("flac", "ogg", False),
    ],
)
@pytest.mark.parametrize(("low", "high"), RANGES)
def test_a_range_is_that_of_the_whole_decode(  # noqa: PLR0913 - the file and the range
    monkeypatch: pytest.MonkeyPatch,
    codec: str,
    name: str,
    exact: bool,
    low: int,
    high: int,  # noqa: FBT001
) -> None:
    """The samples are the slice of the whole, on a stream that starts late; no frame after the range is decoded."""
    frames = _numbered(20, first=333)
    _reading(monkeypatch, codec, frames, name)
    whole = container.decode_audio(io.BytesIO(), 0)
    opened = _reading(monkeypatch, codec, frames, name)
    part = container.decode_audio(io.BytesIO(), 0, lambda _first_ns: (low, high))
    assert numpy.array_equal(part.samples, whole.samples[:, low:high])
    assert (part.first_ns, part.sampling_rate) == (whole.first_ns, whole.sampling_rate)
    touched = len(range(low // BLOCK, min(20, -(-high // BLOCK))))
    sought = exact and low >= BLOCK
    assert opened.decoded == (1 + touched if sought else low // BLOCK + touched)
    assert opened.sought == ([333 + low] if sought else [])


@pytest.mark.parametrize("codec", ["flac", "alac"])
@pytest.mark.parametrize("off", [1, -1])
def test_timestamps_one_sample_off_do_not_shift_a_range(monkeypatch: pytest.MonkeyPatch, codec: str, off: int) -> None:
    """The whole decode counts samples and lets such a timestamp pass, so the range is counted from the start."""
    frames = [Frame(n * BLOCK + (off if n >= 6 else 0), value=n) for n in range(20)]
    opened = _reading(monkeypatch, codec, frames)
    part = container.decode_audio(io.BytesIO(), 0, lambda _: (9 * BLOCK, 10 * BLOCK))
    assert part.samples[0].tolist() == [9.0] * BLOCK and len(opened.sought) == 2


def test_the_frames_of_a_trimmed_file_are_sought(monkeypatch: pytest.MonkeyPatch) -> None:
    """A first frame cut short by an edit list, and a short last one, do not make the timestamps wrong."""
    first, short = Frame(0, samples=300, value=0), Frame(300 + 9 * BLOCK, samples=7, value=10)
    opened = _reading(monkeypatch, "flac", [first, *_numbered(9, first=300), short])
    part = container.decode_audio(io.BytesIO(), 0, lambda _: (300 + 5 * BLOCK, 300 + 6 * BLOCK))
    assert part.samples[0].tolist() == [5.0] * BLOCK and opened.decoded == 2


def test_the_range_is_asked_for_with_the_time_of_the_first_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller places the range by the stream's first decoded timestamp."""
    _reading(monkeypatch, "aac", _numbered(3, first=RATE))
    asked: list[int | None] = []

    def window(first_ns: int | None) -> tuple[int, int]:
        asked.append(first_ns)
        return 0, 1

    container.decode_audio(io.BytesIO(), 0, window)
    assert asked == [10**9]


def test_a_stream_whose_ticks_are_no_whole_part_of_a_sample_is_decoded_from_its_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A millisecond does not say which sample a frame starts at, so PCM in Matroska is not sought."""
    frames = _millisecond_frames(44_100, 1024, 20)
    opened = Container([Stream(0, "audio", sample_rate=44_100, codec="pcm_s16le")], frames)
    install(monkeypatch, opened)
    assert container.decode_audio(io.BytesIO(), 0, lambda _: (9000, 9500)).samples.shape == (2, 500)
    assert opened.sought == [] and opened.decoded == 10


def test_a_range_past_the_end_holds_no_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    """It is empty, in the stream's channels, whether sought or decoded up to the end."""
    for codec in ("flac", "aac"):
        _reading(monkeypatch, codec, _numbered(4))
        assert container.decode_audio(io.BytesIO(), 0, lambda _: (9 * BLOCK, 10 * BLOCK)).samples.shape == (2, 0)


@pytest.mark.parametrize("landing", [7, 20])
def test_a_seek_that_misses_is_followed_by_a_read_from_the_start(monkeypatch: pytest.MonkeyPatch, landing: int) -> None:
    """Behind the cut of a file a seek finds nothing: the range is then what the whole decode gives, its fault too."""
    frames = _numbered(20)
    opened = _reading(monkeypatch, "flac", frames)
    monkeypatch.setattr(opened, "seek", lambda ticks, *, stream: vars(opened).update(_at=landing if ticks else 0))  # noqa: ARG005
    part = container.decode_audio(io.BytesIO(), 0, lambda _: (5 * BLOCK, 6 * BLOCK))
    assert part.samples[0].tolist() == [5.0] * BLOCK and opened.decoded == 2 + 6 - (landing == 20)


def test_a_stream_that_cannot_be_read_from_its_start_again_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The range is never filled with other samples."""
    opened = _reading(monkeypatch, "flac", _numbered(20))
    monkeypatch.setattr(opened, "seek", lambda _ticks, *, stream: vars(opened).update(_at=7))  # noqa: ARG005
    with pytest.raises(ContentFault, match="from its start again"):
        container.decode_audio(io.BytesIO(), 0, lambda _: (2 * BLOCK, 3 * BLOCK))


def test_a_jump_inside_the_range_is_a_content_fault_and_one_after_it_is_not_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The part that is read is held to its timestamps as a whole decode is."""
    for codec in ("flac", "aac"):
        frames = [*_numbered(6), Frame(9 * BLOCK)]
        _reading(monkeypatch, codec, frames)
        with pytest.raises(ContentFault, match="timestamp jump"):
            container.decode_audio(io.BytesIO(), 0, lambda _: (5 * BLOCK, 7 * BLOCK))
        _reading(monkeypatch, codec, frames)
        assert container.decode_audio(io.BytesIO(), 0, lambda _: (5 * BLOCK, 6 * BLOCK)).samples.shape == (2, BLOCK)


def test_a_stream_that_stops_decoding_is_a_fault_of_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bytes are damaged, not the worker."""
    broken = fake_av.InvalidDataError("Invalid data found when processing input")
    install(monkeypatch, Container([Stream(0, "audio", codec="aac", sample_rate=RATE)], [Frame(0), broken]))
    with pytest.raises(ContentFault, match="stream 0 does not decode to its end: Invalid data"):
        container.decode_audio(io.BytesIO(), 0)
