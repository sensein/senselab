"""`multimodal.frames`: the frame-sampling rule, a timeline's step and end, and the digest naming a clip's frames."""

import json
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.multimodal import frames
from senselab_core.testing.synth_video import AVI_FPS, write_avi
from senselab_worker.canonical import jcs_dumps
from senselab_worker.faults import ContentFault
from senselab_worker.hashing import DEFAULT_CHUNK_SIZE, chunk_digest, content_root

pytestmark = pytest.mark.logic

NS = 1_000_000_000
MS = 1_000_000
GOLDEN: dict[str, Any] = json.loads((Path(__file__).parent / "data" / "frame_sampling_1x.json").read_text())


def _cfr(n: int, rate: float) -> tuple[numpy.ndarray, int]:
    """Return the `n` frame times of a constant rate, each rounded on its own, and the exact end."""
    times = numpy.array([round(i * NS / rate) for i in range(n)], dtype=numpy.int64)
    return times, round(n * NS / rate)


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: f"{c['n']}@{c['source_fps']}->{c['fps']}")
def test_member_resample_indices_parity(case: dict[str, Any]) -> None:
    """The frames 1.x's `_resample_indices` takes at #646 are the frames `sample` takes, for each recorded case."""
    times, end = _cfr(case["n"], case["source_fps"])
    assert frames.sample(times, case["fps"], end).tolist() == case["indices"]


def _earlier(times: numpy.ndarray, instants: list[int]) -> list[int]:
    return [max(i for i, t in enumerate(times.tolist()) if t <= at) for at in instants]


@pytest.mark.parametrize("fps", [4.0, 7.5, 25.0, 60.0])
def test_frame_sampling_nearest_earlier(fps: float) -> None:
    """Each output instant takes the latest frame at or before it, on a variable frame rate too."""
    times = numpy.array([0, 30, 70, 80, 200, 230, 400, 410, 430, 700], dtype=numpy.int64) * 1_000_000
    taken = frames.sample(times, fps)
    instants = [int(times[0]) + round(k * NS / fps) for k in range(len(taken))]
    assert taken.tolist() == _earlier(times, instants)
    assert len(taken) == int((frames.timeline_of(times.tolist(), None).end_ns - times[0]) * fps // NS)
    assert numpy.all(numpy.diff(taken) >= 0) and taken[0] == 0


def test_sampling_from_an_offset_start_takes_the_first_frame_first() -> None:
    """Instants run from the first frame's time, so a video that starts late is sampled as one that starts at zero."""
    times, end = _cfr(30, 30.0)
    assert frames.sample(times + 5 * NS, 10.0, end + 5 * NS).tolist() == frames.sample(times, 10.0, end).tolist()


def test_a_frame_rate_that_is_not_positive_is_refused() -> None:
    """A rate of zero or below samples nothing, so it is a content fault."""
    times, _ = _cfr(3, 25.0)
    with pytest.raises(ContentFault, match="frame rate"):
        frames.sample(times, 0.0)


def test_the_frame_step_is_the_median_step_and_the_end_follows_the_last_frame() -> None:
    """A variable frame rate's step is the median spacing; the video ends one step after its last frame."""
    line = frames.timeline_of([0, 40, 80, 120, 330], None)
    assert (line.step_ns, line.end_ns) == (40, 370)
    assert frames.timeline_of([0, 25, 50], None).step_ns == 25


def test_one_frame_has_a_step_only_from_a_declared_rate() -> None:
    """A single frame has no spacing: its step is the declared rate's, and with none it is a content fault."""
    assert frames.timeline_of([7], 25.0).step_ns == NS // 25
    with pytest.raises(ContentFault, match="one frame"):
        frames.timeline_of([7], None)


def test_a_video_with_no_frame_has_no_timeline() -> None:
    """An empty list of frame times is a content fault."""
    with pytest.raises(ContentFault, match="no frame"):
        frames.timeline_of([], 25.0)


Part = tuple[int, numpy.ndarray]


def _digest(  # noqa: PLR0913 - the frames, the clip's zero and end, the layout, the packets and the chunk size
    parts: list[Part],
    zero: int = 0,
    end: int = 120 * MS,
    layout: str = "yuv420p",
    packets: list[tuple[int, bytes]] | None = None,
    chunk: int = DEFAULT_CHUNK_SIZE,
) -> str:
    digest = frames.FrameDigest(zero, chunk)
    for t, array in parts:
        digest.frame(layout, (16, 16), t, array)
    if packets is not None:
        digest.audio({"index": 1, "codec": "aac", "rate": 48000, "channels": 1, "setup": ""})
        for t, data in packets:
            digest.packet(t, data)
    return digest.finish(end)


def _frame(seed: int) -> numpy.ndarray:
    return (numpy.arange(24 * 16, dtype=numpy.uint32).reshape(24, 16) * 3 + seed).astype(numpy.uint8)


def test_the_frame_digest_names_the_pixels_their_times_the_layout_the_length_and_the_audio() -> None:
    """Equal clips are one root; a pixel, a time, a count, a layout, the length or a packet that differs is another."""
    base = [(0, _frame(1)), (40 * MS, _frame(2))]
    root = _digest(base)
    assert _digest([(0, _frame(1)), (40 * MS, _frame(2))]) == root
    others = [
        _digest([(0, _frame(1)), (41 * MS, _frame(2))]),
        _digest([(0, _frame(1)), (40 * MS, _frame(3))]),
        _digest(base[:1]),
        _digest([*base, (80 * MS, _frame(2))]),
        _digest(base, layout="bgr24"),
        _digest(base, end=80 * MS),
        _digest(base, packets=[(0, b"a")]),
        _digest(base, packets=[(0, b"b")]),
        _digest(base, packets=[(1 * MS, b"a")]),
    ]
    assert len({root, *others}) == 1 + len(others)


def test_times_are_taken_from_the_clips_zero_on_the_millisecond_grid() -> None:
    """Times a container rounds to its tick (33.333 ms or 33 ms) are one time, and a clip is the same at any offset."""
    one = [(0, _frame(1)), (33_333_333, _frame(2)), (66_666_667, _frame(3))]
    other = [(0, _frame(1)), (33 * MS, _frame(2)), (67 * MS, _frame(3))]
    assert _digest(one) == _digest(other)
    assert _digest(one) != _digest([(0, _frame(1)), (34 * MS, _frame(2)), (67 * MS, _frame(3))])
    later = [(t + 500 * MS, f) for t, f in other]
    assert _digest(later, zero=500 * MS, end=620 * MS) == _digest(other)


def test_the_frame_digest_is_the_content_root_of_chunks_of_the_stream() -> None:
    """Chunks of the stream are digested as a file's are and the root is `content_root` over them, so the grid shows."""
    base = [(i * 40 * MS, _frame(i)) for i in range(5)]
    stream = frames.FrameDigest.stream_header("yuv420p", (16, 16))
    for t, array in base:
        stream += numpy.int64(t).astype("<i8").tobytes() + array.tobytes()
    stream += jcs_dumps({"audio": {"index": 1, "codec": "aac", "rate": 48000, "channels": 1, "setup": ""}})
    stream += numpy.int64(20 * MS).astype("<i8").tobytes() + numpy.uint32(3).astype("<u4").tobytes() + b"pkt"
    stream += jcs_dumps({"end_ns": 200 * MS, "frames": 5, "packets": 1})
    for size in (len(stream), 100, 7):
        chunks = [chunk_digest(stream[i : i + size]) for i in range(0, len(stream), size)]
        assert _digest(base, end=200 * MS, packets=[(20 * MS, b"pkt")], chunk=size) == content_root(size, chunks)


def test_the_digest_does_not_depend_on_how_the_frames_are_handed_over() -> None:
    """A frame that is a view or non-contiguous digests as the same bytes."""
    base = _frame(4)
    wide = numpy.zeros((24, 32), dtype=numpy.uint8)
    wide[:, ::2] = base
    assert _digest([(0, wide[:, ::2])]) == _digest([(0, base)])


def test_a_frame_of_another_size_in_a_clip_is_a_content_fault() -> None:
    """A clip's frames share one layout and size, as its header states."""
    digest = frames.FrameDigest(0)
    digest.frame("yuv420p", (16, 16), 0, _frame(1))
    with pytest.raises(ContentFault, match="in a clip of"):
        digest.frame("yuv420p", (32, 16), 40 * MS, _frame(2))


def test_one_pass_digests_each_span_of_its_frames_and_packets() -> None:
    """Each span's root is its own frames' and grid-time packets', whatever other spans the pass serves."""
    found = [(i * 40 * MS, "yuv420p", (16, 16), _frame(i)) for i in range(6)]
    packets = [(i * 21 * MS, bytes([i])) for i in range(12)]
    audio = ({"index": 1, "codec": "aac", "rate": 48000, "channels": 1, "setup": ""}, packets)
    spans = [(40 * MS, 160 * MS), (80 * MS, 240 * MS)]
    both = frames.digested(spans, found, [audio])
    for span, done in zip(spans, both, strict=True):
        [alone] = frames.digested([span], found, [audio])
        assert done == alone
    times, root = both[0]
    pre, stop = frames.audio_window([t for t, _ in packets], (40 * MS, 160 * MS))
    expected = _digest([(t, f) for t, _, _, f in found[1:4]], 40 * MS, 160 * MS, packets=packets[pre:stop])
    assert times == [40 * MS, 80 * MS, 120 * MS] and root == expected
    assert frames.digested([(250 * MS, 260 * MS)], found) == [([], None)]


@pytest.mark.parametrize(
    ("step_ms", "span_ms", "window"),
    [(21, (1000, 1200), (33, 58)), (128, (3000, 3300), (21, 26)), (500, (3000, 3500), (4, 8)), (21, (10, 100), (0, 5))],
)
def test_a_clips_audio_is_its_spans_packets_on_the_grid_after_a_pre_roll(
    step_ms: int, span_ms: tuple[int, int], window: tuple[int, int]
) -> None:
    """The packets through the span's end on the grid, after the pre-roll: 320 ms and two packets at least."""
    times = [i * step_ms * MS for i in range(80)]
    assert frames.audio_window(times, (span_ms[0] * MS, span_ms[1] * MS)) == window


def test_a_clips_timeline_is_its_frames_on_the_grid_from_its_zero() -> None:
    """A clip's times and length are taken on the grid from its span's start; one frame lasts the clip."""
    line = frames.clip_timeline([100_333_333, 133_666_667, 167_000_000], (100_333_333, 200_333_333))
    assert line.times_ns.tolist() == [0, 34 * MS, 67 * MS] and line.end_ns == 100 * MS and line.step_ns == 33_500_000
    assert line.on_source()[1] == (100_333_333, 200_333_333)
    assert frames.clip_timeline([5 * MS], (5 * MS, 45 * MS)).step_ns == 40 * MS
    with pytest.raises(ContentFault, match="holds no frame"):
        frames.clip_timeline([], (0, MS))


def test_the_stub_reads_the_frames_and_times_of_an_avi_it_was_given(tmp_path: Path) -> None:
    """The stub reader gives an AVI's frames at its rate, from the file's bytes through a read that checks them."""
    path = write_avi(tmp_path / "a.avi", frames=5, seed=3)
    line, found = frames.StubFrames().read(path.read_bytes())
    assert line.times_ns.tolist() == [i * NS // AVI_FPS for i in range(5)] and line.step_ns == NS // AVI_FPS
    assert line.end_ns == 5 * NS // AVI_FPS and len(found) == 5 and found[0].shape == (16, 16, 3)
    assert found[1][0, 0].tolist() == [(7 + 3) % 256, (7 + 3 + 1) % 256, (7 + 3 + 2) % 256]
