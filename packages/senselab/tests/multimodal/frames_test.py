"""`multimodal.frames`: the frame chooser, a timeline's step and end, and the digest naming a clip's frames."""

import math
from fractions import Fraction
from pathlib import Path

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


def _one_x(times: list[int], fps: Fraction) -> list[int]:
    """The frames 1.x's `iter_frames` takes at `156acfc2`, from `times` in ns from the first frame."""
    step, wanted, taken = 1.0 / float(fps), 0.0, []
    for index, t in enumerate(t / NS for t in times):
        if t + 1e-4 >= wanted:
            wanted = (math.floor(t / step + 1e-4) + 1) * step
            taken.append(index)
    return taken


def _line(rate: Fraction, count: int, tick: Fraction | None, first: int = 0, declared: bool = True) -> frames.Timeline:
    """The timeline of `count` frames at `rate` from frame `first`, each time rounded to the container's `tick`."""
    exact = [i * NS / rate for i in range(first, first + count)]
    times = [round(t) if tick is None else round(round(t / (tick * NS)) * tick * NS) for t in exact]
    return frames.timeline_of(times, rate if declared else None, tick_ns=1 if tick is None else tick * NS)


UNEVEN = {
    "jitter": [0, 20, 120, 153, 353, 990, 1003, 1036, 1236, 2129, 2162, 3061, 3500],
    "gap": [0, 33, 67, 100, 133, 2050, 2083, 2117, 2150, 2183, 2217, 2250],
    "slow": list(range(0, 7600, 390)),
    "late": [5000 + t for t in (0, 40, 90, 130, 170, 260, 300, 420)],
}
"""Frame times in ms."""


@pytest.mark.parametrize("fps", [Fraction(1, 2), Fraction(2), Fraction(15, 2), Fraction(10), Fraction(60)])
@pytest.mark.parametrize("name", sorted(UNEVEN))
def test_an_uneven_video_is_sampled_by_the_rule_of_1x(name: str, fps: Fraction) -> None:
    """The frames taken are the first at or after each instant by their own times, those 1.x takes."""
    times = [t * MS for t in UNEVEN[name]]
    taken = frames.at_rate(frames.timeline_of(times, None), fps)
    assert taken.frames.tolist() == _one_x([t - times[0] for t in times], fps)
    assert (
        taken.frames[0] == 0 and numpy.all(numpy.diff(taken.frames) > 0) and numpy.all(numpy.diff(taken.instants) > 0)
    )
    assert (
        taken.instants <= numpy.floor((numpy.array(times)[taken.frames] - times[0] + 0.1 * MS) / NS * float(fps))
    ).all()


STANDARD = [
    Fraction(24000, 1001),
    *map(Fraction, (15, 24, 25)),
    Fraction(30000, 1001),
    Fraction(30),
    Fraction(60000, 1001),
]
TICKS = {"ns": None, "ms": Fraction(1, 1000), "600": Fraction(1, 600), "90k": Fraction(1, 90000)}


@pytest.mark.parametrize("tick", sorted(TICKS))
@pytest.mark.parametrize("rate", STANDARD, ids=str)
@pytest.mark.parametrize("first", [0, 7, 1003])
def test_a_rate_that_divides_the_frame_rate_takes_every_dth_frame(first: int, rate: Fraction, tick: str) -> None:
    """Whatever ticks the container rounds to, a video at a constant rate gives every `d`th frame at `rate / d`."""
    whole = _line(rate, 2000, TICKS[tick], first)
    clip = frames.clip_timeline(whole.times_ns.tolist(), (int(whole.times_ns[0]) - 5 * MS, whole.end_ns), rate=rate)
    for line in (whole, clip):
        assert frames.native_rate(line) == rate
        for d in (1, 2, 3, 7, 60):
            taken = frames.at_rate(line, rate / d)
            assert taken.frames.tolist() == list(range(0, 2000, d))
            assert taken.instants.tolist() == list(range(len(taken.frames))) and taken.whole == 2000 // d


def test_an_exact_third_of_ntsc_is_every_third_frame_only_where_the_times_confirm_the_rate() -> None:
    """At 10000/1001 of 30000/1001 on 1 ms ticks frame 6 reads 200 ms, before its instant of 200.2 ms.

    With the rate confirmed it is taken at its exact time; one frame 3 ms late leaves the rate unconfirmed, and every
    frame is taken by the time read: frame 7, the first at or after 200.2 ms.
    """
    line = _line(Fraction(30000, 1001), 100, TICKS["ms"])
    assert line.times_ns[6] == 200 * MS
    assert frames.at_rate(line, Fraction(10000, 1001)).frames.tolist() == list(range(0, 100, 3))
    late = line.times_ns.copy()
    late[50] += 3 * MS
    almost = frames.timeline_of(late, Fraction(30000, 1001))
    assert frames.native_rate(line) == Fraction(30000, 1001) and frames.native_rate(almost) is None
    taken = frames.at_rate(almost, Fraction(10000, 1001)).frames.tolist()
    assert taken[:5] == [0, 3, 7, 10, 13]


@pytest.mark.parametrize("asked", [Fraction(30), Fraction(30000, 1001)], ids=str)
@pytest.mark.parametrize("rate", [Fraction(30), Fraction(30000, 1001)], ids=str)
def test_a_short_video_on_millisecond_ticks_with_no_stated_rate_keeps_its_frames(
    rate: Fraction, asked: Fraction
) -> None:
    """Over 10 frames 1 ms ticks cannot tell 30 fps from 30000/1001, and either rate takes them all but one.

    30000/1001 is the slower rate, so of true 30 fps frames it passes one over, and instant 7 has none.
    """
    line = _line(rate, 10, TICKS["ms"], declared=False)
    assert frames.native_rate(line) is None and line.early_ns == MS // 2
    taken = frames.at_rate(line, asked)
    passed = [7] if (rate, asked) == (Fraction(30), Fraction(30000, 1001)) else []
    assert taken.frames.tolist() == [i for i in range(10) if i not in passed] and taken.late.size == 0
    assert taken.instants.tolist() == taken.frames.tolist()
    exact = frames.at_rate(line._replace(early_ns=Fraction(frames.EARLY_NS)), asked)
    assert len(exact.frames) < 10, "frames read more than 0.1 ms early"


TICK_CASES = {
    "an AVI's tick is one frame": (Fraction(1, 25), Fraction(25), [0, 1, 2, 5, 6], False),
    "a field tick is half a frame": (Fraction(1, 50), Fraction(25), [0, 2, 4, 10, 12], False),
    "whole frames on 1 ms ticks": (Fraction(1, 1000), Fraction(25), [0, 40, 80, 240], False),
    "uneven on 1 ms ticks, stating 25 fps": (Fraction(1, 1000), Fraction(25), [0, 40, 80, 93, 240], True),
    "uneven on 10 ms ticks, stating 25 fps": (Fraction(1, 100), Fraction(25), [0, 4, 8, 13, 17], True),
    "30000/1001 on 1 ms ticks": (Fraction(1, 1000), Fraction(30000, 1001), [0, 33, 67, 100], True),
    "no stated rate": (Fraction(1, 1000), None, [0, 40, 80], True),
    "a 90 kHz tick": (Fraction(1, 90000), Fraction(25), [0, 3601, 7207], False),
}
"""The tick, the stated rate, the frames in ticks, and whether half a tick is the tolerance."""


@pytest.mark.parametrize("case", sorted(TICK_CASES))
def test_the_tolerance_is_half_a_tick_unless_every_frame_is_whole_periods_of_the_stated_rate_on(case: str) -> None:
    """Times that are all whole frames apart carry no rounding; one that is not shows the tick rounds."""
    tick, rate, ticks, half = TICK_CASES[case]
    expected = tick * NS / 2 if half else frames.EARLY_NS
    times = [round(t * tick * NS) for t in ticks]
    assert frames.timeline_of(times, rate, tick_ns=tick * NS).early_ns == expected
    assert frames.clip_timeline(times, (times[0], times[-1] + 1), rate=rate, tick_ns=tick * NS).early_ns == expected
    shown: list[Fraction] = []

    def see(index: int, t_ns: int, frame: object, early_ns: Fraction) -> bool:  # noqa: ARG001 - a frame reader's `See`
        shown.append(early_ns)
        return True

    frames._shown([(t, None) for t in times], see, tick * NS, rate)  # noqa: SLF001 - the pass, without a container
    assert shown[-1] == expected


def test_half_a_second_of_an_avi_with_a_dropped_frame_is_the_frame_after_it() -> None:
    """At 2 fps of 25 the frame at 0.52 s is taken, not the one at 0.48 s, which half the 40 ms tick would let in."""
    ticks = [i for i in range(40) if i != 30]
    line = frames.timeline_of([i * 40 * MS for i in ticks], Fraction(25), tick_ns=40 * MS)
    assert frames.native_rate(line) is None
    assert [ticks[i] for i in frames.at_rate(line, Fraction(2)).frames] == [0, 13, 25, 38]


@pytest.mark.parametrize(
    ("early_us", "taken", "passed_over"),
    [(100, [0, 1, 2], []), (103, [0, 1, 3], [2]), (200, [0, 1, 3], [2]), (201, [0, 1, 3], [])],
)
def test_a_frame_up_to_twice_the_least_tolerance_early_is_named_as_passed_over(
    early_us: int, taken: list[int], passed_over: list[int]
) -> None:
    """Where the tolerance is not half a tick no rounding explains the frame, so its instant is not `late`."""
    line = frames.timeline_of([0, 500 * MS, 1000 * MS - early_us * 1000, 1070 * MS], None)
    found = frames.at_rate(line, Fraction(2))
    assert (found.frames.tolist(), found.passed_over.tolist(), found.late.tolist()) == (taken, passed_over, [])


def test_an_instant_whose_frame_may_be_one_too_late_is_named() -> None:
    """On 1 ms ticks a frame that reads 0.6 ms before its instant is passed over, and the instant is named."""
    line = frames.timeline_of([t * MS for t in (0, 100, 200, 301, 402)], None, tick_ns=MS)
    taken = frames.at_rate(line, Fraction(5000, 1003))
    assert taken.frames.tolist() == [0, 3, 4] and taken.late.tolist() == [1] and taken.passed_over.size == 0


@pytest.mark.parametrize("tick", [None, Fraction(1, 1000)], ids=["exact", "ms"])
def test_a_confirmed_rate_passes_over_one_frame_in_1001_and_names_no_instant_late(tick: Fraction | None) -> None:
    """30000/1001 of a 30 fps video: each frame is at its exact time, so no rounding makes one late."""
    taken = frames.at_rate(_line(Fraction(30), 3000, tick), Fraction(30000, 1001))
    assert sorted(set(range(3000)) - set(taken.frames.tolist())) == [4, 1005, 2006]
    assert taken.instants.tolist() == list(range(2997)) and taken.late.size == taken.passed_over.size == 0


def test_an_unconfirmed_rate_passes_frames_over_in_clusters_and_names_the_late_instants() -> None:
    """The same on 1 ms ticks with one frame moved 5 ms: rounding decides each frame while the rates drift apart."""
    times = _line(Fraction(30), 3000, TICKS["ms"]).times_ns.copy()
    times[1500] += 5 * MS
    taken = frames.at_rate(frames.timeline_of(times, None, tick_ns=MS), Fraction(30000, 1001))
    passed = sorted(set(range(3000)) - set(taken.frames.tolist()))
    assert len(passed) == 22 and passed[:8] == [7, 10, 13, 16, 18, 21, 24, 1009]
    assert taken.late.size == 30 and taken.late.tolist()[:4] == [18, 21, 24, 26]


def test_a_rate_above_the_frame_rate_takes_every_frame_once() -> None:
    """No frame is taken twice, so a faster rate leaves instants without a frame."""
    taken = frames.at_rate(_line(Fraction(25), 5, None), Fraction(50))
    assert taken.frames.tolist() == [0, 1, 2, 3, 4] and taken.instants.tolist() == [0, 2, 4, 6, 8] and taken.whole == 10


def test_a_frame_just_before_an_instant_is_its_frame_and_the_next_frame_is_not() -> None:
    """A frame up to 0.1 ms early is at the instant, which is then past; 1.x took the frame after it as well."""
    regular = frames.Regular(Fraction(10))
    times = [0, 33_300_000, 66_700_000, 99_900_000, 133_300_000, 199_899_999, 233_300_000]
    assert [regular.takes(t) for t in times] == [0, None, None, 1, None, None, 2]
    assert _one_x(times, Fraction(10)) == [0, 3, 4, 6]


def test_instants_do_not_drift_at_a_period_that_is_not_whole_nanoseconds() -> None:
    """Ten hours of 15 fps from exact 30 fps times is every second frame."""
    regular = frames.Regular(Fraction(15))
    late = range(30 * 36_000, 30 * 36_000 + 300)
    found = [regular.takes(round(Fraction(i * NS, 30))) for i in (0, *late)]
    assert found[1:] == [i // 2 if i % 2 == 0 else None for i in late]


def test_a_frame_rate_that_is_not_positive_is_refused() -> None:
    """A rate of zero or below samples nothing."""
    with pytest.raises(ContentFault, match="frame rate"):
        frames.Regular(Fraction(0))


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


def _digest(
    parts: list[Part], zero: int = 0, end: int = 120 * MS, layout: str = "yuv420p", chunk: int = DEFAULT_CHUNK_SIZE
) -> str:
    digest = frames.FrameDigest(zero, chunk)
    for t, array in parts:
        digest.frame(layout, (16, 16), t, array)
    return digest.finish(end)


def _frame(seed: int) -> numpy.ndarray:
    return (numpy.arange(24 * 16, dtype=numpy.uint32).reshape(24, 16) * 3 + seed).astype(numpy.uint8)


def test_the_frame_digest_names_the_pixels_their_times_the_layout_and_the_length() -> None:
    """Equal clips are one root; a pixel, a time, a count, a layout or the length that differs is another."""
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
    stream += jcs_dumps({"end_ns": 200 * MS, "frames": 5})
    for size in (len(stream), 100, 7):
        chunks = [chunk_digest(stream[i : i + size]) for i in range(0, len(stream), size)]
        assert _digest(base, end=200 * MS, chunk=size) == content_root(size, chunks)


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


def test_one_pass_digests_each_span_of_its_frames() -> None:
    """Each span's root is its own frames', whatever other spans the pass serves."""
    found = [(i * 40 * MS, "yuv420p", (16, 16), _frame(i)) for i in range(6)]
    spans = [(40 * MS, 160 * MS), (80 * MS, 240 * MS)]
    both = frames.digested(spans, found)
    for span, done in zip(spans, both, strict=True):
        [alone] = frames.digested([span], found)
        assert done == alone
    times, root = both[0]
    expected = _digest([(t, f) for t, _, _, f in found[1:4]], 40 * MS, 160 * MS)
    assert times == [40 * MS, 80 * MS, 120 * MS] and root == expected
    assert frames.digested([(250 * MS, 260 * MS)], found) == [([], None)]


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
