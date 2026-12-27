"""Where the frame reader starts a clip: before its start however far off a seek lands, over containers that miss."""

import itertools
from collections.abc import Callable, Collection, Iterator
from fractions import Fraction
from io import BytesIO
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from senselab.multimodal import frames
from senselab_worker import fake_av
from senselab_worker.faults import ContentFault

pytestmark = pytest.mark.logic

MS = 1_000_000
TIMES = [i * 100 for i in range(12)]
"""The frames' times in ms; every fourth is a keyframe."""
ALL = range(len(TIMES))
"""The frames whose time the file states; the rest are counted from those."""
Land = Callable[[int], int]
"""Which frame decodes first after a seek to a time in ms."""


class _Frame:
    """A decoded frame of one pixel that holds its position, or 99 where it decodes without those it is built from."""

    width, height, time_base = 1, 1, Fraction(1, 1000)
    format = SimpleNamespace(name="gray", has_palette=False, padded_bits_per_pixel=8, chroma_width=lambda width: 0)

    def __init__(self, position: int, t_ms: int | None, whole: bool) -> None:
        self.pts, self.key_frame, self.side_data = t_ms, position % 4 == 0, dict[str, bytes]()
        self.shown = position if whole else 99

    @property
    def planes(self) -> list[Any]:
        plane = numpy.full(1, self.shown, numpy.uint8).view(_Plane)
        return [plane]


class _Plane(numpy.ndarray):
    """The bytes of a frame's only plane."""

    width, height, line_size = 1, 1, 1


class _Opened(fake_av.Container):
    """A container of one video stream at `times`, whose seek lands on the frame that `land` says."""

    def __init__(self, land: Land, times: list[int] = TIMES, stated: Collection[int] = ALL) -> None:
        super().__init__([fake_av.Stream(0, "video", width=1, height=1)], [])
        self.land, self.times, self.stated = land, times, stated
        self.at, self.whole, self.sought = 0, True, list[int]()

    def seek(self, ticks: int, **options: object) -> None:
        self.sought.append(ticks)
        self.at, self.whole = self.land(ticks), False

    def demux(self, stream: fake_av.Stream) -> Iterator[Any]:
        while self.at < len(self.times):
            self.at += 1
            yield SimpleNamespace(dts=self.times[self.at - 1], size=1, pos=0 if self.at - 1 in self.stated else None)

    def decode(self, stream: fake_av.Stream) -> Iterator[Any]:
        while self.at < len(self.times):
            self.at += 1
            self.whole = self.whole or (self.at - 1) % 4 == 0
            yield _Frame(self.at - 1, self.times[self.at - 1], self.whole)


def _keyframe(ticks: int) -> int:
    """Land on the last keyframe at or before the time, as a seek should."""
    return max(0, ticks) // 400 * 4


def _next_keyframe(ticks: int) -> int:
    """Land on the keyframe after the time."""
    return 0 if ticks < 0 else ticks // 400 * 4 + 4


def _clip(monkeypatch: pytest.MonkeyPatch, opened: _Opened, start_ms: int, end_ms: int) -> list[int]:
    """Return the pixels of the frames of a clip of the video, through the call that gives clips their frames."""
    fake_av.install(monkeypatch, opened)
    span = (start_ms * MS, end_ms * MS)
    read = frames._visited(
        BytesIO(), span, lambda found, _: [int(form[3][0]) for form, _ in frames._formed(found, span)]
    )
    return read[0]


def _visited_at(monkeypatch: pytest.MonkeyPatch, opened: _Opened, indices: list[int]) -> list[int]:
    """Return the pixels of the frames at positions of the whole video, through the call that shows them one by one."""
    fake_av.install(monkeypatch, opened)
    shown: list[int] = []

    def see(index: int, t: int, frame: Any, early: Fraction) -> bool:  # noqa: ANN401
        shown.append(int(frames._form(t, frame)[3][0]))
        return True

    line = frames.timeline_of([t * MS for t in opened.times], None)
    frames._seen_at(BytesIO(), see, line, numpy.array(indices))
    return shown


LANDINGS: dict[str, Land] = {
    "a keyframe before": _keyframe,
    "the next keyframe": _next_keyframe,
    "two keyframes on": lambda ticks: 0 if ticks < 0 else ticks // 400 * 4 + 8,
    "past the end": lambda ticks: 0 if ticks < 0 else 12,
    "between keyframes": lambda ticks: max(0, ticks) // 100,
    "the start": lambda ticks: 0,
}


@pytest.mark.parametrize("stated", [ALL, range(0, 12, 3)], ids=["all times", "some times"])
@pytest.mark.parametrize("land", LANDINGS)
def test_a_clip_holds_the_frames_of_its_span_wherever_a_seek_lands(
    monkeypatch: pytest.MonkeyPatch, land: str, stated: range
) -> None:
    """Every span's frames are the whole video's, from the first on, and each is decoded from a keyframe."""
    for first, last in itertools.combinations(range(12), 2):
        for early in (0, 1, 99):
            opened = _Opened(LANDINGS[land], stated=stated)
            assert _clip(monkeypatch, opened, first * 100 - early, last * 100) == list(range(first, last))


def test_a_clip_that_starts_where_two_frames_share_a_time_holds_both(monkeypatch: pytest.MonkeyPatch) -> None:
    """The second of them is the keyframe a seek to that time lands on; the first is found all the same."""
    times = [*TIMES[:7], TIMES[8], *TIMES[8:]]
    assert _clip(monkeypatch, _Opened(_keyframe, times), 800, 1000) == [7, 8, 9]


@pytest.mark.parametrize("stated", [ALL, range(0, 12, 3), range(6)], ids=["all times", "some times", "early times"])
@pytest.mark.parametrize("land", LANDINGS)
def test_the_frame_at_a_position_is_shown_wherever_a_seek_lands(
    monkeypatch: pytest.MonkeyPatch, land: str, stated: range
) -> None:
    """Of two frames that share a time, each is shown at its own position."""
    times = [*TIMES[:7], TIMES[8], *TIMES[8:]]
    for wanted in ([0, 5, 11], [7], [8], [7, 8, 9], [9, 11]):
        assert _visited_at(monkeypatch, _Opened(LANDINGS[land], times, stated), wanted) == wanted


def test_positions_from_the_first_whose_time_is_counted_on_are_shown_in_one_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first is sought, at a cost of its own; a read from the start for each of the rest would add up."""
    opened = _Opened(_keyframe, stated=set(ALL) - {5, 6, 9, 10})
    assert _visited_at(monkeypatch, opened, [2, 6, 7, 9, 11]) == [2, 6, 7, 9, 11]
    assert opened.sought.count(frames.EARLIEST_TICKS) == 1 and opened.sought[-1] == frames.EARLIEST_TICKS


@pytest.mark.parametrize("missing", [8, 9])
def test_a_position_is_not_sought_when_a_time_up_to_its_own_is_counted(
    monkeypatch: pytest.MonkeyPatch, missing: int
) -> None:
    """The time of the frame itself counts too: after a seek it may differ, and another frame be shown."""
    opened = _Opened(_keyframe, stated=set(ALL) - {missing})
    assert _visited_at(monkeypatch, opened, [9]) == [9] and opened.sought[-1] == frames.EARLIEST_TICKS


def test_the_frame_at_a_position_is_sought_when_the_times_up_to_it_are_stated(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first frame of a video needs no seek to a time, so a read from the start for it does not end the seeks."""
    opened = _Opened(_keyframe, stated=set(ALL) - {3, 10})
    assert _visited_at(monkeypatch, opened, [0, 5, 9]) == [0, 5, 9]
    assert opened.sought.count(frames.EARLIEST_TICKS) == 1 and opened.sought[-1] == 900


def test_a_position_whose_frame_is_not_found_again_is_a_content_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """The frame after it is not shown in its place."""
    opened = _Opened(_keyframe)
    fake_av.install(monkeypatch, opened)
    line = frames.timeline_of([0, 250 * MS, 300 * MS], None)
    with pytest.raises(ContentFault, match="no frame of the stream is at 250000000 ns"):
        frames._seen_at(BytesIO(), lambda *_: True, line, numpy.array([1]))


def test_a_seek_that_fails_is_tried_again_from_further_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """A container that refuses to go to a time, or whose frames do not decode there, is read from before it."""

    def refusing(ticks: int) -> int:
        if ticks > 500:
            raise fake_av.Error("Operation not permitted")
        return _keyframe(ticks)

    assert _clip(monkeypatch, _Opened(refusing), 900, 1100) == [9, 10]


def test_a_landing_before_the_start_is_not_sought_from_further_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """One place is enough where the container lands as it should."""
    opened = _Opened(_keyframe)
    assert _clip(monkeypatch, opened, 900, 1100) == [9, 10] and set(opened.sought) == {900}


@pytest.mark.parametrize("missing", [8, 9, 10])
def test_a_clip_whose_times_the_file_does_not_all_state_is_read_from_the_start(
    monkeypatch: pytest.MonkeyPatch, missing: int
) -> None:
    """A time that is counted may differ after a seek, so one between the landing and the clip's end is enough."""
    opened = _Opened(_keyframe, stated=set(ALL) - {missing})
    assert _clip(monkeypatch, opened, 900, 1100) == [9, 10] and opened.sought[-1] == frames.EARLIEST_TICKS


def test_a_time_the_file_does_not_state_outside_the_clip_does_not_matter(monkeypatch: pytest.MonkeyPatch) -> None:
    """The clip is read from the keyframe before it."""
    opened = _Opened(_keyframe, stated=set(ALL) - {3, 11})
    assert _clip(monkeypatch, opened, 900, 1100) == [9, 10] and set(opened.sought) == {900}


def test_a_video_that_cannot_be_read_from_its_start_again_is_a_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every seek lands too late, so a clip would lack its first frames: the fault says where the seek went."""
    with pytest.raises(ContentFault, match="first frame is at 0 ns, and a seek to its start gives one at 800000000 ns"):
        _clip(monkeypatch, _Opened(lambda ticks: 8), 500, 1100)
    with pytest.raises(ContentFault, match="gives no frame"):
        _clip(monkeypatch, _Opened(lambda ticks: 12), 500, 1100)


def test_a_clip_of_frames_out_of_time_order_is_a_content_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """The frames of a span are not next to each other in such a video, so none is cut from it."""
    for start in (0, 500):
        with pytest.raises(ContentFault, match="not in time order"):
            _clip(monkeypatch, _Opened(_keyframe, [*TIMES[:9], 1000, 900, 1100]), start, 1200)
