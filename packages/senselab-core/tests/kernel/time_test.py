"""Time anchors, clock maps and spans."""

import sys
from fractions import Fraction
from types import FrameType
from typing import ClassVar

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab_core.kernel._base import Frozen, Nanoseconds, NonEmptyStr
from senselab_core.kernel.results import Events, Intervals, Transcript, TranscriptNode
from senselab_core.kernel.time import (
    AmbiguousClock,
    ClockFrame,
    Span,
    TimeAnchor,
    TimeMap,
    clocks_in,
    rebind,
    relabelled,
)
from senselab_core.testing.synth import tone


@pytest.mark.logic
def test_span_rejects_negative_duration() -> None:
    """A span ending before it starts is refused."""
    with pytest.raises(ValidationError):
        Span(start_ns=10, end_ns=5, clock_id="c")


@pytest.mark.logic
def test_span_allows_zero_duration_and_numpy_integers() -> None:
    """An instant is a span of zero length; numpy integers are accepted as plain ints."""
    s = Span(start_ns=numpy.int64(5), end_ns=5, clock_id="c")
    assert s.start_ns == s.end_ns == 5 and type(s.start_ns) is int


@pytest.mark.logic
@pytest.mark.parametrize("bad", [1.5, 1.0, True, "1", None])
def test_span_times_are_integer_nanoseconds_only(bad: object) -> None:
    """Floats, bools and strings are not nanoseconds."""
    with pytest.raises(ValidationError):
        Span(start_ns=bad, end_ns=10, clock_id="c")


@pytest.mark.logic
def test_span_needs_a_clock() -> None:
    """An empty clock id is refused."""
    with pytest.raises(ValidationError):
        Span(start_ns=0, end_ns=1, clock_id="")


@pytest.mark.logic
def test_span_is_frozen() -> None:
    """Spans are immutable."""
    s = Span(start_ns=0, end_ns=1, clock_id="c")
    with pytest.raises(ValidationError):
        s.end_ns = 2  # type: ignore[misc]


@pytest.mark.logic
def test_timemap_offset_and_drift() -> None:
    """A map adds the offset and the drift accumulated since the source origin."""
    m = TimeMap(source="a", target="b", offset_ns=1_000, drift_ppm=10.0)
    assert m.map(1_000_000_000) == 1_000_000_000 + 1_000 + 10_000


@pytest.mark.logic
def test_timemap_is_exact_over_long_recordings() -> None:
    """Drift over a year of nanoseconds is computed without float rounding."""
    year_ns = 365 * 86_400 * 10**9 + 7
    m = TimeMap(source="a", target="b", offset_ns=-3, drift_ppm=0.5)
    assert m.map(year_ns) == year_ns - 3 + (year_ns * 5 + 5_000_000) // 10_000_000


@pytest.mark.logic
def test_timemap_carries_format_and_refuses_bad_values() -> None:
    """A map is a formatted artifact; non-finite drift and negative uncertainty are refused."""
    assert TimeMap(source="a", target="b", offset_ns=0).format == "timemap@1.0"
    with pytest.raises(ValidationError):
        TimeMap(source="a", target="b", offset_ns=0, drift_ppm=float("nan"))
    with pytest.raises(ValidationError):
        TimeMap(source="a", target="b", offset_ns=0, uncertainty_ns=-1)
    with pytest.raises(ValidationError):
        TimeMap(source="a", target="b", offset_ns=0.5)


@pytest.mark.logic
def test_time_anchor_absolute_start_is_optional() -> None:
    """An anchor without an absolute start ties nothing to wall time."""
    assert TimeAnchor(clock_id="dev", absolute_start_ns=None).absolute_start_ns is None
    assert TimeAnchor(clock_id="dev", absolute_start_ns=1_700_000_000_000_000_000).clock_id == "dev"
    with pytest.raises(ValidationError):
        TimeAnchor(clock_id="dev", absolute_start_ns=1.5)


@pytest.mark.logic
def test_timemap_maps_integer_nanoseconds_only() -> None:
    """Mapping a float or bool time is refused."""
    m = TimeMap(source="a", target="b", offset_ns=0)
    for bad in (1.5, True):
        with pytest.raises(TypeError):
            m.map(bad)  # type: ignore[arg-type]


@pytest.mark.logic
def test_nanoseconds_bounded_to_int64() -> None:
    """Nanoseconds are int64: the extremes validate, one past either refuses."""
    assert Span(start_ns=-(2**63), end_ns=2**63 - 1, clock_id="c").end_ns == 2**63 - 1
    for bad in (2**63, 2**200):
        with pytest.raises(ValidationError):
            Span(start_ns=0, end_ns=bad, clock_id="c")
    with pytest.raises(ValidationError):
        Span(start_ns=-(2**63) - 1, end_ns=0, clock_id="c")
    with pytest.raises(ValidationError):
        TimeAnchor(clock_id="c", absolute_start_ns=2**64)


@pytest.mark.logic
@pytest.mark.parametrize("drift", [-1e6, 1e6, -3e6, 2e6])
def test_drift_cannot_reverse_or_stop_time(drift: float) -> None:
    """A drift of +/-1e6 ppm or beyond (which stops or reverses time) is refused."""
    with pytest.raises(ValidationError):
        TimeMap(source="a", target="b", offset_ns=0, drift_ppm=drift)


@pytest.mark.logic
@settings(max_examples=300, deadline=None)
@given(
    offset=st.integers(-(2**62), 2**62),
    drift=st.floats(-1e6, 1e6, exclude_min=True, exclude_max=True),
    t=st.integers(-(2**61), 2**61),
    step=st.integers(1, 10**12),
)
def test_timemap_never_reverses_time(offset: int, drift: float, t: int, step: int) -> None:
    """A map with drift inside its bounds never reverses time.

    The exact map is strictly increasing; rounded to integer nanoseconds it is non-decreasing, and
    strictly increasing for any two times whose exact images lie more than 1 ns apart.
    """
    m = TimeMap(source="a", target="b", offset_ns=offset, drift_ppm=drift)
    assert m.map(t) <= m.map(t + step)
    if step * (1 + Fraction(drift) / 1_000_000) > 1:
        assert m.map(t) < m.map(t + step)


@pytest.mark.logic
def test_rebind_moves_every_clock_relative_field() -> None:
    """Spans, intervals, events and transcript spans on the stored clock move to the reader's clock through the map."""
    stored, reader = TimeAnchor(clock_id="a", absolute_start_ns=None), TimeAnchor(clock_id="b", absolute_start_ns=7)
    shift = TimeMap(source="a", target="b", offset_ns=100)
    words = Transcript(
        segments=(TranscriptNode(text="hi", span=Span(start_ns=1, end_ns=2, clock_id="a")),),
        extent=Span(start_ns=0, end_ns=5, clock_id="a"),
        time_step_ns=1,
    )
    intervals = Intervals(start_ns=[0, 5], end_ns=[5, 9], label=["x", "y"], clock_id="a", time_step_ns=1)
    events = Events(time_ns=[3], label=["e"], value=None, clock_id="a", time_step_ns=1)
    other = Span(start_ns=0, end_ns=1, clock_id="c")
    out = rebind((words, intervals, events, other), stored, reader, shift)
    assert out[0].segments[0].span == Span(start_ns=101, end_ns=102, clock_id="b")
    assert out[0].extent == Span(start_ns=100, end_ns=105, clock_id="b")
    assert out[1] == Intervals(start_ns=[100, 105], end_ns=[105, 109], label=["x", "y"], clock_id="b", time_step_ns=1)
    assert out[2] == Events(time_ns=[103], label=["e"], value=None, clock_id="b", time_step_ns=1)
    assert out[3] is other and out[0].time_step_ns == 1
    assert rebind(stored, stored, reader, TimeMap(source="a", target="b", offset_ns=0)) == reader
    with pytest.raises(ValueError, match="keeps time"):
        rebind(stored, stored, reader, shift)
    with pytest.raises(ValueError, match="not 'a' to 'b'"):
        rebind(other, stored, reader, TimeMap(source="b", target="a", offset_ns=0))


class _Timed(Frozen):
    """A value on a clock with one clock-relative time and one duration."""

    clock_fields: ClassVar[tuple[str, ...]] = ("start_ns",)

    start_ns: Nanoseconds
    duration_ns: Nanoseconds
    clock_id: NonEmptyStr


@pytest.mark.logic
def test_rebind_leaves_duration_fields() -> None:
    """A re-bind shifts only the declared clock fields; a `*_ns` duration is not a time on the clock."""
    stored, reader = TimeAnchor(clock_id="a", absolute_start_ns=None), TimeAnchor(clock_id="b", absolute_start_ns=7)
    out = rebind(
        _Timed(start_ns=10, duration_ns=4, clock_id="a"), stored, reader, TimeMap(source="a", target="b", offset_ns=100)
    )
    assert (out.start_ns, out.duration_ns, out.clock_id) == (110, 4, "b")


@pytest.mark.logic
def test_a_clock_type_declares_its_clock_fields() -> None:
    """A type with a `clock_id` and no clock fields, or a clock field that is not a field, is refused at definition."""
    with pytest.raises(TypeError, match="clock_fields"):

        class _Silent(Frozen):
            onset_ns: Nanoseconds
            clock_id: NonEmptyStr

    with pytest.raises(TypeError, match="clock_fields"):

        class _Misspelt(Frozen):
            clock_fields: ClassVar[tuple[str, ...]] = ("onest_ns",)
            onset_ns: Nanoseconds
            clock_id: NonEmptyStr


def _anchor(clock: str, start: int | None = None) -> TimeAnchor:
    return TimeAnchor(clock_id=clock, absolute_start_ns=start)


@pytest.mark.logic
def test_a_frame_moves_each_value_once_when_one_pair_targets_another_pairs_clock() -> None:
    """Pairs a -> b and b -> c move a value on a to b and one on b to c: a single walk, never a second hop."""
    frame = ClockFrame.of({"a": _anchor("b"), "b": _anchor("c", 5)})
    on_a, on_b = Span(start_ns=1, end_ns=2, clock_id="a"), Span(start_ns=3, end_ns=4, clock_id="b")
    moved = frame.to_live((on_a, on_b, _anchor("a"), [_anchor("b")]))
    assert moved == (
        Span(start_ns=1, end_ns=2, clock_id="b"),
        Span(start_ns=3, end_ns=4, clock_id="c"),
        _anchor("b"),
        [_anchor("c", 5)],
    )


@pytest.mark.logic
def test_frames_join_and_refuse_one_clock_bound_to_two_anchors() -> None:
    """A join keeps equal pairs once and refuses one canonical clock on two live anchors (`AmbiguousClock`)."""
    one, other = ClockFrame.of({"a": _anchor("s", 1)}), ClockFrame.of({"b": _anchor("s", 1), "a": _anchor("s", 1)})
    assert one.joined(other) == ClockFrame.of({"a": _anchor("s", 1), "b": _anchor("s", 1)})
    assert one.joined(other).restricted({"b", "z"}) == ClockFrame.of({"b": _anchor("s", 1)})
    with pytest.raises(AmbiguousClock):
        one.joined(ClockFrame.of({"a": _anchor("s", 2)}))
    assert one.live_clock("a") == "s" and one.live_clock("q") == "q"


@pytest.mark.logic
def test_clocks_in_names_every_clock_a_value_carries() -> None:
    """A recording carries its anchor's clock; spans, intervals and transcripts theirs; containers their members'."""
    audio = tone(440.0, duration_s=0.01)
    spans = Intervals(start_ns=[0], end_ns=[5], label=["x"], clock_id="w", time_step_ns=1)
    assert clocks_in(audio) == {audio.identity}
    assert clocks_in([spans, (Span(start_ns=0, end_ns=1, clock_id="v"),)]) == {"w", "v"}
    assert clocks_in({"a": 1, "b": "text"}) == frozenset()


@pytest.mark.logic
def test_relabelled_moves_names_and_never_a_time() -> None:
    """A relabel renames clocks by the mapping and leaves every time as it was."""
    spans = Intervals(start_ns=[0, 5], end_ns=[5, 9], label=["x", "y"], clock_id="w", time_step_ns=1)
    out = relabelled(spans, {"w": "a"})
    assert out == Intervals(start_ns=[0, 5], end_ns=[5, 9], label=["x", "y"], clock_id="a", time_step_ns=1)
    assert relabelled(spans, {}) is spans


@pytest.mark.logic
def test_moving_a_recordings_anchor_hashes_no_samples() -> None:
    """Serving a recording on its live anchor digests none of its samples: no `npy_digest` call is made."""
    audio = tone(440.0, duration_s=0.5)
    calls: list[str] = []

    def count(frame: FrameType, event: str, _: object) -> None:
        if event == "call" and frame.f_code.co_name == "npy_digest":
            calls.append(event)

    sys.setprofile(count)
    try:
        moved = ClockFrame.of({audio.identity: _anchor("session", 2**60)}).to_live(audio)
    finally:
        sys.setprofile(None)
    assert moved.anchor == _anchor("session", 2**60) and moved.identity == audio.identity
    assert calls == []


@pytest.mark.logic
def test_a_frame_keeps_an_absolute_start_beyond_two_to_the_53_through_json() -> None:
    """A frame's absolute start survives its JSON form exactly, past the doubles' integer range."""
    frame = ClockFrame.of({"a": _anchor("s", 2**53 + 1)})
    assert ClockFrame.model_validate_json(frame.model_dump_json()) == frame


@pytest.mark.logic
def test_merged_frames_drop_a_clock_two_frames_bind_differently_and_keep_the_rest() -> None:
    """A clock the frames agree on stays bound; one they bind to two anchors is dropped for all, never first-wins."""
    one = ClockFrame.of({"a": _anchor("s", 1), "c": _anchor("x")})
    other = ClockFrame.of({"a": _anchor("t", 2), "c": _anchor("x"), "d": _anchor("y")})
    for order in ((one, other), (other, one)):
        merged, dropped = ClockFrame.merged(order)
        assert merged == ClockFrame.of({"c": _anchor("x"), "d": _anchor("y")}) and dropped == {"a"}
    assert ClockFrame.merged([]) == (ClockFrame(), frozenset())
