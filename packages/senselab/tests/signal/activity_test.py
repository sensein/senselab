"""`signal.activity`: spans where a track is up, with hysteresis, against known answers and 1.x `propose_spans`."""

import json
import math
from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.signal.tasks import activity
from senselab.signal.tasks import series as series_helpers
from senselab.signal.tasks import spans as algebra
from senselab.signal.tasks.floor import FLOOR_DBFS
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import ChannelInfo, RegularGroup
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_core.testing.synth import accelerometry
from senselab_worker.faults import ContentFault, UnsupportedInput

LOCK_RECORDS = packaged_lock_records("senselab")
HERE = Path(__file__).resolve().parent
MEMBERS = HERE.parent / "consolidation" / "members.yaml"
GOLDEN = json.loads((HERE / "data" / "signal_qc_1x.json").read_text())
NS = 1_000_000_000
SLOW = settings(max_examples=40)


def _track(values: Any, rate: float = 10.0, units: str = "dB") -> RegularGroup:  # noqa: ANN401
    channel = ChannelInfo(name="level", type="level", units=units)
    data = numpy.asarray(values, dtype=numpy.float32).reshape(1, -1)
    return RegularGroup(channels=(channel,), sampling_rate=rate, data=data)


def _spans(run: Run, track: Any, **params: Any) -> Intervals:  # noqa: ANN401
    out = run(activity, params, series=track)["spans"]
    assert isinstance(out, Intervals) and out.clock_id == series_helpers.clock_of(track)
    return out


def _seconds(out: Intervals) -> list[tuple[float, float]]:
    return [(s / NS, e / NS) for s, e in zip(out.start_ns.tolist(), out.end_ns.tolist(), strict=True)]


@pytest.mark.logic
def test_a_run_above_the_level_is_one_span_from_its_first_sample_to_the_one_after_its_last(run: Run) -> None:
    """Samples 3 to 5 of a 10 Hz track are up: the span is [0.3 s, 0.6 s), in integer ns on the track's clock."""
    out = _spans(run, _track([0, 0, 0, 5, 6, 5, 0, 0, 0, 0]), on_level=4.0)
    assert out.start_ns.tolist() == [300_000_000] and out.end_ns.tolist() == [600_000_000]
    assert out.time_step_ns == 100_000_000 and out.label.tolist() == [0]


@pytest.mark.logic
def test_activity_hysteresis_no_chatter(run: Run) -> None:
    """A track wobbling around one level chatters into many spans with `on == off` and is one with `off < on`."""
    wobble = [0, 0, 5.1, 4.9, 5.1, 4.9, 5.1, 4.9, 5.1, 0, 0]
    track = _track(wobble)
    chattering = _spans(run, track, on_level=5.0)
    steady = _spans(run, track, on_level=5.0, off_level=4.0)
    assert len(chattering.start_ns) == 4
    assert _seconds(steady) == [(0.2, 0.9)]


@pytest.mark.logic
def test_a_run_between_the_levels_never_opens_a_span(run: Run) -> None:
    """A run above `off_level` that never reaches `on_level` is not activity; one that does is, whole."""
    out = _spans(run, _track([0, 3, 3, 3, 0, 3, 6, 3, 0, 0]), on_level=5.0, off_level=2.0)
    assert _seconds(out) == [(0.5, 0.8)]


@pytest.mark.logic
def test_spans_apart_by_at_most_min_gap_merge_and_spans_shorter_than_min_duration_drop(run: Run) -> None:
    """The gap rule is exact in integer ns: a gap of 0.3 s merges under `min_gap_s=0.3`, not under 0.29."""
    track = _track([5, 5, 0, 0, 0, 5, 5, 0, 0, 0, 0, 5, 0, 0])
    assert _seconds(_spans(run, track, on_level=4.0)) == [(0.0, 0.2), (0.5, 0.7), (1.1, 1.2)]
    assert _seconds(_spans(run, track, on_level=4.0, min_gap_s=0.29)) == [(0.0, 0.2), (0.5, 0.7), (1.1, 1.2)]
    assert _seconds(_spans(run, track, on_level=4.0, min_gap_s=0.3)) == [(0.0, 0.7), (1.1, 1.2)]
    assert _seconds(_spans(run, track, on_level=4.0, min_gap_s=0.3, min_duration_s=0.2)) == [(0.0, 0.7)]


@pytest.mark.logic
def test_the_gap_rule_of_activity_is_the_gap_rule_of_spans_merge_gaps(run: Run) -> None:
    """A gap of exactly two samples at 100 Hz joins under `min_gap_s=0.02` both inside `activity` and in `spans`."""
    values = [0.0] * 2 + [9.0] * 3 + [0.0] * 2 + [9.0] + [0.0] * 2
    track = _track(values, rate=100.0)
    inside = _spans(run, track, on_level=8.0, min_gap_s=0.02)
    apart = _spans(run, track, on_level=8.0)
    composed = merge_gaps(apart, 0.02)
    assert len(apart.start_ns) == 2 and _seconds(inside) == _seconds(composed) == [(0.02, 0.08)]
    assert inside.start_ns.tolist() == composed.start_ns.tolist() and inside.end_ns.tolist() == composed.end_ns.tolist()


def merge_gaps(spans: Intervals, gap_s: float) -> Intervals:
    """Return `spans` with the gaps of at most `gap_s` closed by `signal.spans`."""
    [result] = algebra.handle(
        None,
        [{"id": "a", "inputs": {"spans": [wire_form(spans, READER)]}}],
        {"op": "merge_gaps", "gap_s": gap_s, "backend_params": {}},
    )
    out = from_wire_form(result["outputs"]["spans"])
    assert isinstance(out, Intervals)
    return out


@pytest.mark.logic
def test_a_span_has_its_peak_as_a_value_column_in_the_tracks_units(run: Run) -> None:
    """Each span's `peak` is the largest sample inside it, in the track's unit."""
    out = _spans(run, _track([0, 5, 9, 5, 0, 7, 0], units="g"), on_level=4.0)
    assert out.value_names == ("peak", "rise_s") and out.value_units == ("g", "s")
    assert out.values is not None and out.values[:, 0].tolist() == [9.0, 7.0]


@pytest.mark.logic
def test_a_span_says_how_long_it_took_to_its_peak(run: Run) -> None:
    """`rise_s` is from the span's start to the first sample at its peak, over a gap that was merged too."""
    track = _track([0, 5, 9, 9, 0, 7, 7, 0, 5, 0, 0, 6, 0, 8, 0], units="g")
    for min_gap_s, rises in ((0.0, [0.1, 0.0, 0.0, 0.0]), (0.1, [0.1, 0.2])):
        out = _spans(run, track, on_level=6.0, off_level=4.0, min_gap_s=min_gap_s)
        assert out.values is not None and out.values[:, 1] == pytest.approx(rises)


@pytest.mark.logic
def test_a_span_that_begins_with_the_track_has_no_rise(run: Run) -> None:
    """Its start is not known, so `rise_s` is missing, also after a merge; the next span has one."""
    for values in ([5, 9, 0, 0, 5, 9, 0], [9, 0, 9, 0, 0, 5, 9]):
        out = _spans(run, _track(values, units="g"), on_level=4.0, min_gap_s=0.1)
        assert out.values is not None and out.values[:, 1] == pytest.approx([numpy.nan, 0.1], nan_ok=True)


@pytest.mark.logic
@pytest.mark.parametrize(("units", "relative", "rise"), [("dBFS", False, 0.2), ("dB", True, 0.2), ("g", False, 0.3)])
def test_a_level_has_risen_within_a_decibel_of_its_peak(run: Run, units: str, relative: bool, rise: float) -> None:
    """The rise of a level ends within a decibel of its highest value, and that of another unit at the highest."""
    params = {"relative": True, "floor_percentile": 0.0} if relative else {}
    track = _track([0, 0, 5, 18.9, 19.1, 20, 19.9, 0], units=units)
    out = _spans(run, track, on_level=4.0, **params)
    assert out.values is not None and out.values.tolist() == [pytest.approx([20.0, rise])]


@pytest.mark.logic
def test_relative_levels_are_above_the_floor_percentile_of_the_track(run: Run) -> None:
    """The floor is a percentile of the track; levels are offsets above it and the peak is above the floor."""
    values = numpy.array([-60.0] * 80 + [-40.0] * 10 + [-60.0] * 10, dtype=numpy.float64)
    track = _track(values, units="dBFS")
    out = _spans(run, track, on_level=12.0, relative=True, floor_percentile=10.0)
    assert _seconds(out) == [(8.0, 9.0)] and out.value_units == ("dB", "s")
    assert out.values is not None and out.values[0, 0] == pytest.approx(20.0)
    assert _spans(run, track, on_level=-40.0).start_ns.tolist() == [8_000_000_000]


@pytest.mark.logic
@pytest.mark.parametrize("units", ["dBFS", "dB"])
def test_floor_valued_samples_of_a_level_track_are_unmeasured_not_quiet_or_loud(run: Run, units: str) -> None:
    """A sample at `FLOOR_DBFS` has no level: it does not set the floor, and it never opens or holds a span."""
    values = [FLOOR_DBFS] * 20 + [-60.0] * 60 + [-30.0] * 10 + [FLOOR_DBFS] * 10
    out = _spans(run, _track(values, units=units), on_level=20.0, relative=True, floor_percentile=10.0)
    assert out.values is not None and out.values[0, 0] == pytest.approx(30.0)
    assert _seconds(out) == [(8.0, 9.0)]
    held = _spans(run, _track([FLOOR_DBFS] * 5 + [-20.0] * 5 + [FLOOR_DBFS] * 5, units=units), on_level=-40.0)
    assert _seconds(held) == [(0.5, 1.0)]


@pytest.mark.logic
def test_a_relative_track_with_nothing_measurable_is_refused_not_read_as_quiet(refused: Refused) -> None:
    """A track of floor-valued samples has no floor: it is an error, not an empty list of spans."""
    track = _track([FLOOR_DBFS] * 10, units="dBFS")
    error = refused(activity, {"on_level": 3.0, "relative": True, "floor_percentile": 10.0}, series=track)
    assert isinstance(error, ContentFault) and "measurable" in str(error)


@pytest.mark.logic
def test_a_floor_track_gives_the_floor_of_a_part_or_of_several_channels(run: Run, refused: Refused) -> None:
    """A part that is loud throughout has no span over its own floor and one over that of the whole recording."""
    whole = [-60.0] * 9 + [-30.0] * 3
    part, relative = _track(whole[-3:], units="dBFS"), {"on_level": 20.0, "relative": True, "floor_percentile": 10.0}
    assert _seconds(_spans(run, part, **relative)) == []

    def over(floor: Any) -> Intervals:  # noqa: ANN401
        out = run(activity, relative, series=part, floor=floor)["spans"]
        assert isinstance(out, Intervals)
        return out

    found = over(_track(whole, units="dBFS"))
    assert _seconds(found) == [(0.0, 0.3)] and found.values is not None and found.values[0, 0] == 30.0
    named = tuple(ChannelInfo(name=f"b{i}", type="level", units="dBFS") for i in range(2))
    bands = numpy.array([whole[-3:], [FLOOR_DBFS, -60.0, -60.0]], dtype=numpy.float32)
    assert _seconds(over(RegularGroup(channels=named, sampling_rate=10.0, data=bands))) == [(0.0, 0.3)]
    for asked, floor, said in (({"on_level": -40.0}, part, "set relative"), (relative, _track(whole), "in one unit")):
        error = refused(activity, asked, series=part, floor=floor)
        assert isinstance(error, UnsupportedInput) and said in str(error)


@pytest.mark.logic
def test_floor_valued_samples_of_a_float64_track_are_unmeasured(run: Run) -> None:
    """`FLOOR_DBFS` held in float64 is not the float32 value nearest to it, and does not set the floor either."""
    channel = ChannelInfo(name="level", type="level", units="dBFS")
    values = numpy.array([[FLOOR_DBFS] * 5 + [-60.0] * 5 + [-40.0] * 2])
    track = RegularGroup(channels=(channel,), sampling_rate=10.0, data=values)
    out = _spans(run, track, on_level=12.0, relative=True, floor_percentile=0.0)
    assert _seconds(out) == [(1.0, 1.2)]


@pytest.mark.logic
def test_nothing_above_the_level_is_no_spans_and_a_multichannel_track_is_refused(run: Run, refused: Refused) -> None:
    """A quiet track gives an empty `Intervals`; a track of several channels is refused with the fix."""
    assert len(_spans(run, _track([0.0] * 10), on_level=1.0).start_ns) == 0
    error = refused(activity, {"on_level": 1.0}, series=accelerometry(1.0, 10.0))
    assert isinstance(error, UnsupportedInput) and "signal.channels" in str(error)


@pytest.mark.logic
def test_params_refuse_levels_and_floors_that_contradict() -> None:
    """`off_level` above `on_level`, a relative call with no floor and a floor with no relative are refused."""
    for bad in (
        {"on_level": 1.0, "off_level": 2.0},
        {"on_level": 1.0, "relative": True},
        {"on_level": 1.0, "floor_percentile": 10.0},
        {"on_level": 1.0, "relative": True, "floor_percentile": 101.0},
        {"on_level": math.inf},
    ):
        with pytest.raises(ValidationError):
            activity.ActivityParams.model_validate(bad)


def _direct(track: Any, **params: Any) -> Intervals:  # noqa: ANN401
    """Return the spans of one call, without the `run` fixture, which hypothesis cannot take."""
    [result] = activity.handle(
        None,
        [{"id": "a", "inputs": {"series": wire_form(track, READER), "floor": None}}],
        {**params, "backend_params": {}},
    )
    assert "error" not in result, result.get("error")
    out = from_wire_form(result["outputs"]["spans"])
    assert isinstance(out, Intervals)
    return out


def _oracle(values: list[float], on: float, off: float) -> list[tuple[int, int]]:
    """Return the sample ranges of maximal runs at or above `off` that hold a sample at or above `on`."""
    found: list[tuple[int, int]] = []
    i = 0
    while i < len(values):
        if values[i] < off:
            i += 1
            continue
        j = i
        while j < len(values) and values[j] >= off:
            j += 1
        if max(values[i:j]) >= on:
            found.append((i, j))
        i = j
    return found


@pytest.mark.logic
@SLOW
@given(
    values=st.lists(st.sampled_from([0.0, 0.5, 1.0, 2.0]), min_size=1, max_size=60),
    off=st.sampled_from([0.5, 1.0, 2.0]),
)
def test_spans_are_the_runs_at_off_level_that_reach_on_level_in_order_and_apart(
    values: list[float], off: float
) -> None:
    """Over any track the spans are exactly the oracle's runs, rising and never touching."""
    on = 2.0
    out = _direct(_track(values, rate=4.0), on_level=on, off_level=off)
    got = [
        (round(s * 4 / NS), round(e * 4 / NS)) for s, e in zip(out.start_ns.tolist(), out.end_ns.tolist(), strict=True)
    ]
    assert got == _oracle(values, on, off)
    assert all(a[1] < b[0] for a, b in zip(got, got[1:], strict=False))


@pytest.mark.logic
@SLOW
@given(values=st.lists(st.sampled_from([0.0, 2.0]), min_size=2, max_size=60), gap=st.integers(0, 6))
def test_merged_spans_are_apart_by_at_least_the_gap_and_cover_every_sample_the_unmerged_ones_do(
    values: list[float], gap: int
) -> None:
    """After the gap rule no two spans are closer than `min_gap_s`, and none of the unmerged coverage is lost."""
    track = _track(values, rate=4.0)
    plain = _direct(track, on_level=2.0)
    merged = _direct(track, on_level=2.0, min_gap_s=gap / 4.0)
    for a, b in zip(merged.end_ns.tolist(), merged.start_ns.tolist()[1:], strict=False):
        assert b - a >= gap * NS // 4
    for s, e in zip(plain.start_ns.tolist(), plain.end_ns.tolist(), strict=True):
        assert any(ms <= s and e <= me for ms, me in zip(merged.start_ns.tolist(), merged.end_ns.tolist(), strict=True))


def _member(name: str) -> Any:  # noqa: ANN401
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == name]
    return member


@pytest.mark.logic
def test_member_propose_spans_parity(run: Run) -> None:
    """1.x `propose_spans` on a 100 Hz dB track is `on_level == off_level == k_db` above the floor percentile.

    Its merge separation and transition window are one rule here: spans closer than the longer of the two merge. 1.x
    merged a gap shorter than that, 2.x one of at most `min_gap_s`, so the call gives one sample less.
    """
    member = _member("propose_spans")
    assert (member.task, member.status) == ("signal.activity", "ported")
    case = GOLDEN["propose_spans"]
    track = _track(case["envelope"], rate=float(case["rate"]), units="dBFS")
    gap = (round(max(case["min_separation_ms"], case["transition_window_ms"]) * case["rate"] / 1000) - 1) / case["rate"]
    out = _spans(
        run,
        track,
        on_level=case["k_db"],
        relative=True,
        floor_percentile=case["percentile"],
        min_gap_s=gap,
        min_duration_s=case["min_duration_ms"] / 1000.0,
    )
    assert [(round(a, 6), round(b, 6)) for a, b in _seconds(out)] == [(a, b) for a, b, _, _ in case["spans"]]
    assert out.values is not None
    numpy.testing.assert_allclose(out.values[:, 0], [p for _, _, p, _ in case["spans"]], atol=1e-4)


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """The ported member's params are values of the task's params, and a call has no default level."""
    member = _member("propose_spans")
    activity.ActivityParams.model_validate({"on_level": 1.0, "floor_percentile": 10.0, **member.params})
    assert member.former_defaults == {}
    defaults = activity.ActivityParams(on_level=1.0)
    assert (defaults.off_level, defaults.relative, defaults.min_duration_s, defaults.min_gap_s) == (
        None,
        False,
        0.0,
        0.0,
    )
    with pytest.raises(ValidationError):
        activity.ActivityParams.model_validate({})


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.activity::", "signal.activity/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
