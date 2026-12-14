"""`signal.windows`: regular windows over a series, in exact integer nanoseconds, against known answers and 1.x."""

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from senselab.signal.tasks import crop, windows
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Audio, ChannelInfo, RegularGroup, RegularRecording
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Refused, Run
from senselab_core.testing.synth import accelerometry
from senselab_worker.faults import ContentFault

LOCK_RECORDS = packaged_lock_records("senselab")
HERE = Path(__file__).resolve().parent
MEMBERS = HERE.parent / "consolidation" / "members.yaml"
GOLDEN = json.loads((HERE / "data" / "spectrum_1x.json").read_text())
NS = 1_000_000_000
SLOW = settings(max_examples=40, deadline=None)


def _zeros(seconds: float, rate: float) -> Audio:
    return Audio.from_array(numpy.zeros((1, round(seconds * rate)), dtype=numpy.float32), rate)


def _call(run: Run, series: Any, **params: Any) -> Any:  # noqa: ANN401
    return run(windows, params, series=series)["windows"]


def _seconds(out: Any) -> list[tuple[float, float]]:  # noqa: ANN401
    return [(s / NS, e / NS) for s, e in zip(out.start_ns.tolist(), out.end_ns.tolist(), strict=True)]


@pytest.mark.logic
def test_windows_of_ten_seconds_by_three_every_one_start_at_each_second_and_the_last_ends_at_the_end(run: Run) -> None:
    """Eight windows start at 0 ... 7 s, each 3 s long, on the series' clock, at the series' sample step."""
    series = _zeros(10.0, 100.0)
    out = _call(run, series, length_s=3.0, hop_s=1.0)
    assert _seconds(out) == [(float(i), float(i + 3)) for i in range(8)]
    assert out.clock_id == series.anchor.clock_id and out.time_step_ns == 10_000_000
    assert out.label.tolist() == list(range(8))


@pytest.mark.logic
def test_a_last_window_that_the_hop_does_not_reach_is_pinned_to_the_end_of_the_series(run: Run) -> None:
    """With a 2.5 s hop the grid gives 0, 2.5 and 5 s; the tail 7.5 to 10 s is covered by the window 7 to 10 s."""
    assert _seconds(_call(run, _zeros(10.0, 100.0), length_s=3.0, hop_s=2.5)) == [
        (0.0, 3.0),
        (2.5, 5.5),
        (5.0, 8.0),
        (7.0, 10.0),
    ]


@pytest.mark.logic
def test_a_series_no_longer_than_one_window_is_one_window_over_all_of_it(run: Run) -> None:
    """Two seconds under a 3 s window is the single window 0 to 2 s: windows are never longer than the series."""
    assert _seconds(_call(run, _zeros(2.0, 100.0), length_s=3.0, hop_s=1.0)) == [(0.0, 2.0)]
    assert _seconds(_call(run, _zeros(3.0, 100.0), length_s=3.0, hop_s=1.0)) == [(0.0, 3.0)]


@pytest.mark.logic
def test_windows_tile_with_a_tail_that_folds_into_the_last_window_or_is_dropped(run: Run) -> None:
    """22 s in 10 s tiles leaves 2 s, under the 3 s a tail needs: folded it ends the last tile, dropped it is gone."""
    series = _zeros(22.0, 10.0)
    folded = _call(run, series, length_s=10.0, tail="fold", min_tail_s=3.0)
    dropped = _call(run, series, length_s=10.0, tail="drop", min_tail_s=3.0)
    assert _seconds(folded) == [(0.0, 10.0), (10.0, 22.0)]
    assert _seconds(dropped) == [(0.0, 10.0), (10.0, 20.0)]


@pytest.mark.logic
def test_a_tail_of_at_least_the_minimum_is_a_window_of_its_own(run: Run) -> None:
    """A 3 s tail meets a 3 s minimum exactly, in integer nanoseconds, so it is kept whichever way short tails go."""
    series = _zeros(13.0, 10.0)
    for tail in ("fold", "drop"):
        assert _seconds(_call(run, series, length_s=10.0, tail=tail, min_tail_s=3.0)) == [(0.0, 10.0), (10.0, 13.0)]


@pytest.mark.logic
def test_times_are_exact_integer_nanoseconds_when_the_rate_does_not_divide_a_second(run: Run) -> None:
    """At 3 Hz ten samples last 3 333 333 333.33 ns: the last end is the floor, which `crop` accepts as an end."""
    series = Audio.from_array(numpy.arange(10, dtype=numpy.float32).reshape(1, -1) / 10, 3.0)
    out = _call(run, series, length_s=1.0, hop_s=0.7)
    assert out.end_ns[-1] == 3_333_333_333
    assert out.start_ns.tolist() == [0, 700_000_000, 1_400_000_000, 2_100_000_000, 2_333_333_333]
    assert out.time_step_ns == 333_333_333
    clips = run(crop, {"pad_s": 0.0}, series=series, spans=out)["clips"]
    assert [c.frames for c in clips] == [3] * 5


@pytest.mark.logic
@pytest.mark.parametrize("source", [_zeros(4.0, 50.0), accelerometry(4.0, 50.0)], ids=["audio", "accelerometry"])
def test_windows_are_on_the_clock_of_the_series_and_cut_it_exactly(run: Run, source: Any) -> None:  # noqa: ANN401
    """The same task object windows either class; each window cuts its series into clips of the window's samples."""
    out = _call(run, source, length_s=1.0, hop_s=1.0)
    assert out.clock_id == source.anchor.clock_id
    clips = run(crop, {"pad_s": 0.0}, series=source, spans=out)["clips"]
    assert [type(c) for c in clips] == [type(source)] * 4 and [c.frames for c in clips] == [50] * 4


@pytest.mark.logic
@SLOW
@given(
    frames=st.integers(1, 3000),
    rate=st.sampled_from([3.0, 7.0, 50.0, 1000.0, 44100.0]),
    length_ms=st.integers(1, 4000),
    hop_ms=st.integers(1, 4000),
)
def test_windows_lie_inside_the_series_start_in_order_and_leave_no_gap_in_coverage(
    frames: int, rate: float, length_ms: int, hop_ms: int
) -> None:
    """Pinned windows cover the series from 0 to its end with no gap, each as long as the window unless it is shorter.

    They stay in `[0, duration]`, rise in start and begin at most one hop apart.
    """
    out = windows.windows_of(frames, rate, windows.WindowsParams(length_s=length_ms / 1000, hop_s=hop_ms / 1000))
    duration = math.floor(Fraction(frames) * NS / Fraction(rate))
    starts, ends = out
    assert starts[0] == 0 and ends[-1] == duration and all(0 <= s < e <= duration for s, e in zip(starts, ends))
    assert all(b > a for a, b in zip(starts, starts[1:]))
    assert all(b - a <= round(hop_ms * 1e6) for a, b in zip(starts, starts[1:]))
    assert all(e - s == min(round(length_ms * 1e6), duration) for s, e in zip(starts, ends))


@pytest.mark.logic
def test_a_bare_group_is_on_the_clock_its_content_names(run: Run) -> None:
    """A group that is not a recording has no anchor: its windows are on its content identity, as a clip's are."""
    group = RegularGroup(
        channels=(ChannelInfo(name="c", type="audio", units="FS"),),
        sampling_rate=100.0,
        data=numpy.zeros((1, 100), dtype=numpy.float32),
    )
    out = _call(run, group, length_s=0.5)
    assert out.clock_id == RegularRecording.identity_of({RegularRecording.GROUP: group})
    assert _seconds(out) == [(0.0, 0.5), (0.5, 1.0)]


@pytest.mark.logic
def test_a_series_without_samples_is_a_content_fault(refused: Refused) -> None:
    """A window over nothing is undefined: the item fails, naming the series."""
    empty = RegularGroup(
        channels=(ChannelInfo(name="c", type="audio", units="FS"),),
        sampling_rate=100.0,
        data=numpy.zeros((1, 0), dtype=numpy.float32),
    )
    assert isinstance(refused(windows, {"length_s": 1.0}, series=empty), ContentFault)


@pytest.mark.logic
@pytest.mark.parametrize(
    "params",
    [
        {"length_s": 0.0},
        {"length_s": -1.0},
        {"length_s": float("inf")},
        {"length_s": 1.0, "hop_s": 0.0},
        {"length_s": 1.0, "hop_s": float("nan")},
        {"length_s": 1.0, "tail": "fold", "hop_s": 0.5},
        {"length_s": 1.0, "tail": "fold", "min_tail_s": 2.0},
        {"length_s": 1.0, "min_tail_s": 0.5},
        {"length_s": 1.0, "min_tail_s": -0.1},
    ],
)
def test_a_window_that_is_not_a_positive_finite_length_or_a_tail_rule_that_contradicts_is_refused(
    params: dict[str, Any],
) -> None:
    """Bad lengths and hops, an overlapping tiling, a tail longer than a window and a `pin` minimum are refused.

    Zero, negative and non-finite lengths and hops, `fold` or `drop` over an overlap, and a minimum tail under `pin`
    (which keeps every window whole) fail when the params are built.
    """
    with pytest.raises(ValidationError):
        windows.WindowsParams(**params)


def _member(name: str) -> Any:  # noqa: ANN401
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == name]
    return member


@pytest.mark.logic
def test_member_window_starts_parity(run: Run) -> None:
    """C-14's `window_starts` is `tail="pin"`: the 1.x starts are the 2.x starts, for every recorded case."""
    member = _member("window_starts")
    assert (member.task, member.status) == ("signal.windows", "ported")
    for case in GOLDEN["window_starts"]:
        if case["duration_s"] <= 0:
            continue
        out = _call(run, _zeros(case["duration_s"], 1000.0), length_s=case["window_s"], hop_s=case["hop_s"])
        numpy.testing.assert_allclose(out.start_ns / NS, case["starts"], rtol=0, atol=1e-9)
        assert out.end_ns[-1] == round(case["duration_s"] * NS)


@pytest.mark.logic
def test_member_squim_plan_windows_parity(run: Run) -> None:
    """C-14's `squim_plan_windows` is the tiling `tail` rules: the 1.x windows are the 2.x windows, in each case."""
    member = _member("squim_plan_windows")
    assert (member.task, member.status) == ("signal.windows", "ported")
    assert member.former_defaults == {"short_tail": "'fold'"}
    for case in GOLDEN["plan_windows"]:
        out = _call(
            run,
            _zeros(case["duration_s"], 10.0),
            length_s=case["window_s"],
            tail=case["short_tail"],
            min_tail_s=case["min_window_s"],
        )
        assert _seconds(out) == [tuple(w) for w in case["windows"]]


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """Each ported member's params are values of the task's params, and `short_tail`'s 1.x default is the task's."""
    for name in ("window_starts", "squim_plan_windows"):
        given = {k: v for k, v in _member(name).params.items() if k != "align"}
        windows.WindowsParams.model_validate({"length_s": 1.0, **given})
    defaults = windows.WindowsParams(length_s=1.0)
    assert (defaults.tail, defaults.hop_s, defaults.min_tail_s) == ("pin", None, 0.0)
    assert _member("squim_plan_windows").former_defaults == {"short_tail": "'fold'"}


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.windows::", "signal.windows/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
