"""`signal.event_rhythm`: the intervals between the starts of events, and how steady they are."""

import math
from typing import Any

import numpy
import pytest
from senselab.signal.tasks import event_rhythm
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.signal_samples import Run
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

LOCK_RECORDS = packaged_lock_records("senselab")


def _spans(starts: list[float], ends: list[float] | None = None, labels: list[str] | None = None) -> Intervals:
    """Return spans starting at `starts` in seconds, each 0.5 s long unless `ends` gives their ends."""
    return Intervals(
        start_ns=numpy.array([round(s * NS_PER_S) for s in starts], dtype=numpy.int64),
        end_ns=numpy.array(
            [round(e * NS_PER_S) for e in (ends if ends is not None else [s + 0.5 for s in starts])], dtype=numpy.int64
        ),
        label=numpy.array(labels if labels is not None else ["event"] * len(starts), dtype=str),
        clock_id="clock:a",
        time_step_ns=1,
    )


def _columns(table: Intervals) -> dict[str, list[float]]:
    assert table.values is not None
    return {name: table.values[:, i].tolist() for i, name in enumerate(table.value_names)}


def _summary(run: Run, spans: Intervals, **params: Any) -> dict[str, float]:  # noqa: ANN401
    out = run(event_rhythm, params, spans=spans)["summary"]
    assert out.values is not None and len(out.start_ns) == 1
    return dict(zip(out.value_names, out.values[0].tolist(), strict=True))


@pytest.mark.logic
def test_intervals_are_between_starts_with_their_median_iqr_and_near_share(run: Run) -> None:
    """Starts 0, 1, 3, 6, 10 give intervals 1, 2, 3, 4: median 2.5, quartiles 1.75 and 3.25, IQR 1.5.

    Within 0.6 s of 2.5 are 2 and 3 only, so the near share is 1/2 and the flags are 0, 1, 1, 0.
    """
    out = run(event_rhythm, {"tolerance_s": 0.6, "observed_s": 20.0}, spans=_spans([0.0, 1.0, 3.0, 6.0, 10.0]))
    found = out["intervals"]
    assert out["summary"].values is not None
    summary = dict(zip(out["summary"].value_names, out["summary"].values[0].tolist(), strict=True))
    assert found.start_ns.tolist() == [0, 1_000_000_000, 3_000_000_000, 6_000_000_000]
    assert found.end_ns.tolist() == [1_000_000_000, 3_000_000_000, 6_000_000_000, 10_000_000_000]
    assert _columns(found) == {"interval_s": [1.0, 2.0, 3.0, 4.0], "near_median": [0.0, 1.0, 1.0, 0.0]}
    assert summary == pytest.approx(
        {"count": 5.0, "rate_per_min": 15.0, "interval_median_s": 2.5, "interval_iqr_s": 1.5, "near_median_share": 0.5}
    )


@pytest.mark.logic
def test_the_rate_uses_the_time_looked_at_not_the_first_to_last_event(run: Run) -> None:
    """Five events over 20 s looked at are 15 a minute, not 5 over the 10 s from first to last start."""
    spans = _spans([0.0, 1.0, 3.0, 6.0, 10.0])
    assert _summary(run, spans, tolerance_s=0.6, observed_s=20.0)["rate_per_min"] == 15.0
    without = _summary(run, spans, tolerance_s=0.6)
    assert without["count"] == 5.0 and math.isnan(without["rate_per_min"])


@pytest.mark.logic
def test_events_further_apart_than_the_time_looked_at_are_refused() -> None:
    """Starts 0 and 10 were not all seen in 9 s, and were in 10."""
    spans = _spans([10.0, 0.0])
    with pytest.raises(ContentFault, match="10 s apart"):
        event_rhythm.rhythm(spans, 0.1, 9.0)
    assert event_rhythm.rhythm(spans, 0.1, 10.0)[1].values is not None


@pytest.mark.logic
def test_fewer_than_two_events_have_no_interval_and_no_missing_value_is_zero(run: Run) -> None:
    """One event gives no interval: median, IQR and near share are missing, and the rate still uses `observed_s`."""
    out = run(event_rhythm, {"tolerance_s": 0.5, "observed_s": 10.0}, spans=_spans([2.0]))
    found, summary = out["intervals"], out["summary"]
    assert found.start_ns.tolist() == [] and found.value_names == ("interval_s", "near_median")
    assert summary.values is not None and summary.values.shape == (1, 5)
    got = dict(zip(summary.value_names, summary.values[0].tolist(), strict=True))
    assert got["count"] == 1.0 and got["rate_per_min"] == 6.0
    assert all(math.isnan(got[name]) for name in ("interval_median_s", "interval_iqr_s", "near_median_share"))


@pytest.mark.logic
def test_no_events_gives_a_count_of_zero_and_a_rate_of_zero_only_when_looked_at(run: Run) -> None:
    """With no events the count is 0; the rate is 0 over a looked-at stretch and missing without one."""
    assert _summary(run, _spans([]), tolerance_s=0.5, observed_s=10.0)["rate_per_min"] == 0.0
    assert math.isnan(_summary(run, _spans([]), tolerance_s=0.5)["rate_per_min"])
    assert _summary(run, _spans([]), tolerance_s=0.5)["count"] == 0.0


@pytest.mark.logic
def test_starts_are_put_in_time_order_and_span_lengths_are_not_used(run: Run) -> None:
    """Out-of-order spans with different lengths give the same intervals as in order, and the first label."""
    shuffled = _spans([6.0, 0.0, 3.0], ends=[9.0, 0.1, 3.2], labels=["late", "first", "middle"])
    out = run(event_rhythm, {"tolerance_s": 0.0}, spans=shuffled)
    assert _columns(out["intervals"])["interval_s"] == [3.0, 3.0]
    assert out["intervals"].label.tolist() == ["first", "middle"]
    assert _columns(out["intervals"])["near_median"] == [1.0, 1.0]


@pytest.mark.logic
def test_a_zero_tolerance_counts_only_intervals_equal_to_the_median(run: Run) -> None:
    """Intervals 1, 1, 3 have median 1; with tolerance 0 the near share is 2/3, not missing."""
    got = _summary(run, _spans([0.0, 1.0, 2.0, 5.0]), tolerance_s=0.0)
    assert got["interval_median_s"] == 1.0 and got["near_median_share"] == pytest.approx(2 / 3)


@pytest.mark.logic
def test_params_refuse_a_negative_tolerance_and_a_nonpositive_observed_time() -> None:
    """A tolerance is at least 0 and a looked-at time, when given, is over 0."""
    for bad in (
        {"tolerance_s": -0.1},
        {"tolerance_s": 0.1, "observed_s": 0.0},
        {"tolerance_s": 0.1, "observed_s": -1.0},
    ):
        with pytest.raises(ValueError):
            event_rhythm.EventRhythmParams.model_validate(bad)


@pytest.mark.logic
def test_two_events_at_the_same_time_give_a_zero_interval(run: Run) -> None:
    """Starts 0, 0, 2 give intervals 0 and 2, median 1, quartiles 0.5 and 1.5, IQR 1."""
    out = run(event_rhythm, {"tolerance_s": 0.5}, spans=_spans([0.0, 0.0, 2.0]))
    assert _columns(out["intervals"])["interval_s"] == [0.0, 2.0]
    assert out["summary"].values is not None
    got = dict(zip(out["summary"].value_names, out["summary"].values[0].tolist(), strict=True))
    assert got["interval_median_s"] == 1.0 and got["interval_iqr_s"] == 1.0 and got["near_median_share"] == 0.0


@pytest.mark.logic
def test_zero_spread_intervals_have_iqr_zero_and_all_near(run: Run) -> None:
    """Intervals 2, 2, 2 have median 2, IQR 0, and every interval near at tolerance 0."""
    got = _summary(run, _spans([0.0, 2.0, 4.0, 6.0]), tolerance_s=0.0)
    assert got["interval_median_s"] == 2.0 and got["interval_iqr_s"] == 0.0 and got["near_median_share"] == 1.0


@pytest.mark.logic
def test_point_events_at_the_first_and_last_instant(run: Run) -> None:
    """Point events at 0 and 10 give one interval of 10, and a summary over 0 to 10."""
    out = run(event_rhythm, {"tolerance_s": 0.0}, spans=_spans([0.0, 10.0], ends=[0.0, 10.0]))
    assert _columns(out["intervals"])["interval_s"] == [10.0]
    assert out["summary"].start_ns.tolist() == [0] and out["summary"].end_ns.tolist() == [10_000_000_000]


@pytest.mark.logic
def test_an_interval_exactly_at_the_tolerance_counts_as_near(run: Run) -> None:
    """Intervals 1, 3 have median 2; both are exactly 1 from it, so both are near at tolerance 1."""
    got = _summary(run, _spans([0.0, 1.0, 4.0]), tolerance_s=1.0)
    assert got["interval_median_s"] == 2.0 and got["near_median_share"] == 1.0


@pytest.mark.logic
def test_a_tolerance_equal_to_the_distance_in_decimal_seconds_counts(run: Run) -> None:
    """Intervals 0.1 and 0.2 have median 0.15; both are 0.05 from it, so both are near at tolerance 0.05."""
    got = _summary(run, _spans([0.0, 0.1, 0.3]), tolerance_s=0.05)
    assert got["interval_median_s"] == pytest.approx(0.15)
    assert got["near_median_share"] == 1.0


@pytest.mark.logic
def test_all_events_at_one_instant_have_zero_intervals(run: Run) -> None:
    """Three events at 1 s give intervals 0 and 0: median 0, IQR 0, all near at tolerance 0."""
    out = run(event_rhythm, {"tolerance_s": 0.0}, spans=_spans([1.0, 1.0, 1.0]))
    assert _columns(out["intervals"])["interval_s"] == [0.0, 0.0]
    assert out["summary"].values is not None
    got = dict(zip(out["summary"].value_names, out["summary"].values[0].tolist(), strict=True))
    assert got["interval_median_s"] == 0.0 and got["interval_iqr_s"] == 0.0 and got["near_median_share"] == 1.0


@pytest.mark.logic
def test_one_interval_has_that_median_zero_iqr_and_is_near(run: Run) -> None:
    """Two events 4 s apart give one interval: median 4, IQR 0, near share 1 at tolerance 0."""
    got = _summary(run, _spans([0.0, 4.0]), tolerance_s=0.0)
    assert got["interval_median_s"] == 4.0 and got["interval_iqr_s"] == 0.0 and got["near_median_share"] == 1.0


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("signal.event_rhythm::", "signal.event_rhythm/numpy::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract."""
    case()
