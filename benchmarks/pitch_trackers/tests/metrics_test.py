"""Tests of the benchmark's alignment, error counts, excursion mask, bootstrap and Praat range rules."""

import sys
from pathlib import Path

import numpy
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import metrics  # noqa: E402
import trackers  # noqa: E402

SETTINGS = yaml.safe_load((Path(__file__).resolve().parents[1] / "settings.yaml").read_text())


def _aligned(f0: list[float]) -> metrics.Aligned:
    values = numpy.array(f0, dtype=float)
    return metrics.Aligned(values, values > 0, numpy.full(values.size, numpy.nan))


@pytest.mark.logic
def test_align_interpolates_log_f0_between_voiced_frames_and_takes_voicing_from_the_nearest() -> None:
    """Two voiced neighbours interpolate in log f0; voicing is the nearest frame's; outside is unvoiced."""
    times = numpy.array([0.0, 0.01, 0.02, 0.03])
    f0 = numpy.array([100.0, 400.0, 0.0, 200.0])
    voiced = f0 > 0
    out = metrics.align(times, f0, voiced, numpy.zeros(4), numpy.array([0.005, 0.014, 0.016, 0.5]))
    assert out.f0[0] == pytest.approx(200.0)
    assert out.voiced.tolist() == [True, True, False, False]
    assert out.f0[1] == 400.0


@pytest.mark.logic
def test_counts_separate_gross_octave_fine_and_voicing_errors() -> None:
    """Each frame lands in exactly the counts its ratio and voicing say."""
    ref = numpy.array([100.0, 100.0, 100.0, 100.0, 0.0, 100.0, numpy.nan])
    est = _aligned([101.0, 200.0, 49.0, 0.0, 150.0, 130.0, 300.0])
    c = metrics.counts(ref, est, numpy.zeros(ref.size, dtype=bool), SETTINGS)
    assert c["frames"] == 6
    assert (c["both_voiced"], c["gross"], c["octave"], c["fine"]) == (4, 3, 2, 1)
    assert (c["false_voiced"], c["false_unvoiced"]) == (1, 1)
    assert c["fine_abs_cents"] == pytest.approx(1200 * numpy.log2(1.01))


@pytest.mark.logic
def test_excursion_mask_flags_a_fast_move_over_the_ratio_and_not_a_slow_or_small_one() -> None:
    """Only a voiced move above the ratio inside the window is an excursion."""
    hop, m = 0.01, SETTINGS["metrics"]
    fast = numpy.array([100.0] * 5 + [150.0] * 5)
    small = numpy.array([100.0] * 5 + [130.0] * 5)
    slow = numpy.geomspace(100.0, 150.0, 60)
    gap = numpy.array([100.0] * 5 + [0.0] + [150.0] * 5)
    assert metrics.excursion_mask(fast, hop, m["excursion_ratio"], m["excursion_window_s"]).any()
    for ref in (small, slow, gap):
        assert not metrics.excursion_mask(ref, hop, m["excursion_ratio"], m["excursion_window_s"]).any()


@pytest.mark.logic
def test_bootstrap_of_identical_speakers_has_a_point_interval() -> None:
    """Resampling identical speakers cannot move the estimate."""
    one = metrics.counts(numpy.array([100.0, 100.0]), _aligned([100.0, 200.0]), numpy.zeros(2, dtype=bool), SETTINGS)
    per_speaker = {s: one for s in ("F1", "F2", "M1")}
    out = metrics.bootstrap(per_speaker, {"F1": "F", "F2": "F", "M1": "M"}, SETTINGS)
    assert out["gpe"] == pytest.approx((0.5, 0.5, 0.5))


@pytest.mark.logic
def test_widened_range_contains_the_narrowed_range_and_both_fall_back_together() -> None:
    """2.x widening contains 1.x narrowing and the extremes, and falls back with it."""
    narrow, search = SETTINGS["praat"]["narrow"], SETTINGS["search"]
    voiced = numpy.concatenate([numpy.full(200, 120.0), [62.0, 330.0]])
    low, high, fell_back = trackers.narrowed_range(voiced, narrow, search["floor_hz"], search["ceiling_hz"])
    wide_low, wide_high = trackers.widened_range(voiced, SETTINGS, (62.0, 330.0))
    assert not fell_back
    assert wide_low <= min(low, 62.0) and wide_high >= max(high, 330.0)
    pinned = numpy.full(100, 60.0)
    assert trackers.narrowed_range(pinned, narrow, search["floor_hz"], search["ceiling_hz"])[2]
    assert trackers.widened_range(pinned, SETTINGS, (59.0, 61.0)) == (search["floor_hz"], search["ceiling_hz"])
