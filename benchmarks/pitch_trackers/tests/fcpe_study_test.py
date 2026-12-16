"""Tests of the FCPE study's range rule and change statistics."""

import sys
from pathlib import Path

import numpy
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fcpe_study  # noqa: E402


@pytest.mark.logic
def test_fcpe_range_is_the_voiced_percentiles_widened_by_the_margin_and_clipped_to_the_search() -> None:
    """Only frames above the threshold count; the margin divides p1 and multiplies p99; the search range clips."""
    f0 = numpy.concatenate([numpy.full(100, 200.0), [700.0, 20.0]])
    conf = numpy.concatenate([numpy.full(100, 0.9), [0.9, 0.001]])
    floor, ceiling, source = fcpe_study._range("fcpe_m1.2", None, {"f0": f0, "confidence": conf}, 0.006)
    assert source == "fcpe"
    assert floor == pytest.approx(200.0 / 1.2)
    assert ceiling == pytest.approx(min(600.0, numpy.percentile(f0[:101], 99) * 1.2))


@pytest.mark.logic
def test_change_counts_recordings_over_the_ratio_and_skips_undefined_values() -> None:
    """Relative change is against the 1.x value; NaN or zero baselines are left out and counted."""
    base = {"a": {"m": 1.0}, "b": {"m": 2.0}, "c": {"m": float("nan")}, "d": {"m": 0.0}}
    other = {"a": {"m": 1.05}, "b": {"m": 3.0}, "c": {"m": 1.0}, "d": {"m": 1.0}}
    out = fcpe_study._change(base, other, "m")
    assert (out["n"], out["over_ratio"], out["nan_in_base"]) == (2, 1, 1)
    assert out["median_rel"] == pytest.approx(0.275)
