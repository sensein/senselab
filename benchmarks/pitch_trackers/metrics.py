"""Frame alignment, per-recording error counts, the reference time offset and speaker-bootstrap intervals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy

COUNTS = (
    "frames",
    "ref_voiced",
    "both_voiced",
    "gross",
    "fine",
    "fine_abs_cents",
    "false_voiced",
    "false_unvoiced",
    "octave",
    "exc_frames",
    "exc_both_voiced",
    "exc_gross",
    "exc_false_unvoiced",
)
"""Additive per-recording counts; every reported metric is a ratio of two of their sums."""

METRICS: dict[str, tuple[str, str]] = {
    "gpe": ("gross", "both_voiced"),
    "fpe_cents": ("fine_abs_cents", "fine"),
    "vde": ("voicing_errors", "frames"),
    "false_voiced": ("false_voiced", "frames"),
    "false_unvoiced": ("false_unvoiced", "frames"),
    "octave": ("octave", "both_voiced"),
    "exc_gpe": ("exc_gross", "exc_both_voiced"),
    "exc_false_unvoiced": ("exc_false_unvoiced", "exc_frames"),
}
"""Metric name to (numerator, denominator) count."""


@dataclass(frozen=True)
class Aligned:
    """A track resampled to reference frame times."""

    f0: numpy.ndarray
    voiced: numpy.ndarray
    confidence: numpy.ndarray


def align(
    times: numpy.ndarray, f0: numpy.ndarray, voiced: numpy.ndarray, conf: numpy.ndarray, at: numpy.ndarray
) -> Aligned:
    """Resample a track to times `at`.

    Voicing and confidence come from the nearest frame. f0 is interpolated in log frequency between the two frames
    around each time when both are voiced, and is the nearest frame's value otherwise. Times outside the track are
    unvoiced.
    """
    n = times.size
    if n == 0:
        zeros = numpy.zeros(at.size)
        return Aligned(zeros, zeros.astype(bool), numpy.full(at.size, numpy.nan))
    right = numpy.clip(numpy.searchsorted(times, at), 1, max(n - 1, 1))
    left = right - 1 if n > 1 else numpy.zeros_like(right)
    right = right if n > 1 else numpy.zeros_like(right)
    nearest = numpy.where(numpy.abs(at - times[left]) <= numpy.abs(times[right] - at), left, right)
    out_voiced = voiced[nearest].astype(bool)
    hop = numpy.median(numpy.diff(times)) if n > 1 else 0.0
    out_voiced &= (at >= times[0] - hop / 2) & (at <= times[-1] + hop / 2)
    out_f0 = f0[nearest].astype(numpy.float64)
    both = voiced[left] & voiced[right] & (f0[left] > 0) & (f0[right] > 0) & (right != left)
    span = numpy.where(right != left, times[right] - times[left], 1.0)
    w = numpy.clip((at - times[left]) / span, 0.0, 1.0)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        logf = (1 - w) * numpy.log(f0[left]) + w * numpy.log(f0[right])
    out_f0 = numpy.where(both, numpy.exp(logf), out_f0)
    return Aligned(out_f0, out_voiced, conf[nearest].astype(numpy.float64))


def excursion_mask(ref: numpy.ndarray, hop_s: float, ratio: float, window_s: float) -> numpy.ndarray:
    """Frames of voiced reference stretches whose f0 moves by more than `ratio` within `window_s`."""
    voiced = numpy.nan_to_num(ref) > 0
    mask = numpy.zeros(ref.size, dtype=bool)
    span = int(round(window_s / hop_s))
    for i in numpy.flatnonzero(voiced):
        end = i
        while end + 1 < ref.size and end + 1 <= i + span and voiced[end + 1]:
            end += 1
        seg = ref[i : end + 1]
        if seg.size > 1 and seg.max() / seg.min() > ratio:
            mask[i : end + 1] = True
    return mask


def counts(ref: numpy.ndarray, est: Aligned, exc: numpy.ndarray, settings: Mapping[str, Any]) -> dict[str, float]:
    """Error counts of one recording; NaN reference frames are left out."""
    m = settings["metrics"]
    keep = ~numpy.isnan(ref)
    ref_v = keep & (numpy.nan_to_num(ref) > 0)
    est_v = keep & est.voiced & (est.f0 > 0)
    both = ref_v & est_v
    with numpy.errstate(divide="ignore", invalid="ignore"):
        r = numpy.where(both, est.f0 / numpy.where(ref_v, ref, 1.0), 1.0)
    gross = both & (numpy.abs(r - 1) > m["gross_ratio"])
    fine = both & ~gross
    tol = m["octave_tolerance"]
    octave = both & ((numpy.abs(r / 2 - 1) <= tol) | (numpy.abs(r / 0.5 - 1) <= tol))
    fu = ref_v & ~est_v
    exc = exc & keep
    return {
        "frames": float(keep.sum()),
        "ref_voiced": float(ref_v.sum()),
        "both_voiced": float(both.sum()),
        "gross": float(gross.sum()),
        "fine": float(fine.sum()),
        "fine_abs_cents": float(numpy.abs(1200 * numpy.log2(r[fine])).sum()),
        "false_voiced": float((keep & ~ref_v & est_v).sum()),
        "false_unvoiced": float(fu.sum()),
        "octave": float(octave.sum()),
        "exc_frames": float((exc & ref_v).sum()),
        "exc_both_voiced": float((exc & both).sum()),
        "exc_gross": float((exc & gross).sum()),
        "exc_false_unvoiced": float((exc & fu).sum()),
    }


def ratio(totals: Mapping[str, numpy.ndarray], metric: str) -> numpy.ndarray:
    """Metric `metric` from summed counts (arrays broadcast over bootstrap replicates)."""
    num, den = METRICS[metric]
    top = totals["false_voiced"] + totals["false_unvoiced"] if num == "voicing_errors" else totals[num]
    with numpy.errstate(divide="ignore", invalid="ignore"):
        return numpy.where(totals[den] > 0, top / totals[den], numpy.nan)


def bootstrap(
    per_speaker: Mapping[str, Mapping[str, float]], strata: Mapping[str, str], settings: Mapping[str, Any]
) -> dict[str, tuple[float, float, float]]:
    """Each metric over the speakers' summed counts, with a percentile interval from resampling speakers.

    Speakers are resampled with replacement within each stratum (sex), so every replicate keeps the strata sizes.
    """
    m = settings["metrics"]
    rng = numpy.random.default_rng(int(m["bootstrap_seed"]))
    speakers = sorted(per_speaker)
    table = {k: numpy.array([per_speaker[s][k] for s in speakers]) for k in COUNTS}
    reps = int(m["bootstrap_reps"])
    picks = []
    for stratum in sorted(set(strata[s] for s in speakers)):
        idx = numpy.array([i for i, s in enumerate(speakers) if strata[s] == stratum])
        picks.append(idx[rng.integers(0, idx.size, size=(reps, idx.size))])
    draw = numpy.concatenate(picks, axis=1)
    point = {k: v.sum() for k, v in table.items()}
    boot = {k: v[draw].sum(axis=1) for k, v in table.items()}
    alpha = (1 - float(m["ci_level"])) / 2
    out: dict[str, tuple[float, float, float]] = {}
    for metric in METRICS:
        replicates = ratio(boot, metric)
        if numpy.isnan(replicates).all():
            out[metric] = (float(ratio(point, metric)), numpy.nan, numpy.nan)
            continue
        lo, hi = numpy.nanpercentile(replicates, [100 * alpha, 100 * (1 - alpha)])
        out[metric] = (float(ratio(point, metric)), float(lo), float(hi))
    return out


def best_offset(
    pairs: Sequence[tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]], settings: Mapping[str, Any]
) -> tuple[float, dict[float, float]]:
    """The shift of the reference times that best matches the laryngograph track, by median absolute cents.

    `pairs` holds (reference f0, nominal reference times, laryngograph track times, laryngograph track f0).
    """
    m = settings["metrics"]
    lo, hi = m["offset_search_s"]
    step = float(m["offset_step_s"])
    shifts = numpy.round(numpy.arange(lo, hi + step / 2, step), 6)
    score = {}
    for shift in shifts:
        cents = []
        for ref, at, times, f0 in pairs:
            est = align(times, f0, f0 > 0, numpy.full(f0.size, numpy.nan), at + shift)
            both = (numpy.nan_to_num(ref) > 0) & est.voiced
            cents.append(numpy.abs(1200 * numpy.log2(est.f0[both] / ref[both])))
        score[float(shift)] = float(numpy.median(numpy.concatenate(cents))) if cents else numpy.nan
    return min(score, key=lambda s: score[s]), score
