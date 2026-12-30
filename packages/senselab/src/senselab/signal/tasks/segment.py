"""`signal.segment`: pause-aware pieces of a series, as intervals on its clock.

The backend `numpy` and its worker (`load`, `handle`) are this module; `segments_of` is the cut plan on samples.
"""

import math
from bisect import bisect_right
from collections.abc import Mapping
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import RegularSeries
from senselab_worker.faults import ContentFault
from senselab_worker.notes import validation

from senselab.signal.tasks import series
from senselab.signal.tasks.envelope import envelope

WORKER_MODULE = "senselab.signal.tasks.segment"
FORCED_CUTS = "forced_cuts"
"""The note count of cuts at the quietest point where no pause fit in the longest piece."""


class SegmentParams(TaskParams):
    """Params of `signal.segment`: the `max_s` longest piece and how a pause is found."""

    max_s: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="The longest piece, in seconds; no piece is longer than this.",
        examples=[30.0],
        json_schema_extra={"contract_probe": 1.0},
    )
    threshold: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="A pause is a run of the RMS level below this, in the series' units.",
        examples=[0.01],
        json_schema_extra={"contract_probe": 0.1},
    )
    min_pause_s: float = Field(
        default=0.2,
        gt=0,
        allow_inf_nan=False,
        description="The shortest run below `threshold` that counts as a pause, in seconds.",
        examples=[0.2],
    )
    frame_s: float = Field(
        default=0.02,
        gt=0,
        allow_inf_nan=False,
        description="The window of the RMS level that a pause is read from, in seconds.",
        examples=[0.02],
    )


@task(
    name="signal.segment",
    version="1",
    kind="transform",
    other_counts={
        FORCED_CUTS: "cuts at the quietest point in a stretch without a pause that fits, where no pause fit in the "
        "longest piece"
    },
)
class Segment:
    """Pieces of a regular series of at most `max_s`, cut at pauses, as intervals on its clock.

    A pause is a run of at least `min_pause_s` whose RMS level, over `frame_s`, is below `threshold` in every
    channel. From each cut the last pause that fits in `max_s` is taken, and the cut is the middle sample of that
    pause, so as few pieces as the longest piece allows are made. Where no pause fits, the cut is the quietest
    sample in the second half of the longest piece, counting such cuts in `forced_cuts` under
    `senselab:validation`. The pieces cover the whole series without gap or overlap, in order. `signal.crop` cuts
    them, and `signal.place` puts results of the pieces back on the series' clock. A series no longer than `max_s`
    is one piece. Times are integer nanoseconds from the first sample, a piece ending at the sample after its last.
    """

    inputs = {"series": RegularSeries}
    outputs = {"segments": Intervals}
    Params = SegmentParams


@series.host_backend("signal.segment", WORKER_MODULE, requirements=("numpy", "scipy"), version="1")
class Numpy:
    """The pause-aware cut plan in numpy."""


def segments_of(samples: numpy.ndarray, rate: float, params: SegmentParams) -> tuple[list[int], list[int], int]:
    """Return the first sample, the sample after the last, and the forced-cut count of each piece of `samples`.

    `samples` is `(channels, samples)`; the level is the RMS envelope of `frame_s`, the largest over channels, so
    a pause needs every channel below `threshold`.

    Raises:
        ContentFault: if `samples` has no samples, or `max_s` is shorter than one sample at `rate`.
    """
    if samples.shape[1] == 0:
        raise ContentFault("a series without samples has no segments")
    _max_samples(params, rate)
    level = envelope(samples.astype(numpy.float64), rate, "rms", params.frame_s, "linear").max(axis=0)
    return _cut(level, rate, params)


def _max_samples(params: SegmentParams, rate: float) -> int:
    """Return the largest piece in samples, refusing a `max_s` shorter than one sample at `rate`.

    Raises:
        ContentFault: if `max_s` holds no whole sample.
    """
    count = math.floor(series.samples_in(params.max_s, rate))
    if count < 1:
        raise ContentFault(
            f"max_s {params.max_s} s is shorter than one sample at {rate} Hz ({1 / rate:g} s); "
            "give a max_s of at least one sample"
        )
    return count


def _pauses(level: numpy.ndarray, rate: float, params: SegmentParams) -> list[int]:
    """Return the middle sample of each pause in `level`: a run below `threshold` spanning at least `min_pause_s`.

    A level sample covers a window of `frame_s`, centred on the sample; a pause spans the samples the run's
    windows cover, clipped to the recording.
    """
    firsts, stops = series.true_runs(level < params.threshold)
    width = max(1, round(params.frame_s * rate))
    left, right = width // 2, width - 1 - width // 2
    need = math.ceil(series.samples_in(params.min_pause_s, rate))
    out: list[int] = []
    for a, b in zip(firsts, stops, strict=True):
        start, stop = max(0, int(a) - left), min(level.shape[0], int(b) + right)
        if stop - start >= need:
            out.append((start + stop) // 2)
    return out


def _forced_cut(level: numpy.ndarray, prev: int, max_samples: int) -> int:
    """Return the quietest sample in the second half of a piece of `max_samples` starting at `prev`.

    Of equally quiet samples the one nearest the middle of the half is taken. A non-finite sample is not quiet.
    """
    lo = prev + max(1, max_samples // 2)
    hi = min(prev + max_samples, level.shape[0] - 1)
    if hi <= lo:
        return lo
    window = level[lo : hi + 1]
    finite = numpy.isfinite(window)
    if not finite.any():
        return int((lo + hi) // 2)
    tied = numpy.flatnonzero(finite & (window == window[finite].min()))
    return int(lo + tied[numpy.argmin(numpy.abs(lo + tied - (lo + hi) / 2))])


def _cut(level: numpy.ndarray, rate: float, params: SegmentParams) -> tuple[list[int], list[int], int]:
    """Return the pieces of `level` at `rate` Hz, each of at most `max_s`, and how many cuts were forced.

    Raises:
        ContentFault: if `max_s` is shorter than one sample at `rate`.
    """
    frames = level.shape[0]
    max_samples = _max_samples(params, rate)
    if frames <= max_samples:
        return [0], [frames], 0
    pauses = _pauses(level, rate, params)
    cuts: list[int] = []
    forced = 0
    prev = 0
    while frames - prev > max_samples:
        at = bisect_right(pauses, prev + max_samples)
        if at and pauses[at - 1] > prev:
            prev = pauses[at - 1]
        else:
            prev = _forced_cut(level, prev, max_samples)
            forced += 1
        cuts.append(prev)
    return [0, *cuts], [*cuts, frames], forced


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _plan(source: Any, params: SegmentParams) -> tuple[list[int], list[int], int]:  # noqa: ANN401 - a regular series
    """Return the pieces of `source`, reading its samples once."""
    return segments_of(series.samples_of(source), source.sampling_rate, params)


def _work(inputs: Mapping[str, Any], params: SegmentParams) -> dict[str, Any]:
    source = series.series_of(inputs["series"])
    firsts, stops, _forced = _plan(source, params)
    return {"segments": series.intervals_of(source, firsts, stops)}


def _notes(inputs: Mapping[str, Any], params: SegmentParams) -> list[dict[str, Any]]:
    """Return the note counting the item's forced cuts, under `senselab:validation`."""
    return [validation("signal.segment", {FORCED_CUTS: _plan(series.series_of(inputs["series"]), params)[2]})]


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"segments": <wire form>}}` per item, with its note, or its error."""
    return series.run_items(items, params, SegmentParams, _work, _notes)
