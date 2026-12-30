"""The forms the signal tasks' contract inputs take, each made of any value of the port's type (`input_forms`)."""

import math
from collections.abc import Sequence
from typing import Any

import numpy
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.results import EmbeddingRows, Intervals
from senselab_core.kernel.signals import ChannelInfo, IrregularGroup, Recording, RegularGroup

from senselab.signal.tasks import impute, qc, regularize, series

LINEAR_BINS = 513  # invariant: `n_fft // 2 + 1` for `n_fft` 1024, above the default `n_mels` of 128
"""The bins of the linear spectrogram the contract input of `signal.mel_filter_bank` takes."""

NOISE_SHARE = 0.25  # invariant: a level below every planted run's, so no noise sample joins one
"""The share of the range's top the noise peaks at."""
FLAT_SHARE = 0.5  # invariant: between the noise and the clip, so its edges are steps and it is no clip
"""The share of the range's top a flatline holds."""


def faulted(group: RegularGroup) -> RegularGroup:
    """Return the first channel of `group` as the first `qc.SETTINGS` type with ClipDaT, holding one fault of each kind.

    Its samples are scaled to peak at `NOISE_SHARE` of the type's range. From a quarter of the way in, three runs follow
    one another, each as long as the type's discontinuity window and at least its minimum gap and flatline: the range's
    top (a clip), `FLAT_SHARE` of it (a flatline) and zero (a gap). The edges between runs are discontinuities.

    Raises:
        ValueError: the group is too short for the three runs.
    """
    kind, settings = next((t, s) for t, s in qc.SETTINGS.items() if "clip" in s)
    rate, top = group.sampling_rate, float(settings["range"][1])
    longest = max(float(settings[k]) for k in ("discontinuity_window_s", "gap_min_s", "flatline_min_s"))
    run = math.ceil(series.samples_in(longest, rate))
    x = series.samples_of(group)[0].astype(numpy.float64)
    x *= NOISE_SHARE * top / max(float(numpy.abs(x).max()), float(numpy.finfo(numpy.float32).tiny))
    first = x.size // 4
    levels = (top, FLAT_SHARE * top, 0.0)
    if first + len(levels) * run > x.size:
        raise ValueError(f"{x.size} samples hold no {len(levels)} runs of {run} from a quarter of the way in")
    for i, level in enumerate(levels):
        x[first + i * run : first + (i + 1) * run] = level
    channel = ChannelInfo(name=group.channels[0].name, type=kind, units=settings["units"])
    return RegularGroup(channels=(channel,), sampling_rate=rate, data=x[None, :].astype(numpy.float32))


def linear_spectrogram(turns: Intervals) -> Intervals:
    """Return the rows of `turns` as a linear spectrogram: one `ch0.bin<k>` column per bin, holding its first value.

    Raises:
        ValueError: `turns` has no column.
    """
    if turns.values is None:
        raise ValueError("the rows have no column to make bins of")
    return turns.model_copy(
        update={
            "value_names": tuple(f"ch0.bin{k}" for k in range(LINEAR_BINS)),
            "value_units": ("FS^2",) * LINEAR_BINS,
            "values": numpy.repeat(turns.values[:, :1], LINEAR_BINS, axis=1),
        }
    )


def short_gaps(turns: Intervals) -> Intervals:
    """Return a gap from the middle of each of `turns`, half the longest the contract params of impute fill."""
    middles = (turns.start_ns + turns.end_ns) // 2
    length = series.seconds_ns(impute.ImputeParams.contract_sample("max_gap_s")) // 2
    return Intervals(
        start_ns=middles,
        end_ns=middles + length,
        label=turns.label,
        clock_id=turns.clock_id,
        time_step_ns=turns.time_step_ns,
    )


def last_absent(elements: Sequence[Any]) -> list[Any]:
    """Return `elements` with an absence in place of the last one."""
    return [*elements[:-1], Absent(cause_class="content", cause="not-measured")]


def five_rows(elements: Sequence[Any]) -> list[Any]:
    """Return five rows that vary in four directions and one without an embedding, and an absence."""
    first = elements[0].vectors[0]
    steps = numpy.diag(numpy.arange(1.0, 6.0))
    vectors = numpy.tile(first, (6, 1))
    vectors[:5, :5] += steps.astype(vectors.dtype)
    vectors[5] = numpy.nan
    rows = EmbeddingRows(vectors=vectors, missing=(None,) * 5 + ("too-short",), space=elements[0].space)
    return last_absent([rows, None])


def with_gap(recording: Recording) -> Recording:
    """Return `recording` with each group's samples from its middle on delayed by the contract params' `max_gap_s`.

    Raises:
        TypeError: a group is not irregular.
    """
    delay = series.seconds_ns(regularize.RegularizeParams.contract_sample("max_gap_s"))
    groups: dict[str, Any] = {}
    for name, group in recording.groups.items():
        if not isinstance(group, IrregularGroup):
            raise TypeError(f"group {name!r} is {type(group).__name__}, not an IrregularGroup")
        times = group.timestamps_ns.copy()
        times[times.size // 2 :] += delay
        groups[name] = IrregularGroup(channels=group.channels, timestamps_ns=times, data=group.data)
    return type(recording)(groups=groups, anchor=recording.anchor)
