"""Stretches of a recording, silenced or bleeped: the params and the work that the masking tasks share."""

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, Literal, Self

import numpy
from pydantic import Field, model_validator
from senselab_core.kernel.declare import TaskParams
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series

Fill = Literal["silence", "bleep"]
LABEL_SEPARATOR = "+"
"""Joins the labels of spans whose masks merged."""


class FillParams(TaskParams):
    """How far every mask reaches, and what it writes."""

    pad_s: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Seconds each mask grows by on both sides; masks that then overlap or touch are one.",
        examples=[0.1],
        json_schema_extra={"contract_probe": 0.005},
    )
    fill: Fill = Field(
        description="`silence` writes zeros; `bleep` writes a sine at `bleep_hz` scaled to the peak of the samples it "
        "replaces.",
        examples=["silence"],
        json_schema_extra={"contract_probe": "silence"},
    )
    bleep_hz: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="The bleep's frequency in Hz, given with `fill` `bleep` and only then.",
        examples=[1000.0],
    )

    @model_validator(mode="after")
    def _a_bleep_has_its_frequency(self) -> Self:
        if (self.fill == "bleep") != (self.bleep_hz is not None):
            raise ValueError("bleep_hz is given with fill 'bleep' and only then")
        return self


def _floor_samples(ns: int, rate: float) -> int:
    return math.floor(Fraction(ns) * Fraction(rate) / NS_PER_S)


def _ceil_samples(ns: int, rate: float) -> int:
    return math.ceil(Fraction(ns) * Fraction(rate) / NS_PER_S)


def _ceil_ns(frame: int, rate: float) -> int:
    return math.ceil(Fraction(frame) * NS_PER_S / Fraction(rate))


def _joined(labels: list[str], more: Sequence[str]) -> list[str]:
    return [*labels, *(x for x in dict.fromkeys(more) if x not in labels)]


def _merged(rows: Sequence[tuple[int, int, str]], pad_ns: int) -> list[tuple[int, int, list[str]]]:
    """Return `rows` padded by `pad_ns`, joined where one starts at or before the reach so far, labels deduplicated."""
    joined: list[tuple[int, int, list[str]]] = []
    for low, high, label in sorted(((a - pad_ns, b + pad_ns, label) for a, b, label in rows), key=lambda r: r[0]):
        labels = label.split(LABEL_SEPARATOR)
        if joined and low <= joined[-1][1]:
            before = joined[-1]
            joined[-1] = (before[0], max(before[1], high), _joined(before[2], labels))
        else:
            joined.append((low, high, _joined([], labels)))
    return joined


def _ranges(rows: Sequence[tuple[int, int, list[str]]], rate: float, frames: int) -> list[tuple[int, int, list[str]]]:
    """Return `rows` as sample ranges `[first, stop)` clamped to the recording, those that share a sample joined."""
    ranges: list[tuple[int, int, list[str]]] = []
    for low, high, labels in rows:
        first, stop = max(0, _floor_samples(low, rate)), min(frames, _ceil_samples(high, rate))
        if ranges and first < ranges[-1][1]:
            before = ranges[-1]
            ranges[-1] = (before[0], max(before[1], stop), _joined(before[2], labels))
        else:
            ranges.append((first, stop, labels))
    return ranges


def _bleep(peak: float, frames: int, hz: float, rate: float) -> numpy.ndarray:
    t = numpy.arange(frames, dtype=numpy.float32) / rate
    return (peak * numpy.sin(2.0 * numpy.pi * hz * t)).astype(numpy.float32)


def filled(audio: Audio, rows: Sequence[tuple[int, int, str]], widen_ns: int, params: FillParams) -> dict[str, Any]:
    """Return `audio` with `rows`, each a start and end in ns and a label, masked, and where: `audio` and `masked`.

    Raises:
        ContentFault: a bleep's frequency is not under half the sampling rate.
    """
    rate = audio.sampling_rate
    if params.fill == "bleep" and params.bleep_hz is not None and params.bleep_hz * 2 >= rate:
        raise ContentFault(
            f"a bleep at {params.bleep_hz} Hz aliases at a sampling rate of {rate} Hz: it must be under half"
        )
    source = series.samples_of(audio).astype(numpy.float32, copy=False)
    frames = source.shape[1]
    ranges = _ranges(_merged(rows, widen_ns), rate, frames)
    x = numpy.array(source, dtype=numpy.float32, copy=True)
    for first, stop, _ in ranges:
        peak = float(numpy.abs(source[:, first:stop]).max())
        x[:, first:stop] = 0.0 if params.fill == "silence" else _bleep(peak, stop - first, params.bleep_hz or 0.0, rate)
    masked = Intervals(
        start_ns=numpy.array([series.ns_at(f, rate) for f, _, _ in ranges], dtype=numpy.int64),
        end_ns=numpy.array([_ceil_ns(s, rate) for _, s, _ in ranges], dtype=numpy.int64),
        label=numpy.array([LABEL_SEPARATOR.join(labels) for _, _, labels in ranges], dtype=str),
        clock_id=series.clock_of(audio),
        time_step_ns=series.step_ns(rate),
    )
    return {"audio": series.like_series(audio, audio.channels, rate, x), "masked": masked}
