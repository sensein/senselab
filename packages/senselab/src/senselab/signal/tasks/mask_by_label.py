"""`signal.mask_by_label`: a series as one channel per label, each the series under a mask of the label's spans.

The backend `numpy` and its worker (`load`, `handle`) are this module; `gain` is the mask on samples and the default
ramp is in `data/mask.yaml`.
"""

from collections.abc import Mapping
from fractions import Fraction
from importlib import resources
from typing import Any

import numpy
from pydantic import Field, model_validator
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import RegularSeries
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault, UnsupportedInput
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.mask_by_label"
_SETTINGS_FILE = "signal/data/mask.yaml"
SETTINGS: dict[str, Any] = load_yaml(resources.files("senselab").joinpath(_SETTINGS_FILE), "mask.yaml")


class MaskByLabelParams(TaskParams):
    """Params of `signal.mask_by_label`: which labels get a channel, and the `ramp_s` of each mask's edges."""

    labels: tuple[str, ...] | None = Field(
        default=None,
        min_length=1,
        description="The labels to give a channel, in channel order; None takes every label, or `top_k` of them, by "
        "first span.",
        examples=[["SPEAKER_00", "SPEAKER_01"]],
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        description="Keep only the labels whose spans last longest in all, this many; None keeps every label.",
        examples=[2],
    )
    ramp_s: float = Field(
        default=SETTINGS["ramp_s"],
        ge=0,
        allow_inf_nan=False,
        description="Seconds over which a mask rises before a span and falls after it.",
        examples=[0.05],
    )

    @model_validator(mode="after")
    def _labels_choose_the_channels(self) -> "MaskByLabelParams":
        if self.labels is not None and len(set(self.labels)) != len(self.labels):
            raise ValueError(f"labels name a channel each, got {list(self.labels)}")
        if self.labels is not None and self.top_k is not None:
            raise ValueError("give labels or top_k, not both")
        return self


@task(
    name="signal.mask_by_label",
    version="1",
    kind="transform",
    like={"masked": "series"},
    constraints=(InputsAgree(ports=("series", "spans"), property="clock_id"),),
    data_sources=(_SETTINGS_FILE,),
)
class MaskByLabel:
    """Give each label of `spans` a channel of a one-channel series: the series inside its spans, silence outside.

    With speaker turns, as `audio.diarize` gives them, each speaker has a channel. A channel is named by its label
    and is the series times a gain of 1 inside the label's spans, with a raised-cosine ramp of `ramp_s` outside each
    edge. Where labels overlap the series is in each of their channels: a mask separates no sources. The result keeps
    the series' rate, length, clock and class; a class that cannot hold that many channels is refused. The whole
    series is held in memory, once for each channel and more while masking, so memory grows with its length.
    """

    inputs = {"series": RegularSeries, "spans": Intervals}
    outputs = {"masked": RegularSeries}
    Params = MaskByLabelParams


@series.host_backend("signal.mask_by_label", WORKER_MODULE, requirements=("numpy",), data_sources=(_SETTINGS_FILE,))
class Numpy:
    """The masks in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def choose_labels(spans: Intervals, labels: tuple[str, ...] | None, top_k: int | None) -> tuple[str, ...]:
    """Return `labels`, or those of `spans` in order of their first span, only the `top_k` of the longest in all.

    Raises:
        ContentFault: a given label has no span, or there is no span.
    """
    found, of = numpy.unique(spans.label.astype(str), return_inverse=True)
    if labels is not None:
        missing = sorted(set(labels) - set(found.tolist()))
        if missing:
            raise ContentFault(f"labels {missing} have no span; the spans are of {found.tolist()}")
        return labels
    if not found.size:
        raise ContentFault("there is no labelled span to mask by")
    lasting = numpy.zeros(found.size, dtype=numpy.int64)
    numpy.add.at(lasting, of, spans.end_ns - spans.start_ns)
    first = numpy.full(found.size, numpy.iinfo(numpy.int64).max)
    numpy.minimum.at(first, of, spans.start_ns)
    kept = numpy.lexsort((first, -lasting))[:top_k]
    return tuple(found[kept[numpy.argsort(first[kept], kind="stable")]].tolist())


def gain(starts: numpy.ndarray, stops: numpy.ndarray, frames: int, ramp: int) -> numpy.ndarray:
    """Return the float32 gain of `frames` samples: 1 in each `[starts[i], stops[i])`, ramps of `ramp` samples outside.

    Where ramps meet, a sample takes the larger gain. A span outside `[0, frames)` adds nothing.
    """
    out = numpy.zeros(frames, dtype=numpy.float32)
    rise = (0.5 - 0.5 * numpy.cos(numpy.pi * numpy.arange(1, ramp + 1) / (ramp + 1))).astype(numpy.float32)
    for first, stop in zip(numpy.maximum(starts, 0).tolist(), numpy.minimum(stops, frames).tolist(), strict=True):
        if first >= stop:
            continue
        out[first:stop] = 1.0
        before = out[max(0, first - ramp) : first]
        numpy.maximum(before, rise[ramp - before.size :], out=before)
        after = out[stop : stop + ramp]
        numpy.maximum(after, rise[::-1][: after.size], out=after)
    return out


def _frames_at(times_ns: numpy.ndarray, rate: float) -> numpy.ndarray:
    """Return the sample nearest to each of `times_ns` at `rate` Hz."""
    per_ns = Fraction(rate) / NS_PER_S
    return numpy.array([round(t * per_ns) for t in times_ns.tolist()], dtype=numpy.int64)


def _work(inputs: Mapping[str, Any], params: MaskByLabelParams) -> dict[str, Any]:
    source, spans = (series.series_of(inputs[port]) for port in ("series", "spans"))
    samples = series.samples_of(source)
    if samples.shape[0] != 1:
        raise UnsupportedInput(
            f"one channel is masked, the series has {samples.shape[0]}; make one with signal.channels"
        )
    chosen = choose_labels(spans, params.labels, params.top_k)
    rate, labels = source.sampling_rate, spans.label.astype(str)
    starts, stops = _frames_at(spans.start_ns, rate), _frames_at(spans.end_ns, rate)
    ramp = round(series.samples_in(params.ramp_s, rate))
    masked = numpy.empty((len(chosen), samples.shape[1]), dtype=numpy.float32)
    for row, label in zip(masked, chosen, strict=True):
        of = labels == label
        numpy.multiply(samples[0], gain(starts[of], stops[of], row.size, ramp), out=row, casting="same_kind")
    channels = tuple(source.channels[0].model_copy(update={"name": label}) for label in chosen)
    try:
        return {"masked": series.like_series(source, channels, rate, masked)}
    except ContentFault as exc:
        kind = type(source).__name__.lower()
        raise UnsupportedInput(f"{kind} cannot hold a channel for each of {len(chosen)} labels: {exc}") from exc


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"masked": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, MaskByLabelParams, _work)
