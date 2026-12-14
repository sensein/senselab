"""`signal.crop`: one element of a regular series per interval, each the samples in its span.

The backend `numpy` and its worker (`load`, `handle`) are this module; `crop_series` is the crop on a series.
"""

from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from pydantic import Field
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import RegularSeries
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.crop"


class CropParams(TaskParams):
    """Params of `signal.crop`: `pad_s`, the seconds each span is widened by on both sides."""

    pad_s: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description="Seconds added before and after each span.",
        examples=[0.1],
    )


@task(name="signal.crop", version="1", kind="transform", like={"clips": "series"})
class Crop:
    """Cut a regularly sampled series at `spans`: one element per interval, in interval order, of the series' class.

    An element holds the samples in `[start, end)` (those at or after `start` and before `end`), widened by `pad_s`
    on each side and stopped at the series' ends. It is identified by its samples and is on its own clock, whose
    zero is its first sample; its absolute start, if the series' is known, is the series' plus the widened start.
    A span that starts before the series, ends after it or holds no sample is refused; so are spans on another
    clock than the series'.
    """

    inputs = {"series": RegularSeries, "spans": Intervals}
    outputs = {"clips": list[RegularSeries]}
    Params = CropParams


@series.host_backend("signal.crop", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The crop in numpy."""


def crop_series(source: Any, spans: Intervals, pad_s: float) -> list[Any]:  # noqa: ANN401
    """Return the elements of `source`, one per interval of `spans`, each of `source`'s class.

    Raises:
        ContentFault: spans are on another clock than `source`'s, or a span starts before `source`, ends after it
            or leaves no sample.
    """
    clocks = series.clocks_of(source)
    if clocks and spans.clock_id not in clocks:
        raise ContentFault(f"spans are on clock {spans.clock_id!r}, the series on {sorted(clocks)}")
    duration_ns = Fraction(source.frames) * NS_PER_S / Fraction(source.sampling_rate)
    pad_ns = round(Fraction(pad_s) * NS_PER_S)
    clips = []
    for i, (start, end) in enumerate(zip(spans.start_ns.tolist(), spans.end_ns.tolist(), strict=True)):
        if start < 0:
            raise ContentFault(f"span {i} starts before the series, at {start} ns")
        if end > duration_ns:
            raise ContentFault(f"span {i} ends after the series, at {end} ns of {float(duration_ns)}")
        first = max(0, start - pad_ns)
        samples = series.samples_of(source, first, end + pad_ns)
        if samples.shape[1] == 0:
            raise ContentFault(f"span {i}, [{start}, {end}) ns, holds no samples at {source.sampling_rate} Hz")
        clips.append(series.like_series(source, source.channels, source.sampling_rate, samples, shift_ns=first))
    return clips


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: CropParams) -> dict[str, Any]:
    source = series.series_of(inputs["series"])
    spans = series.series_of(inputs["spans"])
    return {"clips": crop_series(source, spans, params.pad_s)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"clips": [<wire form>, ...]}}` per item, or its error."""
    return series.run_items(items, params, CropParams, _work)
