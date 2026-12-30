"""`signal.crop`: one element of a regular series per interval, each the samples in its span.

The backend `numpy` and its worker (`load`, `handle`) are this module; `crop_series` is the crop on a series.
"""

from collections.abc import Mapping
from fractions import Fraction
from typing import Any

import numpy
from pydantic import Field
from senselab_core.kernel.declare import InputsAgree, TaskParams, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Sequenced, SourceReader
from senselab_worker.faults import ContentFault
from senselab_worker.units import NS_PER_S, frame_at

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


@task(
    name="signal.crop",
    version="4",
    kind="transform",
    like={"clips": "series"},
    source_keyed=("series",),
    constraints=(InputsAgree(ports=("series", "spans"), property="clock_id"),),
)
class Crop:
    """Cut a series or a video at `spans`: one element per interval, in interval order, of the input's class.

    An element holds the samples or frames in `[start, end)` (those at or after `start` and before `end`), widened by
    `pad_s` on each side and stopped at the input's ends. It is identified by its samples or frames and is on its own
    clock, whose zero is its first sample or frame; its absolute start, if the input's is known, is the input's plus
    that instant. `extents` are the intervals cut, from the first sample's or frame's instant to the one after the
    last; `signal.place` takes them to put results of the elements back on the input's clock. A span that starts
    before the input or ends after it is refused, and so is a span on another clock than the input's. A span that holds
    no sample is refused; one that holds no frame of a video has an `Absent` clip (`no-frames`) and its own extent.

    A video is cut by the `pyav` backend, and nothing is written: a clip is its source file with a span on the
    source's clock, and a clip of a clip is a span of the same source. A clip's identity is the root of its source's
    frames in the span, so clips of equal frames cut from two containers, or at two spans, are one value; its audio
    is not in it, and a task that reads the span's audio keys the span as well (`TaskSpec.span_keyed`). A clip cut
    again is of its own source, whatever clip of equal frames was cut before (`TaskSpec.source_keyed`).
    """

    inputs = {"series": Sequenced, "spans": Intervals}
    outputs = {"clips": list[Sequenced], "extents": Intervals}
    Params = CropParams


@series.host_backend("signal.crop", WORKER_MODULE, requirements=("numpy",), version="3")
class Numpy:
    """The crop in numpy."""


def _instant_ns(frame: int, rate: Fraction) -> int:
    """Return the instant of sample `frame` in integer ns, rounded half to even."""
    return round(Fraction(frame) * NS_PER_S / rate)


def check_inside(i: int, start_ns: int, end_ns: int, duration_ns: Fraction) -> None:
    """Check that span `i`, `[start_ns, end_ns)`, lies inside a series of `duration_ns`.

    Raises:
        ContentFault: it starts before the series or ends after it.
    """
    if start_ns < 0:
        raise ContentFault(f"span {i} starts before the series, at {start_ns} ns")
    if end_ns > duration_ns:
        raise ContentFault(f"span {i} ends after the series, at {end_ns} ns of {float(duration_ns)}")


def crop_series(
    source: Any,  # noqa: ANN401
    spans: Intervals,
    pad_s: float,
    reader: SourceReader = series.READER,
) -> tuple[list[Any], Intervals]:
    """Return the elements of `source`, one per interval of `spans`, and the extent each was cut over.

    An element's zero is the instant of its first sample, which is the start of its extent; an extent ends at the
    instant of the sample after its last.

    Raises:
        ContentFault: a span starts before `source`, ends after it or leaves no sample.
    """
    rate = Fraction(source.sampling_rate)
    duration_ns = Fraction(source.frames) * NS_PER_S / rate
    pad_ns = round(Fraction(pad_s) * NS_PER_S)
    clips, starts, ends = [], [], []
    for i, (start, end) in enumerate(zip(spans.start_ns.tolist(), spans.end_ns.tolist(), strict=True)):
        check_inside(i, start, end, duration_ns)
        low = max(0, start - pad_ns)
        samples = series.samples_of(source, low, end + pad_ns, reader)
        if samples.shape[1] == 0:
            raise ContentFault(f"span {i}, [{start}, {end}) ns, holds no samples at {source.sampling_rate} Hz")
        first = frame_at(low, source.sampling_rate)
        starts.append(_instant_ns(first, rate))
        ends.append(_instant_ns(first + samples.shape[1], rate))
        clips.append(series.like_series(source, source.channels, source.sampling_rate, samples, start_ns=starts[-1]))
    extents = Intervals(
        start_ns=numpy.array(starts, dtype=numpy.int64),
        end_ns=numpy.array(ends, dtype=numpy.int64),
        label=spans.label,
        clock_id=spans.clock_id,
        time_step_ns=series.step_ns(source.sampling_rate),
    )
    return clips, extents


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: CropParams) -> dict[str, Any]:
    source = series.regular_of(inputs["series"])
    spans = series.series_of(inputs["spans"])
    clips, extents = crop_series(source, spans, params.pad_s)
    return {"clips": clips, "extents": extents}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"clips": [<wire form>, ...], "extents": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, CropParams, _work)
