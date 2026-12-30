"""`audio.mask_spans`: given stretches of a recording, silenced or bleeped, and the intervals that were masked.

The backend `numpy` and its worker (`load`, `handle`) are this module.
"""

from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from senselab_core.kernel.declare import InputsAgree, task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_worker.units import NS_PER_S

from senselab.audio.tasks.redact.fill import FillParams, filled
from senselab.signal.tasks import series

WORKER_MODULE = "senselab.audio.tasks.redact.mask_spans"


class MaskSpansParams(FillParams):
    """Params of `audio.mask_spans`: how far a mask reaches and its `fill`."""


@task(
    name="audio.mask_spans",
    version="1",
    kind="transform",
    constraints=(InputsAgree(ports=("audio", "spans"), property="clock_id"),),
)
class MaskSpans:
    """Mask the audio in every interval of `spans`, in all channels, and return where.

    Each interval is grown by `pad_s` on both sides and clamped to the recording; one without a duration masks
    nothing. Masks that overlap or touch merge, their labels joined by `+`. A mask starts at the sample holding its
    start and ends after the sample holding its end. `masked` has one interval per merged mask, on the audio's clock.
    """

    inputs = {"audio": Audio, "spans": list[Intervals]}
    outputs = {"audio": Audio, "masked": Intervals}
    Params = MaskSpansParams


@series.host_backend("audio.mask_spans", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The mask in numpy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: MaskSpansParams) -> dict[str, Any]:
    audio = series.series_of(inputs["audio"])
    rate = audio.sampling_rate
    duration_ns = Fraction(series.samples_of(audio).shape[1]) * NS_PER_S / Fraction(rate)
    rows: list[tuple[int, int, str]] = []
    for spans in map(series.series_of, inputs["spans"]):
        for start, end, label in zip(spans.start_ns.tolist(), spans.end_ns.tolist(), spans.label.tolist(), strict=True):
            if start < end and end > 0 and start < duration_ns:
                rows.append((start, end, str(label)))
    return filled(audio, rows, series.seconds_ns(params.pad_s), params)


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"audio": <wire form>, "masked": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, MaskSpansParams, _work)
