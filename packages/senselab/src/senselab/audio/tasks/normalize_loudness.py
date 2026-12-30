"""`audio.normalize_loudness`: one gain to a target loudness, as `signal.loudness` measures it.

The backend `numpy` and its worker (`load`, `handle`) are this module.
"""

import math
from collections.abc import Mapping
from typing import Any, Literal

import numpy
from pydantic import Field
from senselab_core.kernel.declare import task
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio

from senselab.signal.tasks import loudness, series

WORKER_MODULE = "senselab.audio.tasks.normalize_loudness"
PeakAction = Literal["lower_gain", "allow"]
COLUMNS = (("measured_lufs", "LUFS"), ("gain_db", "dB"), ("gain_lowered", "1"), ("peak_after", "FS"))


class NormalizeLoudnessParams(loudness.LoudnessParams):
    """Params of `audio.normalize_loudness`: the `target_lufs`, the `peak_action`, and the channel weights."""

    target_lufs: float = Field(
        ge=-70.0,  # invariant: at or under the absolute gate of BS.1770-4 nothing is measured
        le=0.0,
        allow_inf_nan=False,
        description="The integrated loudness to reach, in LUFS. EBU R 128 sets -23 for broadcast.",
        examples=[-23.0],
        json_schema_extra={"contract_probe": -23.0},
    )
    peak_action: PeakAction = Field(
        default="lower_gain",
        description="What to do when the gain to the target would take a sample past full scale. `lower_gain`: "
        "lower the one gain until the largest sample is at full scale, so the result is quieter than the target; "
        "`allow`: apply the gain as asked, so samples pass full scale. No sample is clipped or limited either way.",
        examples=["allow"],
    )


@task(name="audio.normalize_loudness", version="1", kind="transform")
class NormalizeLoudness:
    """The audio times one gain, to bring its integrated loudness to `target_lufs` LUFS.

    The gain is `target_lufs` less the loudness that `signal.loudness` measures, the same for every sample and
    channel, so the dynamic range does not change. With the default `peak_action="lower_gain"` a gain that would
    take a sample past full scale (1.0) is lowered to put the largest sample at full scale, and the result is then
    quieter than the target. `report` has one row over the whole recording: `measured_lufs` before the gain, the
    `gain_db` applied, `gain_lowered` (1 or 0), and `peak_after` in full scale; the loudness reached is
    `measured_lufs + gain_db`. A recording with no loudness, such as one shorter than 400 ms or silent, is returned
    unchanged, with `measured_lufs` NaN and `gain_db` 0.
    """

    inputs = {"audio": Audio}
    outputs = {"audio": Audio, "report": Intervals}
    Params = NormalizeLoudnessParams


@series.host_backend("audio.normalize_loudness", WORKER_MODULE, requirements=("numpy", "scipy"))
class Numpy:
    """The one gain in numpy and scipy."""


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: NormalizeLoudnessParams) -> dict[str, Any]:
    source = series.series_of(inputs["audio"])
    samples = series.samples_of(source).astype(numpy.float64)
    measured = loudness.integrated_lufs(samples, source.sampling_rate, params.channel_weights)
    peak = float(numpy.abs(samples).max(initial=0.0))
    gain_db, lowered = 0.0, False
    if not math.isnan(measured):
        gain_db = params.target_lufs - measured
        lowered = params.peak_action == "lower_gain" and peak * 10.0 ** (gain_db / 20.0) > 1.0
        if lowered:
            gain_db = -20.0 * math.log10(peak)
    factor = 10.0 ** (gain_db / 20.0)
    report = series.intervals_of(
        source,
        [0],
        [source.frames],
        columns=COLUMNS,
        values=numpy.array([[measured, gain_db, lowered, peak * factor]], dtype=numpy.float64),
    )
    audio = series.like_series(source, source.channels, source.sampling_rate, samples * factor)
    return {"audio": audio, "report": report}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"audio": <wire form>, "report": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, NormalizeLoudnessParams, _work)
