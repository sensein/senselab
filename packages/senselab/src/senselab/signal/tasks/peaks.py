"""`signal.detect_peaks`: the peaks of a one-channel series, one detector over a profile of data per signal type.

The backend `numpy` and its worker (`load`, `handle`) are this module; `detect` is the detector on samples and the
profiles are `data/peak_profiles/<name>.yaml`, read by `profile`.
"""

import math
from collections.abc import Mapping
from importlib import resources
from typing import Any

import numpy
from pydantic import Field, field_validator
from scipy import signal as scipy_signal
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Events
from senselab_core.kernel.signals import RegularSeries
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import UnsupportedInput

from senselab.signal.tasks import filter as band_filter
from senselab.signal.tasks import series

WORKER_MODULE = "senselab.signal.tasks.peaks"
_ACCEL_STEP_FILE = "signal/data/peak_profiles/accel_step.yaml"
_ECG_RPEAK_FILE = "signal/data/peak_profiles/ecg_rpeak.yaml"
_PROFILE_FILES = (_ACCEL_STEP_FILE, _ECG_RPEAK_FILE)
_READS = (*_PROFILE_FILES, "signal/data/filter.yaml")
"""What the detector reads: the profiles and, through `signal.filter`, its design."""
_PROFILE_DATA: dict[str, dict[str, Any]] = {
    "accel_step": load_yaml(resources.files("senselab").joinpath(_ACCEL_STEP_FILE), "accel_step.yaml"),
    "ecg_rpeak": load_yaml(resources.files("senselab").joinpath(_ECG_RPEAK_FILE), "ecg_rpeak.yaml"),
}
PROFILES = tuple(_PROFILE_DATA)
"""The peak profiles, each `data/peak_profiles/<name>.yaml`."""
FITTED_SLICE = "dataset.fitted.peaks.{profile}"
UNFITTED = Absent(cause_class="content", cause="unfitted")
"""What both outputs are when a value the profile leaves to the dataset is not given."""


def profile(name: str) -> dict[str, Any]:
    """Return the packaged profile `name`: its `channel_type`, `band`, `refractory_s`, `max_rate_hz` and `prominence`.

    Raises:
        ValueError: `name` is not one of `PROFILES`.
    """
    if name not in _PROFILE_DATA:
        raise ValueError(f"{name!r} is not a peak profile; one of {list(PROFILES)}")
    return {k: dict(v) if isinstance(v, dict) else v for k, v in _PROFILE_DATA[name].items()}


def default_profile(channel_type: str) -> str:
    """Return the profile of the channels of `channel_type`, the one to build a `signal.detect_peaks` node with.

    Raises:
        ValueError: no profile reads that channel type.
    """
    found = [name for name in PROFILES if _PROFILE_DATA[name]["channel_type"] == channel_type]
    if not found:
        raise ValueError(f"no peak profile reads channels of type {channel_type!r}; profiles: {list(PROFILES)}")
    return found[0]


class PeaksParams(TaskParams):
    """Params of `signal.detect_peaks`: the `profile`, a packaged one, whose dataset-fitted values are a slice."""

    profile: str = Field(
        default="ecg_rpeak",
        description="The peak profile (`default_profile` gives the one of a channel type); its values a dataset fits "
        "are read from `dataset.fitted.peaks.<profile>`.",
        examples=["accel_step"],
        json_schema_extra={"contract_probe": "accel_step"},
    )

    @field_validator("profile")
    @classmethod
    def _is_packaged(cls, value: str) -> str:
        profile(value)
        return value


@task(
    name="signal.detect_peaks",
    version="1",
    kind="transform",
    profile_slices=(FITTED_SLICE,),
    data_sources=_READS,
)
class DetectPeaks:
    """The peaks of a one-channel series, with their amplitude and prominence, as two `Events` at the same times.

    The series is band-passed in zero phase (`signal.filter`'s bandpass) over the profile's `band`, and a peak is a
    local maximum of the result at least `prominence` above its surroundings and at least `refractory_s` from a
    larger one; a series with more than `max_rate_hz` peaks a second on average keeps the most prominent. `peaks`
    holds the band-limited value at each peak as its `value` and `prominences` the prominence, in the series' units.
    A value the packaged profile leaves `null` is the dataset's: the node reads `dataset.fitted.peaks.<profile>`,
    whose entries override the packaged ones, and a node whose dataset holds none, or a `null` one, is `Absent`
    (`unfitted`) at plan time. A series of several channels, or of another channel type than the profile's, is
    refused.
    """

    inputs = {"series": RegularSeries}
    outputs = {"peaks": Events, "prominences": Events}
    Params = PeaksParams


@series.host_backend(
    "signal.detect_peaks",
    WORKER_MODULE,
    requirements=("numpy", "pyyaml", "scipy"),
    data_sources=_READS,
)
class Numpy:
    """The detector in scipy's `find_peaks` over `signal.filter`'s bandpass."""


def detect(
    x: numpy.ndarray, rate: float, values: Mapping[str, Any]
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return the index, band-limited value and prominence of each peak of the samples `x` at `rate` Hz.

    `values` are a profile's `band`, `refractory_s`, `max_rate_hz` and `prominence`, none of them `null`. Peaks are
    kept at least `refractory_s` apart, larger first; more than `max_rate_hz` times the series' length keeps the most
    prominent of them.
    """
    band = values["band"]
    banded = band_filter.filtered(x[None, :], rate, "bandpass", (band["low_hz"], band["high_hz"]), None)[0]
    spacing = max(1, math.ceil(series.samples_in(values["refractory_s"], rate)))
    index, props = scipy_signal.find_peaks(banded, distance=spacing, prominence=(values["prominence"], None))
    prominence = props["prominences"]
    most = math.floor(values["max_rate_hz"] * x.size / rate)
    if index.size > most:
        kept = numpy.sort(numpy.argsort(prominence, kind="stable")[index.size - most :])
        index, prominence = index[kept], prominence[kept]
    return index, banded[index], prominence


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _merged(packaged: Mapping[str, Any], fitted: Mapping[str, Any], where: str) -> dict[str, Any]:
    """Return `packaged` with each entry of `fitted` over it, to any depth.

    Raises:
        UnsupportedInput: `fitted` has an entry the profile does not.
    """
    unknown = sorted(set(fitted) - set(packaged))
    if unknown:
        raise UnsupportedInput(f"{where} gives {unknown}, which the profile does not have; it has {sorted(packaged)}")
    return {
        k: _merged(v, fitted[k], f"{where}.{k}")
        if isinstance(v, Mapping) and isinstance(fitted.get(k), Mapping)
        else fitted.get(k, v)
        for k, v in packaged.items()
    }


def _unfitted(values: Any) -> bool:  # noqa: ANN401 - a profile value or mapping
    if isinstance(values, Mapping):
        return any(_unfitted(v) for v in values.values())
    return values is None


def _work(inputs: Mapping[str, Any], params: PeaksParams) -> dict[str, Any]:
    source = series.series_of(inputs["series"])
    name = f"dataset.fitted.peaks.{params.profile}"
    values = _merged(profile(params.profile), series.declared_slice(inputs, name), name)
    if len(source.channels) != 1:
        raise UnsupportedInput(
            f"signal.detect_peaks reads one channel, the series has {len(source.channels)}; "
            "take their magnitude with signal.channels"
        )
    kind = source.channels[0].type
    if kind != values["channel_type"]:
        raise UnsupportedInput(
            f"profile {params.profile} reads {values['channel_type']} channels, the series is {kind}"
        )
    if _unfitted(values):
        return {"peaks": UNFITTED, "prominences": UNFITTED}
    index, amplitude, prominence = detect(
        series.samples_of(source)[0].astype(numpy.float64), source.sampling_rate, values
    )
    common = {
        "time_ns": numpy.array([series.ns_at(int(i), source.sampling_rate) for i in index], dtype=numpy.int64),
        "label": numpy.arange(index.size, dtype=numpy.int64),
        "clock_id": series.clock_of(source),
        "time_step_ns": series.step_ns(source.sampling_rate),
    }
    return {"peaks": Events(value=amplitude, **common), "prominences": Events(value=prominence, **common)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"peaks": <wire form>, "prominences": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, PeaksParams, _work)
