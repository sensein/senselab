"""`signal.detect_peaks`: the peaks of a one-channel series, one detector over a profile of data per signal type.

The backend `numpy` and its worker (`load`, `handle`) are this module; `detect` is the detector, run over a series
in blocks, and the profiles are `data/peak_profiles/<name>.yaml`, read by `profile`. `check_fitted` is the plan-time
check of the dataset's slice.
"""

import math
from collections.abc import Callable, Mapping
from importlib import resources
from typing import Any

import numpy
from pydantic import Field, field_validator
from scipy import signal as scipy_signal
from senselab_core.kernel.dataset_profile import unfitted
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.results import Events
from senselab_core.kernel.signals import RegularSeries
from senselab_core.runtime.config import load_yaml
from senselab_worker.faults import ContentFault, UnsupportedInput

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
BLOCK_FRAMES = 1 << 20
"""The samples of a block's core: 2**20, so a block with its halos is some tens of MB whatever the series' length."""
MIN_WLEN = 2
"""The shortest prominence window, in samples, `scipy.signal.find_peaks` takes."""


def profile(name: str) -> dict[str, Any]:
    """Return the packaged profile `name`: its channel type, band, windows, spacing, rate cap and prominence.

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
    slice_checks={FITTED_SLICE: "senselab.signal.tasks.peaks:check_fitted"},
    data_sources=_READS,
)
class DetectPeaks:
    """The peaks of a one-channel series, with their amplitude and prominence, as two `Events` at the same times.

    The series is band-passed in zero phase (`signal.filter`'s bandpass) over the profile's `band`, and a peak is a
    local maximum of the result at least `prominence` above its surroundings within `wlen_s` and at least
    `refractory_s` from a larger such one; a series with more than `max_rate_hz` peaks a second on average keeps the
    most prominent. `peaks` holds the band-limited value at each peak as its `value` and `prominences` the prominence,
    in the series' units. It is read in blocks with a halo of the filter's settling length and the prominence window, so
    its memory does not grow with the series' length and a block gives what the whole series would, up to peaks whose
    heights differ by less than float32's resolution, which are ordered by position.

    The packaged profile leaves `prominence` to the dataset: the task reads the slice `dataset.fitted.peaks.<profile>`,
    which must give it (a missing one is a `MissingProfileSlice` at plan time, a `null` one an `Absent` (`unfitted`)
    node), may override any other value of the profile, and gives no key the profile lacks (`check_fitted`). A series
    of several channels, or of another channel type than the profile's, is refused.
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


def _spacing(rate: float, values: Mapping[str, Any]) -> int:
    return max(1, math.ceil(series.samples_in(values["refractory_s"], rate)))


def _window(rate: float, values: Mapping[str, Any]) -> int:
    return max(MIN_WLEN, math.ceil(series.samples_in(values["wlen_s"], rate)))


def halo_samples(rate: float, values: Mapping[str, Any], frames: int) -> int:
    """Return the samples read either side of a block's core: the filter's settling and half the prominence window.

    A candidate peak of the core, and its prominence, are then decided by samples that the filter has settled on and
    within its prominence window, as they are in the whole series.
    """
    edges = (values["band"]["low_hz"], values["band"]["high_hz"])
    return band_filter.settle_samples(rate, "bandpass", edges, None, frames) + _window(rate, values) // 2


def _most_first(index: numpy.ndarray, height: numpy.ndarray) -> numpy.ndarray:
    """Return the order of the peaks at `index` from the highest: at float32's resolution, ties to the earlier."""
    return numpy.lexsort((index, -height.astype(numpy.float32)))


def _spaced(index: numpy.ndarray, height: numpy.ndarray, distance: int) -> numpy.ndarray:
    """Return which peaks at sorted `index` stay when each, highest first, removes those under `distance` from it.

    A peak removed by a higher one removes no neighbour of its own. This is `find_peaks`' `distance` rule, over all the
    peaks at once. Heights are compared at float32's resolution and ties go to the earlier peak, so a block's rounding
    in the last bits of a height does not decide the order.
    """
    keep = numpy.ones(index.size, dtype=bool)
    for i in _most_first(index, height):
        if keep[i]:
            keep[
                numpy.searchsorted(index, index[i] - distance, side="right") : numpy.searchsorted(
                    index, index[i] + distance
                )
            ] = False
            keep[i] = True
    return keep


def detect(
    read: Callable[[int, int], numpy.ndarray],
    frames: int,
    rate: float,
    values: Mapping[str, Any],
    block: int = BLOCK_FRAMES,
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Return the index, band-limited value and prominence of each peak of a series of `frames` samples at `rate` Hz.

    `read(first, stop)` gives samples `[first, stop)`. `values` are a profile's `band`, `wlen_s`, `refractory_s`,
    `max_rate_hz` and `prominence`, none of them `null`. The series is filtered and searched in blocks of `block`
    samples, each read with a halo of the filter's settling length and half the prominence window, and contributes the
    local maxima of its core that are `prominence` high within `wlen_s`. Among all of those, each, highest first,
    removes the others under `refractory_s` from it, so the result does not depend on `block`, up to peaks whose heights
    are within float32's resolution of each other; then more than
    `max_rate_hz` times the series' length keeps the most prominent of them.
    """
    edges = (values["band"]["low_hz"], values["band"]["high_hz"])
    window = _window(rate, values)
    halo = halo_samples(rate, values, frames)
    parts = []
    for core in range(0, frames, block):
        stop = min(core + block, frames)
        first, last = max(0, core - halo), min(frames, stop + halo)
        banded = band_filter.filtered(read(first, last)[None, :], rate, "bandpass", edges, None)[0]
        index, props = scipy_signal.find_peaks(banded, prominence=(values["prominence"], None), wlen=window)
        mine = (index + first >= core) & (index + first < stop)
        parts.append((index[mine] + first, banded[index[mine]], props["prominences"][mine]))
    index, amplitude, prominence = (numpy.concatenate(found) for found in zip(*parts, strict=True))
    keep = _spaced(index, amplitude, _spacing(rate, values))
    index, amplitude, prominence = index[keep], amplitude[keep], prominence[keep]
    most = math.floor(values["max_rate_hz"] * frames / rate)
    if index.size > most:
        kept = numpy.sort(_most_first(index, prominence)[:most])
        index, amplitude, prominence = index[kept], amplitude[kept], prominence[kept]
    return index, amplitude, prominence


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def check_fitted(value: Any, params: Mapping[str, Any]) -> None:  # noqa: ANN401 - a slice's JSON value
    """Check the dataset's `dataset.fitted.peaks.<profile>` against the packaged profile `params["profile"]`.

    Raises:
        LookupError: the slice gives no value for a key the profile leaves `null`.
        ValueError: the slice gives a key the profile lacks, or a mapping where it has a number or the reverse.
    """
    _checked(profile(params["profile"]), value, "")


def _checked(packaged: Mapping[str, Any], given: Any, where: str) -> None:  # noqa: ANN401
    if not isinstance(given, Mapping):
        raise ValueError(f"gives {given!r} for {where or 'the profile'}, which is a mapping of values")
    unknown = sorted(set(given) - set(packaged))
    if unknown:
        raise ValueError(f"gives {where}{unknown}, which the profile does not have; it has {sorted(packaged)}")
    for key, value in packaged.items():
        if value is None and key not in given:
            raise LookupError(f"gives no `{where}{key}`, which the profile leaves to the dataset")
        if isinstance(value, Mapping) and given.get(key) is not None and key in given:
            _checked(value, given[key], f"{where}{key}.")
        elif key in given and given[key] is not None and isinstance(given[key], Mapping) != isinstance(value, Mapping):
            raise ValueError(f"gives {given[key]!r} for `{where}{key}`, whose type differs from the profile's")


def _merged(packaged: Mapping[str, Any], fitted: Mapping[str, Any]) -> dict[str, Any]:
    """Return `packaged` with each entry of `fitted` over it, to any depth."""
    return {
        k: _merged(v, fitted[k]) if isinstance(v, Mapping) and isinstance(fitted.get(k), Mapping) else fitted.get(k, v)
        for k, v in packaged.items()
    }


def _work(inputs: Mapping[str, Any], params: PeaksParams) -> dict[str, Any]:
    source = series.series_of(inputs["series"])
    given = series.declared_slice(inputs, FITTED_SLICE.format(profile=params.profile))
    check_fitted(given, {"profile": params.profile})
    values = _merged(profile(params.profile), given)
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
    if unfitted(values):
        raise ContentFault(
            f"profile {params.profile} has an unfitted value that the plan should have made the node absent"
        )
    rate = source.sampling_rate

    def read(first: int, stop: int) -> numpy.ndarray:
        samples = series.samples_of(source, series.ns_at(first, rate), series.ns_at(stop, rate))[0]
        return numpy.asarray(samples, dtype=numpy.float64)

    index, amplitude, prominence = detect(read, source.frames, rate, values)
    common = {
        "time_ns": numpy.array([series.ns_at(int(i), rate) for i in index], dtype=numpy.int64),
        "label": numpy.arange(index.size, dtype=numpy.int64),
        "clock_id": series.clock_of(source),
        "time_step_ns": series.step_ns(rate),
    }
    return {"peaks": Events(value=amplitude, **common), "prominences": Events(value=prominence, **common)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"peaks": <wire form>, "prominences": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, PeaksParams, _work)
