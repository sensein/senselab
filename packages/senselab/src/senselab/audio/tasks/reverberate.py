"""`audio.reverberate`: a recording convolved with an impulse response.

The backend `numpy` and its worker (`load`, `handle`) are this module.
"""

from collections.abc import Mapping
from typing import Any

import numpy
from senselab_core.kernel.declare import TaskParams, task
from senselab_core.kernel.signals import Audio
from senselab_worker.faults import ContentFault

from senselab.signal.tasks import series

WORKER_MODULE = "senselab.audio.tasks.reverberate"


class ReverberateParams(TaskParams):
    """Params of `audio.reverberate`: none."""


@task(name="audio.reverberate", version="1", kind="transform")
class Reverberate:
    """Convolve each channel of a recording with an impulse response of one channel at the same rate.

    The result is longer by the impulse response's length less one sample, its first sample at the input's time, on
    the input's clock. It is float and is never scaled down or cut off: sound above full scale stays so. An impulse
    response of one sample of 1 changes nothing.
    """

    inputs = {"audio": Audio, "impulse_response": Audio}
    outputs = {"audio": Audio}
    Params = ReverberateParams


@series.host_backend("audio.reverberate", WORKER_MODULE, requirements=("numpy",))
class Numpy:
    """The convolution by FFT in numpy, in float64."""


def convolve(x: numpy.ndarray, impulse: numpy.ndarray) -> numpy.ndarray:
    """Return each row of `x` convolved with `impulse`, full length, by FFT in float64; one sample scales."""
    if impulse.size == 1:
        return numpy.asarray(x * float(impulse[0]))
    size = 1 << (x.shape[1] + impulse.size - 2).bit_length()
    spectra = numpy.fft.rfft(x, size, axis=1) * numpy.fft.rfft(impulse, size)
    return numpy.asarray(numpy.fft.irfft(spectra, size)[:, : x.shape[1] + impulse.size - 1])


def load(init: dict[str, Any]) -> None:
    """Check `init`, which may hold `array_dir`, `device` and `model`; the backend holds no state.

    Raises:
        ValueError: on any other key.
    """
    series.check_init("numpy", init)


def _work(inputs: Mapping[str, Any], params: ReverberateParams) -> dict[str, Any]:  # noqa: ARG001 - as `Work`
    source = series.series_of(inputs["audio"])
    response = series.series_of(inputs["impulse_response"])
    if response.sampling_rate != source.sampling_rate:
        raise ContentFault(
            f"the impulse response is at {response.sampling_rate} Hz and the recording at {source.sampling_rate} Hz: "
            "resample one of them"
        )
    impulse = series.samples_of(response).astype(numpy.float64)
    if impulse.shape[0] != 1:
        raise ContentFault(f"the impulse response has {impulse.shape[0]} channels: give one channel")
    x = series.samples_of(source).astype(numpy.float64)
    if not x.shape[1] or not impulse.shape[1]:
        raise ContentFault("the recording and the impulse response need at least one sample each")
    out = convolve(x, impulse[0])
    if not numpy.isfinite(out).all():
        raise ContentFault("the recording and the impulse response must hold finite samples")
    return {"audio": series.like_series(source, source.channels, source.sampling_rate, out)}


def handle(state: None, items: list[dict[str, Any]], params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one `{"outputs": {"audio": <wire form>}}` per item, or its error."""
    return series.run_items(items, params, ReverberateParams, _work)
