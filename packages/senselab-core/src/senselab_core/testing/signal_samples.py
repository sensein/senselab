"""Samples of the regular-recording types, for the value contracts."""

from collections.abc import Callable
from typing import Any

import numpy

from senselab_core.kernel.signals import Accelerometry, ChannelInfo, RegularGroup, RegularRecording
from senselab_core.testing.media_samples import register_media_samples
from senselab_core.testing.synth import accelerometry

Register = Callable[..., None]
Run = Callable[..., dict[str, Any]]
"""A `signal.*` worker module run on one item: `run(module, params, **inputs)` gives its outputs as kernel values."""
Refused = Callable[..., BaseException]
"""A `signal.*` worker module run on one item that fails: `refused(module, params, **inputs)` gives its error."""


def register_signal_samples(register: Register) -> None:
    """Register samples of `RegularRecording`, `Accelerometry` and the video types (`values.register_samples`)."""
    register_media_samples(register)
    channel = ChannelInfo(name="c", type="ecg", units="mV")

    def held(seed: int) -> RegularRecording:
        data = numpy.arange(8.0).reshape(1, 8) + seed
        return RegularRecording.from_group(RegularGroup(channels=(channel,), sampling_rate=250.0, data=data))

    invalid = [{"groups": {}}, {"identity": "content:" + "f" * 64}]
    register(RegularRecording, lambda: [held(0), held(1)], invalid_updates=invalid)
    register(
        Accelerometry,
        lambda: [accelerometry(0.1, 50.0, seed=0), accelerometry(0.1, 50.0, seed=1, tone_hz=5.0)],
        invalid_updates=invalid,
    )
