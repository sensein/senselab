"""The audio of one item of a host backend, as mono samples: the item's input is a wire form or a recording."""

import numpy
from senselab_core.runtime.audio_io import READER
from senselab_worker.fake import FakeFaults

from senselab.item_faults import mono_check, raise_injected, wire_audio


def mono_item_samples(
    item: dict[str, object], faults: FakeFaults, rate: int, who: str, min_input_ns: int | None
) -> tuple[numpy.ndarray, str]:
    """Return the mono float32 samples of `item["inputs"]["audio"]` and its clock id, or raise its fault.

    The audio is an `audio@3.0` wire form or a recording read with the runtime's reader. The fault is the injected
    one for the item, or `mono_check`'s for stereo, a rate other than `rate` or fewer than `min_input_ns` of audio;
    `who` names the backend in it.
    """
    raise_injected(str(item["id"]), faults)
    value = item["inputs"]["audio"]  # type: ignore[index]
    if isinstance(value, dict):
        samples, sampling_rate, clock_id = wire_audio(value)
    else:
        samples, sampling_rate, clock_id = (
            value.read(reader=READER),
            float(value.sampling_rate),
            str(value.anchor.clock_id),
        )
    return mono_check(samples, sampling_rate, clock_id, rate, who, min_input_ns)
