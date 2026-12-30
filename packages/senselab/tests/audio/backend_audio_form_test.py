"""Each backend's worker refuses the audio its declaration says it does not take, and takes the rest."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab_core.kernel.declare import MODEL_RATE, BackendSpec
from senselab_core.kernel.signals import Audio, ChannelInfo, RegularGroup
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.call import packaged
from senselab_core.testing.contracts import contract_items, probe_request, stub_worker
from senselab_core.testing.wire_inputs import AUDIO_RATE

REGISTRY = packaged().registry
LISTENERS = [
    backend
    for task in REGISTRY.tasks()
    for backend in REGISTRY.backends(task.name)
    if "Audio" in backend.inputs_for(task).values()
]

MIXED: dict[int | None, str] = {1: "signal.channels", 2: "signal.mask_by_label"}
"""The step that gives so many channels."""


def _sound(channels: int, rate: int) -> dict[str, Any]:
    """Return four seconds of tones at `rate`."""
    times = numpy.arange(4 * rate) / rate
    data = numpy.stack([0.3 * numpy.sin(2 * numpy.pi * (300 + 90 * c) * times) for c in range(channels)])
    names = tuple(ChannelInfo(name=f"ch{c}", type="audio", units="FS") for c in range(channels))
    return wire_form(
        Audio.from_group(RegularGroup(channels=names, sampling_rate=rate, data=data.astype(numpy.float32)))
    )


@pytest.mark.contract
@pytest.mark.parametrize("backend", LISTENERS, ids=lambda b: f"{b.task}-{b.name}")
def test_a_worker_refuses_the_audio_its_backend_does_not_declare(backend: BackendSpec, tmp_path: Path) -> None:
    """Of mono and stereo at two rates, exactly the declared form gives outputs; the rest name the step they need."""
    task = REGISTRY.spec(backend.task)
    rate = AUDIO_RATE if backend.audio_rate == MODEL_RATE else backend.audio_rate
    ports = backend.inputs_for(task)
    given = {f"{c}x{r}": (c, r) for c in (1, 2) for r in (AUDIO_RATE, 2 * AUDIO_RATE)}
    items = [
        {
            **item,
            "inputs": {p: _sound(*given[item["id"]]) if ports[p] == "Audio" else v for p, v in item["inputs"].items()},
        }
        for item in contract_items(task, tuple(given), backend)
    ]
    with stub_worker(backend, tmp_path) as worker:
        results = dict(zip(given, worker.run(items, probe_request(task, backend)), strict=True))
    for name, (channels, hertz) in given.items():
        taken = backend.audio_channels in (None, channels) and rate in (None, hertz)
        error = results[name].get("error", {})
        assert (not error) == taken, f"{name}: {results[name]}"
        if taken:
            continue
        assert error["fault"] == "content"
        needed = "signal.resample" if backend.audio_channels in (None, channels) else MIXED[backend.audio_channels]
        assert needed in error["message"], error["message"]
