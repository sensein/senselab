"""Each packaged backend's batch-invariance run: on its env and catalogue model, batched equals alone."""

import contextlib
from collections.abc import Callable
from pathlib import Path

import numpy
import pytest
import soundfile
from senselab._api.packaged import PACKAGED
from senselab.signal.tasks.resample import resample_array
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import AUDIO_RATE, batch_invariance_cases, probed_sizes, started_by
from senselab_core.testing.workers import RealWorkers

REGISTRY = PACKAGED.registry
BACKENDS = [b for t in REGISTRY.tasks() for b in REGISTRY.backends(t.name)]
CASES = [
    pytest.param(name, marks=[pytest.mark.vllm_server(starts=1)] if backend.server is not None else [])
    for (name, _), backend in zip(
        batch_invariance_cases(REGISTRY, sizes=(), start=lambda task, backend: contextlib.nullcontext()),
        BACKENDS,
        strict=True,
    )
]
"""The generated case names in backend order, listed without starting a worker; a server backend's starts its server."""
SPEECH = next(p for p in Path(__file__).resolve().parents if (p / "tutorial_audio_files").is_dir()) / (
    "tutorial_audio_files/sample_speech.wav"
)
"""The repository's public speech fixture: one mono English utterance."""


def _speech() -> numpy.ndarray:
    """Return `SPEECH` as mono samples at the contract rate."""
    samples, rate = soundfile.read(SPEECH, dtype="float32", always_2d=True)
    resampled: numpy.ndarray = resample_array(samples.mean(axis=1)[None, :], int(rate), AUDIO_RATE)[0]
    return resampled.astype(numpy.float32)


@pytest.mark.env
@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.parametrize("name", CASES)
def test_batch_invariant(name: str, real_worker: RealWorkers, site_profile: Callable[..., ExecutionProfile]) -> None:
    """The backend's outputs on speech at each size pydra probes under the site profile equal its outputs alone."""
    sizes = probed_sizes(site_profile())
    cases = batch_invariance_cases(REGISTRY, sizes=sizes, start=started_by(real_worker), speech=_speech())
    dict(cases)[name]()
