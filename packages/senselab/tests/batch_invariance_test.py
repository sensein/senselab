"""Each packaged backend's batch-invariance run: on its env and catalogue model, batched equals alone."""

import contextlib
import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy
import pytest
import soundfile
from senselab._api.packaged import PACKAGED
from senselab.signal.tasks.resample import resample_array
from senselab_core.kernel.declare import kernel_types
from senselab_core.kernel.wire import WIRE_FORMATS
from senselab_core.runtime.compare import COMPARISONS
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import AUDIO_RATE, batch_invariance_cases, probed_sizes, started_by
from senselab_core.testing.values import samples_of
from senselab_core.testing.workers import RealWorkers

TIER_BUDGETS = json.loads((Path(__file__).parent / "data" / "tier_budgets.json").read_text())["tiers"]
"""Each test tier's budget and its derivation."""
PROFILE_VARIABLE = "SENSELAB_TEST_PROFILE"
"""The variable naming the site profile model and GPU tests run under."""
REGISTRY = PACKAGED.registry
BACKENDS = [b for t in REGISTRY.tasks() for b in REGISTRY.backends(t.name)]
PROFILE = ExecutionProfile.load(Path(site)) if (site := os.environ.get(PROFILE_VARIABLE)) else ExecutionProfile.load()
"""The profile the cases run under: the site profile a run names, else the packaged one."""
BOUND_S = TIER_BUDGETS["env"]["budget_s"] * (1 + len(probed_sizes(PROFILE)))
"""A case's bound: one env-tier budget for each pass over its items, alone and at each probed size."""
CASES = [
    pytest.param(
        name,
        marks=[pytest.mark.vllm_server(starts=1)] if backend.server is not None else [pytest.mark.timeout(BOUND_S)],
    )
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


@pytest.mark.logic
def test_every_batched_output_type_declares_where_its_content_is() -> None:
    """Each wire type a batch-invariant backend may output declares `holds`, so an empty value of it fails the case.

    A declared output type is each wire format whose registered sample is an instance of it; a plain value (`json`,
    `sha256`) is no kernel type and holds content by any filled leaf.
    """
    kinds = {
        kernel_types()[kind]
        for task in REGISTRY.tasks()
        if any(b.batch_invariant for b in REGISTRY.backends(task.name))
        for kind in task.outputs.values()
        if kind in kernel_types()
    }
    tags = {
        tag.split(".")[0] for tag, cls in WIRE_FORMATS.items() if any(isinstance(samples_of(cls)[0], k) for k in kinds)
    }
    assert tags and sorted(t for t in tags if COMPARISONS[t].holds is None) == []


@pytest.mark.logic
def test_every_model_case_is_bounded_by_its_passes() -> None:
    """A case other than a server backend's ends within one env-tier budget per pass over its items, not the tier's."""
    bounded = {p.values[0]: [m.args[0] for m in p.marks if m.name == "timeout"] for p in CASES}
    for backend, (name, bounds) in zip(BACKENDS, bounded.items(), strict=True):
        assert bounds == ([] if backend.server is not None else [BOUND_S]), name
    assert BOUND_S > TIER_BUDGETS["env"]["budget_s"]
