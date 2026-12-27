"""Each packaged host backend of a task with input forms fills every output and is batch-invariant on its forms."""

import contextlib
from collections.abc import Iterator

import pytest
from senselab._api.packaged import PACKAGED
from senselab_core.kernel._base import thawed
from senselab_core.kernel.declare import BackendSpec, TaskSpec, backend_label
from senselab_core.runtime.host_worker import HostWorker
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import batch_invariance_cases, probed_sizes

REGISTRY = PACKAGED.registry
FORMED = [
    backend_label(REGISTRY, b)
    for t in REGISTRY.tasks()
    if t.input_forms
    for b in REGISTRY.backends(t.name)
    if b.env.kind == "host"
]
"""The host backends of every task that declares input forms."""


@contextlib.contextmanager
def _in_process(task: TaskSpec, backend: BackendSpec) -> Iterator[HostWorker]:  # noqa: ARG001 - a `Start`
    worker = HostWorker(backend.worker, init={"device": "cpu", **thawed(backend.load_stub)}, size_of=lambda _: 0)
    try:
        yield worker
    finally:
        worker.close()


@pytest.mark.contract
def test_the_tasks_whose_outputs_need_content_declare_forms() -> None:
    """Faults, gaps, absences, overlaps, disfluencies and gazes are reported only of an input that has them."""
    needed = {"qc", "impute", "regularize", "place", "overlaps", "disfluencies", "gaze"}
    assert needed <= {label.split("/")[0].split(".")[-1] for label in FORMED}


@pytest.mark.contract
@pytest.mark.parametrize("label", FORMED)
def test_a_formed_backend_fills_every_output_and_is_batch_invariant(label: str) -> None:
    """On its task's forms, every item fills every output port alone, and agrees batched at each probed size."""
    cases = batch_invariance_cases(REGISTRY, sizes=probed_sizes(ExecutionProfile.load()), start=_in_process)
    dict(cases)[f"test_batch_invariant_{label}"]()
