"""The batch-invariance runs the packaged catalogue records, and what each is bound to."""

import pytest
from senselab._api.packaged import CATALOGUE, PACKAGED, env_lock
from senselab_core.kernel.declare import backend_label
from senselab_core.runtime.catalogue import backend_params_digest
from senselab_core.runtime.envs import lock_file_sha

REGISTRY = PACKAGED.registry
BACKENDS = {backend_label(REGISTRY, b): b for t in REGISTRY.tasks() for b in REGISTRY.backends(t.name)}
RECORDED = {
    "audio.embeddings/transformers",
    "audio.classify/transformers",
    "text.classify/transformers",
    "yamnet",
    "sepformer",
    "video.embeddings/transformers",
    "opencv",
    "video.face_landmarks/mediapipe",
    "pyfeat",
}
"""The backends whose batch-invariance case passed on an H100 in its ORCD run."""


@pytest.mark.logic
def test_every_recorded_run_is_bound_to_its_backends_current_version_model_params_and_device() -> None:
    """A run names a packaged backend and carries its version, model revision, params digest and a device it uses."""
    for run in CATALOGUE.batch_invariance:
        backend = BACKENDS[run.backend]
        entry = CATALOGUE.backend_entry(backend)
        assert run.backend_version == backend.version, run.backend
        assert run.model == (None if entry is None else entry.revision), run.backend
        assert run.backend_params == backend_params_digest(backend.params()), run.backend
        assert run.device in backend.devices, run.backend
        if backend.env.kind != "host":
            assert run.env_lock == lock_file_sha(env_lock(backend)), run.backend


@pytest.mark.logic
def test_the_catalogue_records_a_run_of_each_backend_the_orcd_campaign_passed() -> None:
    """Each backend of `RECORDED` has a recorded run that `Catalogue.batch_evidence` finds by its binding."""
    found = {run.backend for run in CATALOGUE.batch_invariance}
    assert RECORDED <= found, sorted(RECORDED - found)
    for run in CATALOGUE.batch_invariance:
        binding = (run.backend, run.backend_version, run.model, run.env_lock, run.device, run.backend_params)
        assert CATALOGUE.batch_evidence(*binding)
