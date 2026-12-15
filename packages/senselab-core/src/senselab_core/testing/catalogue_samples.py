"""Samples of the parts of the catalogue, its batch-invariance evidence and input limits, for the value contracts."""

from collections.abc import Callable

from senselab_core.runtime.catalogue import BatchEvidence, MaxInput

Register = Callable[..., None]
"""`values.register_samples`."""


def batch_evidence(**changed: object) -> BatchEvidence:
    """Return a passing run of backend `b` on `cuda`, with `changed` fields replaced."""
    fields: dict[str, object] = {
        "backend": "b",
        "backend_version": "1",
        "model": "0" * 40,
        "env_lock": "a" * 64,
        "device": "cuda",
        "backend_params": "b" * 64,
        "sha": "0" * 40,
        "job": "1",
        "verdict": "pass",
    }
    return BatchEvidence.model_validate(fields | changed)


def register_catalogue_part_samples(register: Register) -> None:
    """Register the samples of `BatchEvidence` and `MaxInput` through `register`."""
    register(
        MaxInput,
        lambda: [MaxInput(samples=164080, sampling_rate=16000), MaxInput(samples=1, sampling_rate=8000)],
        invalid_updates=[{"samples": 0}, {"sampling_rate": 0}],
    )
    register(
        BatchEvidence,
        lambda: [batch_evidence(), batch_evidence(model=None, device="cpu")],
        invalid_updates=[{"sha": "main"}, {"job": ""}, {"verdict": "fail"}, {"env_lock": ""}],
    )
