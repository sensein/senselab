"""The precision of a call: the dtype its backend declares, or what the catalogue records of a quantized model."""

from senselab_core.kernel.declare import BackendSpec
from senselab_core.kernel.identity import ResolvedModel
from senselab_core.kernel.refused import Refused
from senselab_core.runtime.catalogue import Catalogue

NO_MODEL = "none"
"""The precision of a call without a model."""


class PrecisionUnknown(ValueError, Refused):
    """The precision a model would run in is neither declared by its backend nor recorded in the catalogue."""


def dtype_of(backend: BackendSpec, device: str) -> str:
    """Return the dtype `backend` runs a model in on `device`, which its worker is given.

    Raises:
        PrecisionUnknown: the backend declares none for the device's kind.
    """
    declared = backend.precision.get(device.partition(":")[0])
    if declared is None:
        raise PrecisionUnknown(f"backend {backend.name!r} of {backend.task!r} declares no precision on {device!r}")
    return declared


def precision_of(backend: BackendSpec, model: ResolvedModel | None, device: str, catalogue: Catalogue) -> str:
    """Return the precision a call of `backend` on `model` and `device` runs in: `none` without a model.

    It is the dtype the backend declares, or, for a backend of quantized checkpoints, what `catalogue` records.

    Raises:
        PrecisionUnknown: the backend declares none, `catalogue` records none where the backend needs it, or it
            records one for a model the backend would run in its own dtype.
    """
    if model is None:
        return NO_MODEL
    declared = dtype_of(backend, device)
    recorded = catalogue.recorded_precision(model.ref.id, model.identity)
    if backend.recorded_precision and recorded is None:
        raise PrecisionUnknown(
            f"the catalogue records no precision of {model.ref}, which backend {backend.name!r} of {backend.task!r} "
            "needs: give a model whose entry has `precision`"
        )
    if not backend.recorded_precision and recorded is not None:
        raise PrecisionUnknown(
            f"{model.ref} is a {recorded} checkpoint; backend {backend.name!r} of {backend.task!r} runs {declared}"
        )
    return declared if recorded is None else recorded
