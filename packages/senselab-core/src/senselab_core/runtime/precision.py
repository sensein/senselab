"""The precision of a call: the dtype its backend declares, or what the catalogue records of a quantized model."""

from senselab_core.kernel.declare import BackendSpec
from senselab_core.kernel.identity import ResolvedModel
from senselab_core.kernel.refused import Refused
from senselab_core.runtime.catalogue import Catalogue

NO_MODEL = "none"
"""The precision of a call without a model."""


class PrecisionUnknown(ValueError, Refused):
    """The precision a model would run in is not declared by its backend, or is one the backend does not run."""


def declared_precision(backend: BackendSpec, device: str) -> str:
    """Return the precision `backend` declares on `device`, which its worker is given.

    Raises:
        PrecisionUnknown: it declares none for the device's kind.
    """
    declared = backend.precision.get(device.partition(":")[0])
    if declared is None:
        raise PrecisionUnknown(
            f"backend {backend.name!r} of {backend.task!r} declares no precision on {device!r}, so it runs no model "
            f"there; it declares one on {sorted(backend.precision) or 'no device'}"
        )
    return declared


def precision_of(backend: BackendSpec, model: ResolvedModel | None, device: str, catalogue: Catalogue) -> str:
    """Return the precision a call of `backend` on `model` and `device` runs in: `none` without a model.

    It is what `catalogue` records of a quantized model, else the backend's own: a model the catalogue records no
    precision of is taken to be unquantized, and the worker refuses it when it is not.

    Raises:
        PrecisionUnknown: the backend declares none, or does not run the quantized model `catalogue` records.
    """
    if model is None:
        return NO_MODEL
    declared = declared_precision(backend, device)
    recorded = catalogue.recorded_precision(model.ref.id, model.identity)
    if recorded is not None and not backend.recorded_precision:
        raise PrecisionUnknown(
            f"{model.ref} is a {recorded} checkpoint and backend {backend.name!r} of {backend.task!r} runs unquantized "
            f"models, in {declared}: use the model's unquantized checkpoint, or one of the backends its catalogue "
            f"entry names, {list(catalogue.entry(model.ref.id).backends)}"
        )
    return declared if recorded is None else recorded
