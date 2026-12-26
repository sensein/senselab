"""The check that a built model runs in the precision its backend declares."""

from collections.abc import Iterable
from typing import Any

from senselab_worker.faults import InfrastructureFault


class PrecisionMismatch(InfrastructureFault):
    """A model was built in another precision than its backend declares: the env's doing, whatever the item."""


def check_precision(found: Iterable[object], declared: str, who: str) -> None:
    """Check that each dtype of `found`, as a framework prints it, is `declared`; `who` names the model.

    Raises:
        PrecisionMismatch: another dtype is there, or none is.
    """
    names = sorted({str(dtype).removeprefix("torch.") for dtype in found})
    if names != [declared]:
        raise PrecisionMismatch(
            f"{who} runs in {', '.join(names) or 'no known precision'}, not the declared {declared}"
        )


def check_module(module: Any, declared: str, who: str, *, quantized: bool = False) -> None:  # noqa: ANN401 - a torch module
    """Check the floating-point parameters of a torch `module` are in `declared`, and that it is quantized or not.

    A transformers model is quantized when its config holds a `quantization_config`.

    Raises:
        PrecisionMismatch: a parameter is in another dtype, or the model is `quantized` where it should not be, or
            the reverse.
    """
    packed = getattr(getattr(module, "config", None), "quantization_config", None) is not None
    if packed != quantized:
        raise PrecisionMismatch(f"{who} is {'' if packed else 'not '}quantized, against what its backend declares")
    check_precision((p.dtype for p in module.parameters() if p.is_floating_point()), declared, who)
