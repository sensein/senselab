"""The precision a model runs in: `<dtype>`, or `float32/<name>` where TF32 is allowed, and the checks that it does.

The dtype is that of the weights; `<name>`, one of `TF32`, says which float32 work a GPU may compute in TF32.
"""

import re
import sys
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from senselab_worker.faults import ContentFault

EXACT = "float32"
"""The precision that computes float32 weights without TF32."""
TF32 = {"tf32-conv": (True, False), "tf32-matmul": (False, True), "tf32": (True, True)}
"""Whether convolutions, and matrix products, may run in TF32; `tf32-conv` is torch's default."""
_OFF = (False, False)
_KEEP = {
    "float16": ("_keep_in_fp32_modules", "_keep_in_fp32_modules_strict"),
    "bfloat16": ("_keep_in_fp32_modules_strict",),
}
"""By dtype, the attributes a transformers model names the modules in that it keeps in float32."""
_PACKED = re.compile(r"(torch\.)?u?int[1-8]")
"""The integer dtypes weights are quantized to."""


class PrecisionMismatch(ContentFault):
    """A model does not run in the precision recorded for it: a refusal, the same for every item and every retry."""


def weights_dtype(precision: str) -> str:
    """Return the dtype of the weights in `precision`."""
    return precision.partition("/")[0]


def check_precision(found: Iterable[object], declared: str, who: str) -> None:
    """Check that each dtype of `found`, as a framework prints it, is `declared`; `who` names the model.

    Raises:
        PrecisionMismatch: another dtype is there, or none is.
    """
    names = sorted({str(dtype).removeprefix("torch.") for dtype in found})
    if names != [declared]:
        raise PrecisionMismatch(
            f"{who} was built in {', '.join(names) or 'no known precision'}, but its backend runs {declared}: "
            f"use a model whose weights load in {declared}, or another backend"
        )


def check_quantized(found: bool, expected: bool, who: str) -> None:
    """Check that model `who`, `found` quantized or not, is as `expected`.

    Raises:
        PrecisionMismatch: it is not.
    """
    if found and not expected:
        raise PrecisionMismatch(
            f"{who} is quantized and the catalogue records no precision of it: use its unquantized checkpoint, or a "
            "model whose catalogue entry has `precision`"
        )
    if expected and not found:
        raise PrecisionMismatch(f"{who} is not quantized, but its catalogue entry has a `precision`: correct the entry")


def quantized_config(config: object) -> bool:
    """Whether a model's `config`, a mapping or a transformers config, holds a `quantization_config` at any depth."""
    to_dict = getattr(config, "to_dict", None)
    if callable(to_dict):
        config = to_dict()
    held = config if isinstance(config, Mapping) else getattr(config, "__dict__", {})
    return held.get("quantization_config") is not None or any(
        quantized_config(v) for v in held.values() if isinstance(v, Mapping)
    )


def check_module(module: Any, declared: str, who: str, *, quantized: bool = False) -> None:  # noqa: ANN401 - a torch module
    """Check the parameters of a torch `module`: quantized or not as `quantized` says, the floating-point in `declared`.

    A module is quantized when its config says so (`quantized_config`) or a parameter is of an 8-bit or smaller integer
    dtype. The modules a transformers model names as kept in float32 may be in float32.

    Raises:
        PrecisionMismatch: a parameter is in another dtype, or the model is quantized where `quantized` is false, or
            the reverse.
    """
    parameters = list(module.parameters())
    packed = quantized_config(getattr(module, "config", None)) or any(
        _PACKED.fullmatch(str(p.dtype)) for p in parameters
    )
    check_quantized(packed, quantized, who)
    kept = {k for attribute in _KEEP.get(declared, ()) for k in getattr(module, attribute, None) or ()}
    if kept:
        named = re.compile(rf"(^|\.)({'|'.join(sorted(kept))})(\.|$)")
        parameters = [
            p for n, p in module.named_parameters() if not (named.search(n) and str(p.dtype) == "torch.float32")
        ]
    check_precision((p.dtype for p in parameters if p.is_floating_point()), declared, who)


def _tf32(torch: Any) -> tuple[bool, bool]:  # noqa: ANN401 - the torch module
    return torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32


def _set_tf32(torch: Any, conv: bool, matmul: bool) -> None:  # noqa: ANN401 - as above
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = conv, matmul


def _allowed(torch: Any) -> str:  # noqa: ANN401 - as above
    """The float32 precision that torch's flags allow now."""
    return next((f"{EXACT}/{name}" for name, flags in TF32.items() if flags == _tf32(torch)), EXACT)


@contextmanager
def computing(precision: str | None) -> Iterator[set[str]]:
    """Allow TF32 where a float32 `precision` names it and nowhere else, whatever the process holds; restore on exit.

    Gives a set that holds, after the block, the precision its flags were left in: `precision` unless they were changed.
    Nothing is set or given for another dtype, for None, or before torch is imported.
    """
    left: set[str] = set()
    torch = sys.modules.get("torch")
    if torch is None or precision is None or weights_dtype(precision) != EXACT:
        yield left
        return
    saved = _tf32(torch)
    _set_tf32(torch, *TF32.get(precision.partition("/")[2], _OFF))
    try:
        yield left
    finally:
        left.add(_allowed(torch))
        _set_tf32(torch, *saved)


@contextmanager
def forwards(precision: str | None) -> Iterator[set[str]]:
    """Give the precisions the torch modules run meanwhile compute in, filled in as they run; `precision` when as named.

    Each forward of a module without children on a floating-point input is read: whether it runs under autocast to
    another dtype than the weights' (torch 2.4 or later) and, on CUDA in float32, where TF32 is allowed.
    """
    found: set[str] = set()
    torch = sys.modules.get("torch")
    if torch is None or precision is None:
        yield found
        return
    dtype = weights_dtype(precision)

    def read(module: Any, args: tuple[Any, ...]) -> None:  # noqa: ANN401 - a torch module
        given = next((a for a in args if isinstance(a, torch.Tensor) and a.is_floating_point()), None)
        if given is None or next(module.children(), None) is not None:
            return
        kind = given.device.type
        if hasattr(torch, "get_autocast_dtype") and torch.is_autocast_enabled(kind):
            to = str(torch.get_autocast_dtype(kind)).removeprefix("torch.")
            if to != dtype:
                found.add(f"{dtype} under autocast to {to}")
                return
        if kind == "cuda" and dtype == EXACT:
            found.add(_allowed(torch))
        else:
            found.add(precision)

    handle = torch.nn.modules.module.register_module_forward_pre_hook(read)
    try:
        yield found
    finally:
        handle.remove()
