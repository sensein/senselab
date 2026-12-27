"""The precisions a backend may declare for each device kind."""

from collections.abc import Collection, Mapping

from senselab_worker.precision import EXACT, TF32

FLOAT_DTYPES = frozenset({"float16", "bfloat16", "float32", "float64"})
"""The dtypes a backend may run a model in, by torch's names."""
CUDA_PRECISIONS = FLOAT_DTYPES | {f"{EXACT}/{name}" for name in TF32}
"""The precisions a backend may declare on CUDA: a dtype, or float32 weights that may compute in TF32."""


def check_declared(precision: Mapping[str, str], devices: Collection[str], needed: bool) -> None:
    """Check that `precision` names a precision for each of `devices`, or for none when it is not `needed`.

    Raises:
        ValueError: it names one the device kind does not have, covers other devices, or is empty though needed.
    """
    for device, name in precision.items():
        known = CUDA_PRECISIONS if device == "cuda" else FLOAT_DTYPES
        if name not in known:
            raise ValueError(f"precision names {name!r} on {device!r}, not one of {sorted(known)}")
    if precision and set(precision) != set(devices):
        raise ValueError(f"precision covers {sorted(precision)}, not the devices {sorted(devices)}")
    if needed and not precision:
        raise ValueError("a backend that declares `models` or `recorded_precision` declares its `precision`")
