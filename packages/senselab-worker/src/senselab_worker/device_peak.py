"""The device memory a request allocated: its peak and what stays allocated after it, read from torch's CUDA stats.

`torch_meter` measures a call when the process has imported torch and initialised CUDA (a backend running on a
GPU), and gives None otherwise; torch is never imported here. It reads the current device, the one card a worker
is given (`CUDA_VISIBLE_DEVICES`).
"""

import sys
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")

Meter = Callable[[Callable[[], T]], tuple[T, tuple[int, int] | None]]
"""Run a call and return its result with `(peak, allocated after)` device bytes, or None where unmeasured."""


def cuda_in_use() -> Any | None:  # noqa: ANN401 - torch.cuda, which is never imported here
    """Return `torch.cuda` when this process has imported torch and initialised CUDA; else None.

    Whether CUDA is initialised is asked first: asking whether it is available would initialise its driver, and a
    process that later forks would give its child a CUDA it cannot use.
    """
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    if cuda is None or not cuda.is_initialized() or not cuda.is_available():
        return None
    return cuda


def torch_meter(call: Callable[[], T]) -> tuple[T, tuple[int, int] | None]:
    """Run `call` between a reset and a read of the current CUDA device's allocation peak; None without CUDA in use."""
    cuda = cuda_in_use()
    if cuda is None:
        return call(), None
    cuda.reset_peak_memory_stats()
    result = call()
    return result, (int(cuda.max_memory_allocated()), int(cuda.memory_allocated()))
