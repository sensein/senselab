"""`exact_float32`: run torch work with TF32 off, whatever the process holds.

Convolutions and matmuls may run in TF32 on a GPU, and an import can switch it on for the process (speechbrain does).
A worker that claims float32 results wraps its forward in this block.
"""

from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def exact_float32() -> Iterator[None]:
    """Turn off convolution and matmul TF32 and set the matmul precision to `highest`; restore all three on exit."""
    import torch  # noqa: PLC0415 - loads when a worker first needs it

    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    saved = (cudnn.allow_tf32, matmul.allow_tf32, torch.get_float32_matmul_precision())
    cudnn.allow_tf32 = False
    matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        cudnn.allow_tf32, matmul.allow_tf32 = saved[0], saved[1]
        torch.set_float32_matmul_precision(saved[2])
