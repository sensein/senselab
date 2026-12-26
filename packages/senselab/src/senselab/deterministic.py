"""The deterministic setting of a generative transformers model on a GPU: one reply to one input in every run.

A backend takes it in three parts. Its declaration has `launch_variables=LAUNCH_VARIABLES` and lists this module in its
`worker_sources`, its params have `deterministic`, and its worker generates inside `deterministic(model, device, on)`.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Final

LAUNCH_VARIABLES: Final = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
"""What the worker's process is started with, which CUDA reads once: its matrix products need a fixed workspace."""


@contextmanager
def deterministic(model: Any, device: str, on: bool) -> Iterator[None]:  # noqa: ANN401 - a transformers model
    """Run the block with PyTorch deterministic and `model`'s attention eager, if `on` and `device` is cuda.

    Both are as before after the block, so the next request of the process sets its own.

    Raises:
        RuntimeError: an operation has no deterministic version; names it and the backend param that allows it.
    """
    if not on or not device.startswith("cuda"):
        yield
        return
    import torch  # noqa: PLC0415 - loads when a worker first needs it

    before = torch.are_deterministic_algorithms_enabled(), model.config._attn_implementation
    torch.use_deterministic_algorithms(True)
    try:
        model.set_attn_implementation("eager")
        yield
    except RuntimeError as error:
        if "use_deterministic_algorithms" not in str(error):
            raise
        operation = str(error).partition(" does not have")[0]
        if "CuBLAS" in operation:
            operation = f"a CuBLAS matrix product without {', '.join(LAUNCH_VARIABLES)}"
        raise RuntimeError(
            f"no deterministic version on this device: {operation}. The backend param `deterministic: false` allows "
            "it; the same input may then get another reply in another run"
        ) from error
    finally:
        torch.use_deterministic_algorithms(before[0])
        model.set_attn_implementation(before[1])
