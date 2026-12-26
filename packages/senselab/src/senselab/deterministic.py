"""The deterministic setting of a generative transformers model on a GPU: one reply to one input in every run.

A backend takes it in two parts. Its declaration has `launch_variables=LAUNCH_VARIABLES` and lists this module in its
`worker_sources`, and its worker passes `load_options(device)` to the model's `from_pretrained`.
"""

from typing import Any, Final

LAUNCH_VARIABLES: Final = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
"""What the worker's process is started with, which CUDA reads once: its matrix products need a fixed workspace."""


def load_options(device: str) -> dict[str, Any]:
    """Make PyTorch deterministic for the process and return the model's load options; on cuda only, else `{}`.

    PyTorch then raises on an op that has no deterministic version, and attention is eager.
    """
    if not device.startswith("cuda"):
        return {}
    import torch  # noqa: PLC0415 - loads when a worker first needs it

    torch.use_deterministic_algorithms(True)
    return {"attn_implementation": "eager"}
