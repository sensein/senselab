"""The declaration fields the isolated audio backends that run on cuda or cpu, each item alone, share."""

from typing import Any

ISOLATED_CUDA_CPU: dict[str, Any] = {
    "devices": ("cuda", "cpu"),
    "batch_invariant": True,
    "load_stub": {"stub": True, "device": "cpu"},
}
"""The fields of such a backend; each adds `task`, `name`, `version`, `stack`, `env`, `models`, `worker` and its own."""
