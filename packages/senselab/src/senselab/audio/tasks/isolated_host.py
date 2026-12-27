"""The declaration fields isolated audio backends running a float32 model on cuda or cpu, each item alone, share."""

from typing import Any

ISOLATED_CUDA_CPU: dict[str, Any] = {
    "devices": ("cuda", "cpu"),
    "precision": {"cuda": "float32/tf32-conv", "cpu": "float32"},
    "batch_invariant": True,
    "load_stub": {"stub": True, "device": "cpu"},
}
"""The fields of such a backend; each adds `task`, `name`, `version`, `stack`, `env`, `models`, `worker` and its own."""
