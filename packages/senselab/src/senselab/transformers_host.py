"""The declaration fields the `transformers` backends share: the host env, its devices, precision and requirements."""

from typing import Any

from senselab_core.kernel.declare import Env

TRANSFORMERS_HOST: dict[str, Any] = {
    "name": "transformers",
    "version": "1",
    "stack": "transformers",
    "env": Env.host(),
    "devices": ("cuda", "cpu"),
    "precision": {"cuda": "float32/tf32-conv", "cpu": "float32"},
    "load_stub": {"stub": True, "device": "cpu"},
    "batch_invariant": True,
    "requirements": ("transformers>=5.8", "torch>=2.4", "numpy"),
}
"""The fields of a transformers backend on the host; each adds `task`, `models`, `worker` and its own."""
