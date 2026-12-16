"""The declaration fields every audio backend `transformers` shares: the host env, its devices and requirements."""

from typing import Any

from senselab_core.kernel.declare import Env

TRANSFORMERS_HOST: dict[str, Any] = {
    "name": "transformers",
    "version": "1",
    "stack": "transformers",
    "env": Env.host(),
    "devices": ("cuda", "cpu"),
    "load_stub": {"stub": True, "device": "cpu"},
    "batch_invariant": True,
    "requirements": ("transformers>=5.8", "torch>=2.4", "numpy"),
}
"""The fields of a transformers audio backend on the host; each adds `task`, `models`, `worker` and its own."""
