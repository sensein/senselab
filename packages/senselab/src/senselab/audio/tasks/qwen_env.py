"""The declaration fields the backends of the isolated `qwen-asr` env share: its stack and env, devices and minimum."""

from typing import Any

from senselab_core.kernel.declare import Env

from senselab.audio.tasks.forced_alignment.qwen_aligner import MIN_INPUT_NS
from senselab.audio.tasks.isolated_host import ISOLATED_CUDA_CPU

QWEN_ENV: dict[str, Any] = {
    "stack": "qwen-asr",
    "env": Env.isolated("qwen-asr"),
    "min_input_ns": MIN_INPUT_NS,
    **ISOLATED_CUDA_CPU,
}
"""The fields of such a backend; each adds `task`, `name`, `version`, `models`, `worker` and its own."""
