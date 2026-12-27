"""The declaration fields the backends of the isolated `qwen-asr` env share: its stack and env, devices and minimum."""

from typing import Any

from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import Env

from senselab.audio.tasks.forced_alignment.qwen_aligner import MIN_INPUT_NS, SPLITTER
from senselab.audio.tasks.isolated_host import ISOLATED_CUDA_CPU

NAGISA = Companion(
    role=SPLITTER,
    model=(
        "package:nagisa==0.2.11/nagisa/data/nagisa_v001.model"
        "#sha256=9db9abc06a927c56e18af8d485e20a14908138752be459a83f0dc7ac85368c1b"
    ),
)
"""The word splitter of the `nagisa` package."""
QWEN_ENV: dict[str, Any] = {
    "stack": "qwen-asr",
    "env": Env.isolated("qwen-asr"),
    "min_input_ns": MIN_INPUT_NS,
    **ISOLATED_CUDA_CPU,
}
"""The fields of such a backend; each adds `task`, `name`, `version`, `models`, `worker` and its own."""
