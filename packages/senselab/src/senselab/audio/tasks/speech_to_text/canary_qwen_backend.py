"""Backend `canary-qwen` of `audio.speech_to_text`: NVIDIA Canary-Qwen 2.5B in the locked `nemo` env."""

from pathlib import Path

from pydantic import Field
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import BackendParams, Env, backend
from senselab_core.kernel.variations import Variation

from senselab.audio.tasks.isolated_host import ISOLATED_CUDA_CPU
from senselab.audio.tasks.speech_to_text.canary_qwen import (
    EXPECTED_RATE,
    LANGUAGES,
    MAX_NEW_TOKENS,
    MIN_INPUT_NS,
    MODEL_ID,
    TOKENIZER,
    WORKER_MODULE,
)

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    f"{__package__}.{name}": str(_HERE / f"{name}.py") for name in ("canary_qwen", "transcript_wire")
} | {f"senselab.{name}": str(_HERE.parents[2] / f"{name}.py") for name in ("item_faults", "languages")}


class CanaryQwenParams(BackendParams):
    """Backend params of `canary-qwen`."""

    max_new_tokens: int = Field(
        default=MAX_NEW_TOKENS, ge=1, description="The most tokens generated. A recording that needs more is refused."
    )


@backend(
    task="audio.speech_to_text",
    name="canary-qwen",
    version="2",
    audio_channels=1,
    stack="nemo",
    env=Env.isolated("nemo"),
    models=(MODEL_ID,),
    companions=(Companion(role=TOKENIZER, model="Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),),
    params=CanaryQwenParams,
    audio_rate=EXPECTED_RATE,
    worker=WORKER_MODULE,
    varies=(Variation(on="cuda"),),
    worker_sources=_WORKER_SOURCES,
    min_input_ns=MIN_INPUT_NS,
    supports={"language": LANGUAGES},
    **ISOLATED_CUDA_CPU,
)
class CanaryQwen:
    """NVIDIA Canary-Qwen 2.5B over the pinned catalogue model: English text, up to 40 s, one untimed segment."""
