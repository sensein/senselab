"""Backend `qwen-asr` of `audio.speech_to_text`: Qwen3-ASR and its child-speech fine-tune, in the `qwen-asr` env."""

from pathlib import Path

from pydantic import Field
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import BackendParams, backend
from senselab_core.kernel.variations import Variation

from senselab.audio.tasks.qwen_env import NAGISA, QWEN_ENV
from senselab.audio.tasks.speech_to_text.qwen_asr import (
    ALIGNER,
    EXPECTED_RATE,
    LANGUAGES,
    MAX_NEW_TOKENS,
    MODEL_ID,
    WORKER_MODULE,
)

PASKETTI_WORD = "drivendata/pasketti-word"
_HERE = Path(__file__).parent
_ALIGN = _HERE.parent / "forced_alignment"
_WORKER_SOURCES = {
    "senselab.audio.tasks.speech_to_text.qwen_asr": str(_HERE / "qwen_asr.py"),
    "senselab.audio.tasks.speech_to_text.transcript_wire": str(_HERE / "transcript_wire.py"),
    "senselab.audio.tasks.forced_alignment.common": str(_ALIGN / "common.py"),
    "senselab.audio.tasks.forced_alignment.qwen_aligner": str(_ALIGN / "qwen_aligner.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
    "senselab.languages": str(_HERE.parents[2] / "languages.py"),
}


class QwenAsrParams(BackendParams):
    """Backend params of `qwen-asr`."""

    max_new_tokens: int = Field(
        default=MAX_NEW_TOKENS, ge=1, description="The most tokens generated. A recording that needs more is refused."
    )
    cut_repeats: bool = Field(
        default=False,
        description=(
            "Whether text the model writes 20 times or more on end, a piece of up to 20 characters, is cut to one "
            "copy. False keeps every repeat, those a speaker said and those the model made up. With True, the run "
            "counts the copies removed, and where."
        ),
    )


@backend(
    task="audio.speech_to_text",
    name="qwen-asr",
    version="7",
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    models=(MODEL_ID, PASKETTI_WORD),
    companions=(
        Companion(
            role=ALIGNER,
            model="Qwen/Qwen3-ForcedAligner-0.6B@c7cbfc2048c462b0d63a45797104fc9db3ad62b7",
            when={"timestamps": ("word", "segment")},
        ),
        NAGISA,
    ),
    params=QwenAsrParams,
    worker=WORKER_MODULE,
    varies=(Variation(on="cuda"),),
    worker_sources=_WORKER_SOURCES,
    supports={"language": (None, *LANGUAGES)},
    **QWEN_ENV,
)
class QwenAsr:
    """Qwen3-ASR over a pinned catalogue model; word times come from the Qwen3 forced aligner it loads beside it."""
