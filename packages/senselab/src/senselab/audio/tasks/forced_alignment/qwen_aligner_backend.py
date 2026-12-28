"""Backend `qwen-aligner` of `audio.align`: Qwen3-ForcedAligner in the locked `qwen-asr` env."""

from pathlib import Path

from senselab_core.kernel.declare import backend

from senselab.audio.tasks.forced_alignment.qwen_aligner import EXPECTED_RATE, LANGUAGES, MODEL_ID, WORKER_MODULE
from senselab.audio.tasks.qwen_env import NAGISA, QWEN_ENV

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    "senselab.audio.tasks.forced_alignment.qwen_aligner": str(_HERE / "qwen_aligner.py"),
    "senselab.audio.tasks.forced_alignment.common": str(_HERE / "common.py"),
    "senselab.audio.tasks.speech_to_text.transcript_wire": str(_HERE.parent / "speech_to_text" / "transcript_wire.py"),
    "senselab.item_faults": str(_HERE.parents[2] / "item_faults.py"),
    "senselab.languages": str(_HERE.parents[2] / "languages.py"),
}


@backend(
    task="audio.align",
    name="qwen-aligner",
    version="4",
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    models=(MODEL_ID,),
    companions=(NAGISA,),
    worker=WORKER_MODULE,
    worker_sources=_WORKER_SOURCES,
    supports={"language": (None, *LANGUAGES)},
    **QWEN_ENV,
)
class QwenAligner:
    """Qwen3-ForcedAligner over the pinned catalogue model: each segment's words on an 80 ms grid, up to 180 s."""
