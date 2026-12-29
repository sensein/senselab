"""Backend `crisperwhisper` of `audio.speech_to_text`: the CrisperWhisper library in its locked isolated env."""

from pathlib import Path

from pydantic import Field
from senselab_core.kernel.declare import BackendParams, Env, backend
from senselab_core.kernel.variations import Variation

from senselab.audio.tasks.speech_to_text.crisperwhisper import (
    DEFAULT_ENGINE,
    EXPECTED_RATE,
    MAX_NEW_TOKENS,
    MODEL_ID,
    MOST_NEW_TOKENS,
    WORKER_MODULE,
    Engine,
)
from senselab.audio.tasks.speech_to_text.settings import SETTINGS, SETTINGS_FILE, AcceptCutOff, LanguageProbability
from senselab.audio.tasks.speech_to_text.whisper_frontend import MIN_INPUT_NS

_HERE = Path(__file__).parent
_WORKER_SOURCES = {
    f"{__package__}.{name}": str(_HERE / f"{name}.py")
    for name in (
        "crisperwhisper",
        "heard_language",
        "token_confidence",
        "transcript_wire",
        "whisper_frontend",
        "window_confidence",
    )
} | {f"senselab.{name}": str(_HERE.parents[2] / f"{name}.py") for name in ("item_faults", "languages")}


class CrisperWhisperParams(BackendParams):
    """Backend params of `crisperwhisper`."""

    engine: Engine = Field(
        default=DEFAULT_ENGINE, description="What runs the model: `transformers`, or `ct2` (CTranslate2)."
    )
    max_new_tokens: int = Field(
        default=MAX_NEW_TOKENS,
        ge=1,
        le=MOST_NEW_TOKENS,
        description="The most tokens generated for a window of 30 s.",
    )
    accept_cut_off: AcceptCutOff = False
    confidence: bool = Field(
        default=True, description="Give each word a confidence. False saves the time that takes and gives none."
    )
    min_language_probability: LanguageProbability = SETTINGS["min_language_probability"]


@backend(
    task="audio.speech_to_text",
    name="crisperwhisper",
    version="5",
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    stack="crisperwhisper",
    models=(MODEL_ID,),
    worker=WORKER_MODULE,
    worker_sources=_WORKER_SOURCES,
    load_stub={"stub": True, "device": "cpu"},
    batch_invariant=True,
    devices=("cuda", "mps", "cpu"),
    varies=(Variation(on="mps"),),
    precision={"cuda": "float16", "mps": "float16", "cpu": "float32"},
    env=Env.isolated("crisperwhisper"),
    params=CrisperWhisperParams,
    data_sources=(SETTINGS_FILE,),
    min_input_ns=MIN_INPUT_NS,
)
class CrisperWhisper:
    """The CrisperWhisper library, verbatim with word timestamps, over the one model it accepts."""
