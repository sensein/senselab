"""Backend `pasketti-phonetic` of `audio.align`: IPA phones and word boundaries from a WavLM CTC model."""

from senselab_core.kernel.declare import backend

from senselab.audio.tasks.forced_alignment.pasketti_phonetic import EXPECTED_RATE, MIN_INPUT_NS, MODEL_ID, WORKER_MODULE
from senselab.transformers_host import TRANSFORMERS_HOST


@backend(
    task="audio.align",
    models=(MODEL_ID,),
    worker=WORKER_MODULE,
    min_input_ns=MIN_INPUT_NS,
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    supports={"language": (None, "en")},
    replaces_text=True,
    **{**TRANSFORMERS_HOST, "name": "pasketti-phonetic", "version": "6"},
)
class PaskettiPhonetic:
    """The child-speech phone recogniser `drivendata/pasketti-phonetic`: IPA words and phones, not the given text.

    In half precision its relative position bias gives NaNs.
    """
