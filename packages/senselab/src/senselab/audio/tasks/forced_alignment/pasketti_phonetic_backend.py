"""Backend `pasketti-phonetic` of `audio.align`: IPA phones and word boundaries from a WavLM CTC model, float32 only."""

from typing import Literal

from senselab_core.kernel.declare import BackendParams, backend

from senselab.audio.tasks.forced_alignment.pasketti_phonetic import MIN_INPUT_NS, MODEL_ID, WORKER_MODULE
from senselab.audio.tasks.transformers_host import TRANSFORMERS_HOST


class PaskettiPhoneticParams(BackendParams):
    """Backend params of `pasketti-phonetic`: `dtype`, the model's precision, which can only be `float32`."""

    dtype: Literal["float32"] = "float32"


@backend(
    task="audio.align",
    models=(MODEL_ID,),
    params=PaskettiPhoneticParams,
    worker=WORKER_MODULE,
    min_input_ns=MIN_INPUT_NS,
    supports={"language": (None, "en")},
    **{**TRANSFORMERS_HOST, "name": "pasketti-phonetic", "version": "2"},
)
class PaskettiPhonetic:
    """The child-speech phone recogniser `drivendata/pasketti-phonetic`: IPA words and phones, not the given text."""
