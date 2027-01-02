"""The task `audio.convert_voice` and its backend `knn-vc`, kNN voice conversion on the host."""

from pydantic import Field
from senselab_core.kernel.companions import Companion
from senselab_core.kernel.declare import BackendParams, backend, task
from senselab_core.kernel.signals import Audio

from senselab.audio.tasks.voice_conversion.knn_vc import (
    ENCODER,
    EXPECTED_RATE,
    MIN_INPUT_NS,
    WORKER_MODULE,
)
from senselab.audio.tasks.voice_conversion.settings import SETTINGS_SOURCE, packaged
from senselab.transformers_host import TRANSFORMERS_HOST

_RELEASE = "https://github.com/bshall/knn-vc/releases/download/v0.1"
PREMATCHED_MODEL = f"{_RELEASE}/prematch_g_02500000.pt"
"""The vocoder trained on matched features, the default."""
PLAIN_MODEL = f"{_RELEASE}/g_02500000.pt"
"""The vocoder trained on unmatched features."""
ENCODER_PIN = f"url:{_RELEASE}/WavLM-Large.pt#sha256=6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f"
"""WavLM-Large, under both vocoders."""


@task(name="audio.convert_voice", version="1", kind="transform", data_sources=(SETTINGS_SOURCE,))
class ConvertVoice:
    """Give the speech of `source` in the voice of `references`, recordings of one other speaker.

    `converted` has the length, rate, and clock of `source`. It is made speech in another person's voice: ask that
    person first. Words, timing, and emotion may differ from those of `source`.
    """

    inputs = {"source": Audio, "references": list[Audio]}
    outputs = {"converted": Audio}


class KnnVcParams(BackendParams):
    """Backend params of `knn-vc`."""

    neighbours: int = Field(
        default_factory=lambda: packaged()["neighbours"],
        ge=1,
        description="The nearest reference frames averaged for each source frame.",
        examples=[8],
    )


@backend(
    task="audio.convert_voice",
    models=(PREMATCHED_MODEL, PLAIN_MODEL),
    companions=(Companion(role=ENCODER, model=ENCODER_PIN),),
    params=KnnVcParams,
    worker=WORKER_MODULE,
    audio_channels=1,
    audio_rate=EXPECTED_RATE,
    min_input_ns=MIN_INPUT_NS,
    data_sources=(SETTINGS_SOURCE,),
    **{**TRANSFORMERS_HOST, "name": "knn-vc"},
)
class KnnVc:
    """kNN voice conversion: WavLM features of the source, matched in the references, made sound by HiFi-GAN."""
