"""Backends `whisper-child-adult` and `vtc` of `audio.speaker_roles`, in the host env."""

from typing import Any

from senselab_core.kernel.declare import backend

from senselab.audio.tasks.speaker_roles import api, vtc, whisper_child_adult  # noqa: F401 - `api` declares the task
from senselab.audio.tasks.speaker_roles.settings import SETTINGS_FILE
from senselab.audio.tasks.speaker_roles.windows import EXPECTED_RATE, STEP_NS
from senselab.transformers_host import TRANSFORMERS_HOST

_ALIKE: dict[str, Any] = {
    **TRANSFORMERS_HOST,
    "task": "audio.speaker_roles",
    "min_input_ns": STEP_NS,
    "audio_channels": 1,
    "audio_rate": EXPECTED_RATE,
    "data_sources": (SETTINGS_FILE,),
}


@backend(
    models=(whisper_child_adult.MODEL_ID,),
    params=whisper_child_adult.WhisperChildAdultParams,
    worker=whisper_child_adult.WORKER_MODULE,
    **{**_ALIKE, "name": "whisper-child-adult"},
)
class WhisperChildAdult:
    """The whisper-child-adult model: silence, child, adult, or both in each 20 ms, heard in windows of 10 s."""


@backend(
    models=(vtc.MODEL_ID,),
    params=vtc.VtcParams,
    worker=vtc.WORKER_MODULE,
    **{**_ALIKE, "name": "vtc"},
)
class Vtc:
    """VTC 2.1: the child who wears the recorder, another child, a man, and a woman, each on its own in each 20 ms.

    It was made for day-long home recordings of children up to about 5 years. Its terms forbid commercial use and
    surveillance, and it was not validated for clinical use.
    """
