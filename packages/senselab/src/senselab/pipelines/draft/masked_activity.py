"""DRAFT `masked_activity`: a pipeline made of two others."""

from typing import Any

from senselab_core.kernel.media import Video

import senselab as sl
from senselab.audio.tasks.redact.fill import Fill
from senselab.pipelines.draft.speech_pii import PACKAGED, speech_pii
from senselab.pipelines.draft.voice_activity import voice_activity


@sl.pipeline
def masked_activity(
    video: Video,
    *,
    pad_s: float = PACKAGED["pad_s"],
    fill: Fill = PACKAGED["fill"],
    bleep_hz: float | None = None,
    model: str | None = None,
) -> Any:  # noqa: ANN401
    """Mask the identifying speech of a video, and return where a voice, by diarization `model`, is left in it."""
    found = speech_pii(video, pad_s=pad_s, fill=fill, bleep_hz=bleep_hz)
    return {"audio": found.audio, "masked": found.masked, "voice": voice_activity(found.audio, model=model).voice}
