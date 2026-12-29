"""DRAFT `voice_activity`: `pipelines.voice_activity` as a function."""

from typing import Any

from senselab_core.kernel.signals import Audio

import senselab as sl
from senselab.pipelines.voice_activity import LABEL, _rate


@sl.pipeline
def voice_activity(audio: Audio, *, model: str | None = None) -> Any:  # noqa: ANN401
    """Return where a recording of any channels and rate holds a voice, by the diarization `model`."""
    mono = sl.signal.Channels(op="mean").named("mono")(series=audio)
    resampled = sl.signal.Resample(target_rate=_rate()).named("rate")(series=mono.channels)
    turns = sl.audio.diarize(resampled.series, model=model)
    return {"voice": sl.signal.spans([turns.turns], op="union", label=LABEL).spans}
