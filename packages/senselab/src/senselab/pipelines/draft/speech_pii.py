"""DRAFT `speech_pii`: `pipelines.speech_pii` as a function."""

from typing import Any

from senselab_core.kernel.media import Video

import senselab as sl
from senselab.audio.tasks.redact.mask import Fill
from senselab.pipelines.speech_pii import _model, _rate, _refuse_replacing, packaged_settings


@sl.pipeline
def speech_pii(  # noqa: PLR0913 - its settings
    video: Video,
    *,
    pad_s: float,
    fill: Fill,
    bleep_hz: float | None = None,
    language: str | None = None,
    family: str | None = None,
    asr_model: str | None = None,
    align_model: str | None = None,
) -> Any:  # noqa: ANN401
    """Return a video's sound with the identifying speech masked, where it was masked, and what was found in what.

    Each mask grows by `pad_s` and is silence, or by `fill="bleep"` a tone at `bleep_hz`.
    """
    asr, asr_id = _model(asr_model, "asr_model")
    align, align_id = _model(align_model or packaged_settings()["align_model"], "align_model")
    _refuse_replacing(align_id)
    sound = sl.multimodal.Demux()(video=video)
    mono = sl.signal.Channels(op="mean").named("mono")(series=sound.audio)
    resampled = sl.signal.Resample(target_rate=_rate(asr_id, align_id)).named("rate")(series=mono.channels)
    transcribe = sl.audio.SpeechToText(asr, language=language, timestamps="segment").named("asr")
    heard = transcribe(audio=resampled.series)
    placed = sl.audio.Align(align, language=language)(audio=resampled.series, transcript=heard.transcript)
    found = sl.text.PiiSpans(family=family).named("pii")(text=placed.transcript)
    redact = sl.audio.Redact(pad_s=pad_s, fill=fill, bleep_hz=bleep_hz)
    masked = redact(audio=sound.audio, spans=found.spans, transcript=placed.transcript)
    return {
        "audio": masked.audio,
        "masked": masked.masked,
        "spans": found.spans,
        "transcript": placed.transcript,
    }
