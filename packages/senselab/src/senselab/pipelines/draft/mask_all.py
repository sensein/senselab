"""DRAFT `mask_all`: several models hear a recording, and what any of them finds is masked."""

from typing import Any

from senselab_core.kernel.signals import Audio

import senselab as sl
from senselab.audio.tasks.redact.mask import Fill
from senselab.pipelines.speech_pii import _model


@sl.pipeline
def mask_all(
    audio: Audio,
    *,
    pad_s: float,
    fill: Fill,
    bleep_hz: float | None = None,
    recognizers: tuple[str, ...] | str = ("openai/whisper-large-v3-turbo", "Qwen/Qwen3-ASR-1.7B"),
) -> Any:  # noqa: ANN401
    """Return where a recording has identifying speech by the transcript of any of the `recognizers`."""
    masks = []
    for model in (recognizers,) if isinstance(recognizers, str) else recognizers:
        pinned, _ = _model(model, "recognizers", "draft.mask_all")
        heard = sl.audio.SpeechToText(pinned, timestamps="segment").named("asr")(audio=audio)
        found = sl.text.PiiSpans().named("pii")(text=heard.transcript)
        redact = sl.audio.Redact(pad_s=pad_s, fill=fill, bleep_hz=bleep_hz)
        masks.append(redact(audio=audio, spans=found.spans, transcript=heard.transcript).masked)
    return {"masked": sl.signal.Spans(op="union")(spans=masks).spans}
