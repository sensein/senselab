"""DRAFT `mask_all`: several models hear a recording, and what any of them finds is masked."""

from typing import Any

from senselab_core.kernel.signals import Audio

import senselab as sl
from senselab.audio.tasks.redact.mask import Fill
from senselab.pipelines.draft.speech_pii import PACKAGED
from senselab.pipelines.speech_pii import _model


@sl.pipeline
def mask_all(  # noqa: PLR0913 - its settings
    audio: Audio,
    *,
    pad_s: float = PACKAGED["pad_s"],
    expand_to_neighbors: bool = PACKAGED["expand_to_neighbors"],
    mask_doubtful_times: bool = PACKAGED["mask_doubtful_times"],
    fill: Fill = PACKAGED["fill"],
    bleep_hz: float | None = None,
    recognizers: tuple[str, ...] | str = ("openai/whisper-large-v3-turbo", "Qwen/Qwen3-ASR-1.7B"),
) -> Any:  # noqa: ANN401
    """Return where a recording has identifying speech by the transcript of any of the `recognizers`."""
    masks = []
    for model in (recognizers,) if isinstance(recognizers, str) else recognizers:
        pinned, _ = _model(model, "recognizers", "draft.mask_all")
        heard = sl.audio.speech_to_text(audio, model=pinned, timestamps="segment")
        found = sl.text.pii_spans(heard.transcript)
        masked = sl.audio.redact(
            audio,
            found.spans,
            heard.transcript,
            fill=fill,
            bleep_hz=bleep_hz,
            pad_s=pad_s,
            expand_to_neighbors=expand_to_neighbors,
            mask_doubtful_times=mask_doubtful_times,
        )
        masks.append(masked.masked)
    return {"masked": sl.signal.spans(masks, op="union").spans}
