"""DRAFT `speech_pii`: `pipelines.speech_pii` as a function."""

from typing import Any

from senselab_core.kernel.media import Video

import senselab as sl
from senselab.audio.tasks.redact.fill import Fill
from senselab.pipelines.speech_pii import (
    _diarizer,
    _masked,
    _model,
    _rate,
    _refuse_replacing,
    packaged_settings,
)

PACKAGED = packaged_settings()


@sl.pipeline
def speech_pii(  # noqa: PLR0913 - its settings
    video: Video,
    *,
    pad_s: float = PACKAGED["pad_s"],
    expand_to_neighbors: bool = PACKAGED["expand_to_neighbors"],
    mask_doubtful_times: bool = PACKAGED["mask_doubtful_times"],
    mask_unwritten: str = PACKAGED["mask_unwritten"],
    unwritten_margin_s: float = PACKAGED["unwritten_margin_s"],
    fill: Fill = PACKAGED["fill"],
    bleep_hz: float | None = None,
    language: str | None = None,
    family: str | None = None,
    asr_model: str | None = None,
    align_model: str = PACKAGED["align_model"],
    diarize_model: str = PACKAGED["diarize_model"],
) -> Any:  # noqa: ANN401
    """Return a video's sound with the identifying speech masked, where it was masked, and what was found in what.

    It also returns `gaps`, where someone speaks and no word was written, and `overlaps`, where several speak at once.
    `mask_unwritten` (`gaps`, `overlaps`, `both`, or `none`) says which of them are masked too; with `none` no diarizer
    runs, both are absent, and such speech stays audible.

    Each mask runs from the end of the word before to the start of the word after (`expand_to_neighbors`), grows by
    `pad_s`, and is silence, or by `fill="bleep"` a tone at `bleep_hz`. With `mask_doubtful_times` it is wider where the
    times of the segments cannot be right, and covers speech in no segment.
    """
    asr, asr_id = _model(asr_model, "asr_model")
    align, align_id = _model(align_model, "align_model")
    _refuse_replacing(align_id)
    diarize, _ = _model(diarize_model, "diarize_model")
    ports = _masked(mask_unwritten)
    sound = sl.multimodal.demux(video)
    mono = sl.signal.Channels(op="mean").named("mono")(series=sound.audio)
    resampled = sl.signal.Resample(target_rate=_rate(asr_id, align_id)).named("rate")(series=mono.channels)
    transcribe = sl.audio.SpeechToText(asr, language=language, timestamps="segment").named("asr")
    heard = transcribe(audio=resampled.series)
    placed = sl.audio.align(resampled.series, heard.transcript, model=align, language=language)
    found = sl.text.PiiSpans(family=family).named("pii")(text=placed.transcript)
    masked = sl.audio.redact(
        sound.audio,
        found.spans,
        placed.transcript,
        expand_to_neighbors=expand_to_neighbors,
        mask_doubtful_times=mask_doubtful_times,
        pad_s=pad_s,
        fill=fill,
        bleep_hz=bleep_hz,
    )
    if ports:
        turns = _diarizer(diarize).named("turns")(audio=resampled.series)
        compare = sl.audio.UnwrittenSpeech(margin_s=unwritten_margin_s).named("unwritten")
        listed = compare(turns=turns.turns, transcript=placed.transcript)
        gaps, overlaps = listed.gaps, listed.overlaps
        spans = [masked.masked, *(getattr(listed, port) for port in ports)]
        silence = sl.audio.MaskSpans(pad_s=0.0, fill=fill, bleep_hz=bleep_hz).named("mask")
        masked = silence(audio=sound.audio, spans=spans)
    else:
        gaps = overlaps = sl.signal.NotRequested().named("unwritten")(recording=sound.audio).rows
    return {
        "audio": masked.audio,
        "masked": masked.masked,
        "spans": found.spans,
        "transcript": placed.transcript,
        "gaps": gaps,
        "overlaps": overlaps,
    }
