"""DRAFT `clips`: a tool run on each piece of a recording."""

from typing import Any

from senselab_core.kernel.signals import Audio

import senselab as sl


@sl.pipeline
def clips(audio: Audio, *, model: str | None = None) -> Any:  # noqa: ANN401
    """Return who speaks in each turn of a recording: its turns are cut out, diarized again, and put back in place."""
    turns = sl.audio.Diarize(model).named("turns")(audio=audio)
    cut = sl.signal.Crop()(series=audio, spans=turns.turns)
    heard = sl.audio.Diarize(model).named("heard")(audio=sl.each(cut.clips))
    return {"placed": sl.signal.Place()(elements=sl.gather(heard.turns), spans=cut.extents).placed}
