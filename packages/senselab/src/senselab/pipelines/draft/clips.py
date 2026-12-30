"""DRAFT `clips`: a tool run on each piece of a recording."""

from typing import Any

from senselab_core.kernel.signals import Audio

import senselab as sl


@sl.pipeline
def clips(audio: Audio, *, model: str | None = None) -> Any:  # noqa: ANN401
    """Return who speaks in each turn of a recording: its turns are cut out, diarized again, and put back in place."""
    turns = sl.audio.diarize(audio, model=model)
    cut = sl.signal.crop(audio, turns.turns)
    heard = sl.audio.diarize(sl.each(cut.clips), model=model)
    return {"placed": sl.signal.place(sl.gather(heard.turns), cut.extents).placed}
