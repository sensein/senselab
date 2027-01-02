"""The spans part of the example of `audio.speech_probability`, run as it is on its page."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from api_test import _this_interpreter
from senselab._api.information.types import CODE_EXAMPLES
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.speech_probability.silero import CHUNK_SAMPLES, series_wire
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.testing.pools import served
from senselab_core.testing.workers import mit_lock_records

import senselab as sl


@pytest.mark.contract
def test_the_example_gives_the_spans_where_the_track_is_high(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunks 10 to 29 are high and stay high through a dip to 0.4, above the off level: one span of 32 ms steps."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    values = numpy.full(50, 0.1)
    values[10:30] = 0.9
    values[20] = 0.4
    audio = Audio.from_array(numpy.zeros((1, 50 * CHUNK_SAMPLES), dtype=numpy.float32), 16_000)
    track = from_wire_form(series_wire(values, CHUNK_SAMPLES, wire_form(audio)["anchor"]))
    _call, marker, spans_part = CODE_EXAMPLES["audio.speech_probability"].partition("# Spans of speech from the track.")
    assert marker
    names: dict[str, Any] = {"probability": track}
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, REGISTRY, mit_lock_records))
    try:
        with served(tmp_path / "pool") as (session, _), sl.use(pool=session, execution=session.profile):
            exec("import senselab as sl\n" + marker + spans_part, names)  # noqa: S102 - the text of our own page
    finally:
        use_packaged(previous)
    assert names["spans"].start_ns.tolist() == [10 * 32_000_000]
    assert names["spans"].end_ns.tolist() == [30 * 32_000_000]
