"""The pipeline in the example of `signal.select_rows`, run as it is on its page."""

from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from senselab._api.information.types import CODE_EXAMPLES
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.testing.pools import served

import senselab as sl

RATE = 16_000


@pytest.mark.contract
def test_the_example_keeps_the_loud_sound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Of a sound 34 dB above the noise and one 54 dB above it, the rule of the example keeps the second."""
    times = numpy.arange(6 * RATE) / RATE
    loudness = numpy.interp(times, [1.0, 1.1, 1.9, 2.0, 4.0, 4.1, 4.9, 5.0], [0, 0.007, 0.007, 0, 0, 0.7, 0.7, 0])
    noise = numpy.random.default_rng(0).normal(0.0, 1e-4, times.size)
    sound = noise + loudness * numpy.sin(2 * numpy.pi * 200 * times)
    soundfile.write(tmp_path / "rec.wav", sound, RATE, subtype="FLOAT")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))

    pipeline, _, _by_label = CODE_EXAMPLES["signal.select_rows"].partition("# By label")
    names: dict[str, Any] = {}
    with served(tmp_path / "pool") as (session, _), sl.use(pool=session, execution=session.profile):
        exec(pipeline, names)  # noqa: S102 - the text of our own page
    results = names["results"]

    assert not results.failures, results.failures
    sounds, loud = (from_wire_form(results.outputs(name)["rec"]) for name in ("sounds", "loud"))
    assert isinstance(sounds, Intervals) and isinstance(loud, Intervals)
    assert sounds.start_ns / 1e9 == pytest.approx([1.0, 4.0], abs=0.1)
    assert loud.start_ns.tolist() == sounds.start_ns.tolist()[1:] and loud.value_names == ("peak", "rise_s")
