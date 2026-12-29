"""The example of `signal.above_background`, run as it is on its page."""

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


def _rows(results: Any, name: str) -> Intervals:  # noqa: ANN401 - the example's `ResultSet`
    found = from_wire_form(results.outputs(name)["rec"])
    assert isinstance(found, Intervals)
    return found


def _recording() -> numpy.ndarray:
    """Return 12 s: noise 20 dB louder from 6 s, a tone in each part, and two knocks in the first and one in a tone.

    The end of another knock is at the start: the recording began in it.
    """
    noise = numpy.random.default_rng(0).normal(0.0, 1.0, 12 * RATE)
    noise[: 6 * RATE] *= 1e-3
    noise[6 * RATE :] *= 1e-2
    times = numpy.arange(noise.size) / RATE
    loudness = numpy.interp(times, [3.0, 3.02, 3.98, 4.0, 9.0, 9.02, 9.98, 10.0], [0, 1, 1, 0, 0, 1, 1, 0])
    sound = noise + 0.2 * loudness * numpy.sin(2 * numpy.pi * 300 * times)
    decay = numpy.arange(int(0.03 * RATE)) / RATE
    for at in (1.0, 5.0, 9.5):
        first = int(at * RATE)
        sound[first : first + decay.size] += 0.5 * numpy.exp(-300 * decay) * numpy.sin(2 * numpy.pi * 1500 * decay)
    late = decay[int(0.005 * RATE) :]
    sound[: late.size] += 0.5 * numpy.exp(-300 * late) * numpy.sin(2 * numpy.pi * 1500 * late)
    return sound


@pytest.mark.contract
def test_the_example_measures_the_sounds_and_finds_the_knocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same tone stands out 20 dB less in the louder noise, and the three whole knocks are found."""
    soundfile.write(tmp_path / "rec.wav", _recording(), RATE, subtype="FLOAT")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))

    names: dict[str, Any] = {}
    with served(tmp_path / "pool") as (session, _), sl.use(pool=session, execution=session.profile):
        exec(CODE_EXAMPLES["signal.above_background"], names)  # noqa: S102 - the text of our own page
    results = names["results"]

    assert not results.failures, results.failures
    knocks = _rows(results, "knocks")
    assert knocks.start_ns / 1e9 == pytest.approx([1.0, 5.0, 9.5], abs=0.01)
    heights = _rows(results, "heights")
    assert heights.values is not None
    highest = dict(zip(heights.start_ns.tolist(), heights.values[:, heights.value_names.index("highest")], strict=True))
    first, second = (max(v for at, v in highest.items() if abs(at / 1e9 - start) < 0.1) for start in (3.0, 9.0))
    assert first - second == pytest.approx(20.0, abs=1.5)
