"""The example of `signal.track_movement`, run as it is on its page, with a stand-in for the pitch model."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from api_test import _this_interpreter
from packaged_stub_fixture import UNMODELED
from senselab._api.information.types import CODE_EXAMPLES
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.declare import REGISTRY, Registry
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.testing.pools import served
from senselab_core.testing.workers import mit_lock_records, on_devices

import senselab as sl

RATE = 16_000


@pytest.fixture
def pitch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run `audio.voice_features` on the pitch of `canned_pitch_fixture`, and every other tool as it is."""
    registry = Registry()
    for task in REGISTRY.tasks():
        registry.add_task(task)
        for backend in REGISTRY.backends(task.name):
            stood = task.name == "audio.voice_features"
            canned = on_devices(backend, ("cpu",), **UNMODELED, worker="canned_pitch_fixture") if stood else backend
            registry.add_backend(canned)
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    try:
        with served(tmp_path / "pool") as (session, _), sl.use(pool=session, execution=session.profile):
            yield
    finally:
        use_packaged(previous)


def _rows(results: Any, name: str) -> Intervals:  # noqa: ANN401 - the example's `ResultSet`
    found = from_wire_form(results.outputs(name)["rec"])
    assert isinstance(found, Intervals)
    return found


@pytest.mark.contract
@pytest.mark.usefixtures("pitch")
def test_the_example_finds_the_holds_the_break_and_the_glide(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tone from 1 to 2.5 s and from 3 to 4.5 s in faint noise: two holds, a break, and 4 semitones a second."""
    times = numpy.arange(int(5.5 * RATE)) / RATE
    sounds = ((times >= 1) & (times < 2.5)) | ((times >= 3) & (times < 4.5))
    noise = numpy.random.default_rng(0).normal(0.0, 1e-3, times.size)
    tone = 0.3 * numpy.sin(2 * numpy.pi * 200 * times) * sounds
    soundfile.write(tmp_path / "rec.wav", tone + noise, RATE, subtype="FLOAT")
    monkeypatch.chdir(tmp_path)

    names: dict[str, Any] = {}
    exec(CODE_EXAMPLES["signal.track_movement"], names)  # noqa: S102 - the text of our own page
    results = names["results"]

    assert not results.failures, results.failures
    for name, edges in (("holds", [(1.0, 2.5), (3.0, 4.5)]), ("breaks", [(2.5, 3.0)])):
        found = _rows(results, name)
        seconds = numpy.stack([found.start_ns, found.end_ns], axis=1) / 1e9
        assert seconds == pytest.approx(numpy.array(edges), abs=0.05), name
    moves, rests = _rows(results, "movement"), _rows(results, "readings")
    assert moves.values is not None and rests.values is not None
    by_name = dict(zip(moves.value_names, moves.values.T, strict=True))
    # Smoothing takes a little off each end of a glide.
    assert by_name["rise"] == pytest.approx([6.0, 6.0], abs=0.2)
    assert by_name["fall"].tolist() == [0.0, 0.0]
    assert (rests.values[:, 0] > 0.95).all()
