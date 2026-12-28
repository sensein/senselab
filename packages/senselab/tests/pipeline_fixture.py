"""What the tests of function pipelines share: a stand-in for `audio.diarize`, recordings, and what a run did."""

from collections.abc import Iterator
from pathlib import Path

import numpy
import pytest
import soundfile
from api_test import _this_interpreter
from long_enough_fixture import BACKEND, LONG_ENOUGH
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.declare import REGISTRY, Env, Registry
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.results import ResultSet
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

HOST = {"env": Env.host(), "worker": "canned_diarize_fixture", "worker_sources": {}, "devices": ("cpu",)}
HOST |= {"precision": {"cpu": "float32"}}


@pytest.fixture
def stand_in(tmp_path: Path) -> Iterator[None]:
    """Run `audio.diarize` on the stub of its default model, and `test.long_enough`, with a store of their own."""
    registry = Registry()
    for task in REGISTRY.tasks():
        registry.add_task(task)
        for backend in REGISTRY.backends(task.name):
            stood = task.name == "audio.diarize"
            registry.add_backend(type(backend)(**{**dict(backend), **HOST}) if stood else backend)
    registry.add_task(LONG_ENOUGH)
    registry.add_backend(BACKEND)
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    try:
        with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path / "store"):
            yield
    finally:
        warm.close_default_sessions()
        use_packaged(previous)


def recording(path: Path, channels: int = 1, rate: int = 16_000, seconds: int = 2) -> Path:
    """Write a recording of tones to `path`, one tone for each channel, and return the path."""
    times = numpy.arange(rate * seconds) / rate
    data = numpy.stack([0.3 * numpy.sin(2 * numpy.pi * (200 + 70 * c) * times) for c in range(channels)], axis=1)
    path.parent.mkdir(exist_ok=True)
    soundfile.write(path, data.astype(numpy.float32), rate, subtype="FLOAT")
    return path


def keys(results: ResultSet) -> dict[tuple[str, tuple[int, ...]], str]:
    """Return the checksum of each job of the run, by step and element."""
    assert results.run is not None
    return {(e.job.node, e.job.element): str(e.key) for e in results.run.events() if e.job and e.key}


def ended(results: ResultSet) -> dict[str, str]:
    """Return how each step ended in this run: `finished`, or `cache_hit` when an earlier result was used."""
    assert results.run is not None and not results.failures
    return {e.job.node: e.kind for e in results.run.events(own=True) if e.job and e.kind in ("finished", "cache_hit")}
