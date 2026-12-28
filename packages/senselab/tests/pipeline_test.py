"""Function pipelines: `@sl.pipeline`, `each`, `gather`, `route`, and `sl.run` and `sl.plan` over them."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import native_stand_in_fixture as stand_in_backend
import numpy
import pytest
import soundfile
from api_test import _this_interpreter
from pydantic import create_model
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY, Env, Registry
from senselab_core.kernel.media import Video
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.call import Packaged, RunConfig, use_packaged
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.results import Output, ResultSet
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.pools import served
from senselab_core.testing.synth_video import synth_video
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

HOST = {"env": Env.host(), "worker": "canned_diarize_fixture", "worker_sources": {}, "devices": ("cpu",)}
HOST |= {"precision": {"cpu": "float32"}}
LAPTOP = {"devices": ["cpu"]}

pytestmark = pytest.mark.logic


@pytest.fixture
def stand_in(tmp_path: Path) -> Iterator[None]:
    """Run `audio.diarize` on the stub of its default model, with a store of its own."""
    registry = Registry()
    for task in REGISTRY.tasks():
        registry.add_task(task)
        for backend in REGISTRY.backends(task.name):
            stood = task.name == "audio.diarize"
            registry.add_backend(type(backend)(**{**dict(backend), **HOST}) if stood else backend)
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    try:
        with sl.use(execution=ExecutionProfile.load("laptop", LAPTOP), store=tmp_path / "store"):
            yield
    finally:
        warm.close_default_sessions()
        use_packaged(previous)


def _write(path: Path, channels: int, rate: int, seconds: int = 2) -> Path:
    times = numpy.arange(rate * seconds) / rate
    data = numpy.stack([0.3 * numpy.sin(2 * numpy.pi * (200 + 70 * c) * times) for c in range(channels)], axis=1)
    path.parent.mkdir(exist_ok=True)
    soundfile.write(path, data.astype(numpy.float32), rate, subtype="FLOAT")
    return path


@sl.pipeline
def spoken(audio: Audio, *, model: str | None = None) -> Any:  # noqa: ANN401
    """Where a recording holds a voice."""
    mono = sl.signal.Channels(op="mean").named("mono")(series=audio)
    rate = sl.signal.Resample(target_rate=16000).named("rate")(series=mono.channels)
    turns = sl.audio.Diarize(model).named("diarize")(audio=rate.series)
    return {"turns": turns.turns}


@pytest.mark.usefixtures("stand_in")
def test_a_pipeline_runs_on_one_file_like_a_tool(tmp_path: Path) -> None:
    """A call on a file gives a `Result`, its named output opened by name."""
    path = _write(tmp_path / "talk.wav", 2, 44_100)
    result = spoken(path)
    assert result.turns == result.outputs["turns"]
    assert result.turns
