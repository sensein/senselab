"""A clip is keyed by its picture frames, so what a task gives of one holds nothing else of the file it is cut from."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.signal.tasks import crop_video
from senselab_core.kernel.declare import BackendSpec
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.call import packaged
from senselab_core.testing.contracts import AUDIO_RATE, WIRE_INPUTS, probe_request, stub_worker
from senselab_core.testing.synth_video import synth_video

REGISTRY = packaged().registry
WATCHERS = [
    backend
    for task in REGISTRY.tasks()
    for backend in REGISTRY.backends(task.name)
    if "Video" in backend.inputs_for(task).values()
]


def _spans(end_ns: int, clock: str) -> dict[str, Any]:
    ends = (numpy.zeros(1, numpy.int64), numpy.full(1, end_ns, numpy.int64))
    return wire_form(Intervals(start_ns=ends[0], end_ns=ends[1], label=["a"], clock_id=clock, time_step_ns=1))


def _clip(path: Path, frames: int) -> dict[str, Any]:
    """Return the clip of the first 0.4 s of a new file at `path` of `frames` frames, as `signal.crop` cuts it."""
    video = synth_video(path, frames=frames)
    inputs = {"series": wire_form(video), "spans": _spans(400_000_000, video.anchor.clock_id)}
    params = {"pad_s": 0.0, "backend_params": {}}
    [cut] = crop_video.handle(crop_video.load({"stub": True}), [{"id": "a", "inputs": inputs}], params)
    assert "outputs" in cut, cut
    [clip] = cut["outputs"]["clips"]
    return {**clip, "stamp": wire_form(video)["stamp"]}


def _inputs(backend: BackendSpec, clip: dict[str, Any]) -> dict[str, Any]:
    """Return the inputs of an item of `clip`, those beside it as the contract tests make them where they fit it."""
    sound = Audio.from_array(numpy.zeros((1, AUDIO_RATE), numpy.float32), AUDIO_RATE)
    fit = {"spans": _spans(200_000_000, clip["anchor"]["clock_id"]), "audio": wire_form(sound)}
    ports = backend.inputs_for(REGISTRY.spec(backend.task))
    return {p: clip if kind == "Video" else fit.get(p) or WIRE_INPUTS[kind]("one", p) for p, kind in ports.items()}


def _content(form: object) -> object:
    """Return `form` without the file a video value is read from: its identity stays."""
    if isinstance(form, dict):
        return {k: _content(v) for k, v in form.items() if not ("frames_root" in form and k in {"source", "stamp"})}
    return [_content(v) for v in form] if isinstance(form, list) else form


@pytest.mark.contract
@pytest.mark.parametrize("backend", WATCHERS, ids=lambda b: f"{b.task}-{b.name}")
def test_two_clips_of_one_key_give_one_result(backend: BackendSpec, tmp_path: Path) -> None:
    """Clips of equal frames and span from two files that differ elsewhere give equal outputs, or are refused."""
    clips = [_clip(tmp_path / f"{frames}.avi", frames) for frames in (12, 20)]
    assert clips[0]["identity"] == clips[1]["identity"] and clips[0]["stamp"] != clips[1]["stamp"]
    request = probe_request(REGISTRY.spec(backend.task), backend)
    with stub_worker(backend, tmp_path) as worker:
        [first], [second] = (worker.run([{"id": "a", "inputs": _inputs(backend, clip)}], request) for clip in clips)
    if "error" in first:
        assert first["error"]["type"] == second["error"]["type"] == "UnsupportedInput", first
        assert "clip" in first["error"]["message"]
    else:
        assert str(_content(first["outputs"])) == str(_content(second["outputs"]))
