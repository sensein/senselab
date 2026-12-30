"""What a task gives of a clip holds nothing of the clip's file that is not in the task's key."""

from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab.signal.tasks import crop_video
from senselab.video.tile_rows import BOX
from senselab_core.kernel.declare import BackendSpec
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime import clips
from senselab_core.runtime.call import packaged
from senselab_core.testing.contracts import probe_request, stub_worker
from senselab_core.testing.synth_video import synth_video
from senselab_core.testing.wire_inputs import AUDIO_RATE, WIRE_INPUTS
from senselab_worker.faults import UnsupportedInput

REGISTRY = packaged().registry
CLIPS = {"Video", "list[Video]"}
"""The types of the ports a clip is given to."""
WATCHERS = [
    backend
    for task in REGISTRY.tasks()
    for backend in REGISTRY.backends(task.name)
    if CLIPS & set(backend.inputs_for(task).values())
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
    clock = clip["anchor"]["clock_id"]
    start = _spans(200_000_000, clock)
    sound = wire_form(Audio.from_array(numpy.zeros((1, AUDIO_RATE), numpy.float32), AUDIO_RATE))
    sound = {**sound, "anchor": {**sound["anchor"], "clock_id": clock}}
    box = {"value_names": BOX, "value_units": ("px",) * len(BOX), "values": numpy.array([[1.0, 1.0, 4.0, 4.0]])}
    face = {
        "value_names": tuple(f"face_{side}" for side in BOX) + ("track",),
        "value_units": ("px",) * len(BOX) + ("1",),
        "values": numpy.array([[1.0, 1.0, 4.0, 4.0, 0.0]]),
    }
    fit = {"spans": start, "tiles": start, "boxes": {**start, **box}, "faces": {**start, **face}, "audio": sound}
    ports = backend.inputs_for(REGISTRY.spec(backend.task))
    held = {"Video": clip, "list[Video]": [clip]}
    return {p: held.get(k) or fit.get(p) or WIRE_INPUTS[k]("one", p) for p, k in ports.items()}


@pytest.mark.contract
@pytest.mark.parametrize("backend", WATCHERS, ids=lambda b: f"{b.task}-{b.name}")
def test_two_clips_of_one_key_give_one_result(backend: BackendSpec, tmp_path: Path) -> None:
    """Clips of equal frames and span from two files give equal outputs, unless the file is keyed or clips are refused.

    An output that names the clip's file differs.
    """
    given = [_clip(tmp_path / f"{frames}.avi", frames) for frames in (12, 20)]
    assert given[0]["identity"] == given[1]["identity"] and given[0]["stamp"] != given[1]["stamp"]
    task = REGISTRY.spec(backend.task)
    inputs = [_inputs(backend, clip) for clip in given]
    if not backend.reads_clips:
        with pytest.raises(UnsupportedInput, match="does not read clips"):
            clips.refuse_unread(backend, inputs[0])
        return
    with stub_worker(backend, tmp_path) as worker:
        [first], [second] = (worker.run([{"id": "a", "inputs": i}], probe_request(task, backend)) for i in inputs)
    keyed = any(kind in CLIPS and port in task.source_keyed for port, kind in backend.inputs_for(task).items())
    assert (str(first["outputs"]) == str(second["outputs"])) != keyed
