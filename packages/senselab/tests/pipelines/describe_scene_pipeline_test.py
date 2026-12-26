"""The frames of a recording described and placed on it by a run: a frame without a description keeps its place."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import canned_describer_fixture
import numpy
import pytest
import stub_crop_fixture
from api_test import TOY_CATALOGUE, _this_interpreter
from senselab.video.tasks.describe_scene.reply import SCENE_COLUMNS
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Env, Registry
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.execution.results import Output
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.synth_video import AVI_FPS, synth_video
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

STEP = 1_000_000_000 // AVI_FPS
FRAMES = 3


def _host(task: str, name: str, worker: str, **fields: Any) -> BackendSpec:  # noqa: ANN401 - the declaration's others
    return BackendSpec(
        task=task,
        name=name,
        version="1",
        stack=name,
        env=Env.host(),
        devices=("cpu",),
        batch_invariant=True,
        reads_clips=True,
        worker=worker,
        load_stub={},
        **fields,
    )


@pytest.fixture(autouse=True)
def stub_backends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """`signal.crop` cuts stub frames, `video.describe_scene` asks the canned describer, `signal.place` is its own."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    registry = Registry()
    for name in ("signal.crop", "video.describe_scene", "signal.place"):
        registry.add_task(REGISTRY.spec(name))
    registry.add_backend(_host("signal.crop", "stub", stub_crop_fixture.__name__, input_types={"series": "Video"}))
    registry.add_backend(_host("video.describe_scene", "canned", canned_describer_fixture.__name__))
    for backend in REGISTRY.backends("signal.place"):
        registry.add_backend(backend)
    previous = use_packaged(Packaged(TOY_CATALOGUE, _this_interpreter, registry, mit_lock_records))
    yield
    use_packaged(previous)


@pytest.mark.logic
def test_a_frame_without_a_valid_reply_is_placed_as_absent_between_its_neighbours(tmp_path: Path) -> None:
    """`gather` hands `signal.place` the absent element at its position: the others keep their own spans."""
    video = synth_video(tmp_path / "recording.avi", frames=FRAMES)
    starts = numpy.arange(FRAMES, dtype=numpy.int64) * STEP
    spans = Intervals(
        start_ns=starts,
        end_ns=starts + STEP,
        label=numpy.arange(FRAMES),
        clock_id=video.anchor.clock_id,
        time_step_ns=STEP,
    )
    pipeline = sl.Pipeline("scene")
    recording, given = pipeline.map(pipeline.input("video", "list[Video]")), pipeline.input("spans", "Intervals")
    clips = pipeline.add(sl.signal.Crop(), id="clips", series=recording, spans=given)
    seen = pipeline.add(sl.video.DescribeScene(), video=pipeline.map(clips.out.clips))
    placed = pipeline.add(sl.signal.Place(), elements=pipeline.gather(seen.out.scene), spans=clips.out.extents)
    pipeline.output(scene=placed.out.placed, undescribed=placed.out.absent)
    records = sl.Dataset.from_records([{"id": "a", "inputs": {"video": str(video.source)}}])
    with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path / "store"):
        ran = sl.plan(pipeline, records, inputs={"spans": spans}).run()
        assert ran.wait(60).done
        results = ran.results()
    assert not results.failures, results.failures
    [(_, output)] = results
    assert isinstance(output, Output)
    forms = [output.outputs[port] for port in ("scene", "undescribed")]
    scene, undescribed = (from_wire_form(form) for form in forms if isinstance(form, Mapping))
    assert isinstance(scene, Intervals) and isinstance(undescribed, Intervals)
    missing = canned_describer_fixture.UNREADABLE
    assert scene.start_ns.tolist() == [i * STEP for i in range(FRAMES) if i != missing]
    assert scene.value_names == SCENE_COLUMNS
    assert (undescribed.start_ns.tolist(), undescribed.end_ns.tolist()) == ([missing * STEP], [(missing + 1) * STEP])
    assert undescribed.label.tolist() == ["content:invalid-reply"]
