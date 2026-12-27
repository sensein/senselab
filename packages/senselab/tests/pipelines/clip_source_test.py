"""A clip cut again names the file it is of, also when a clip of equal frames from another file was cut before."""

from collections.abc import Iterator
from pathlib import Path

import numpy
import pytest
from api_test import _this_interpreter
from senselab._api.call import ApiError
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.declare import REGISTRY, Env, Registry
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.execution.events import terminal_events
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.synth_video import synth_video
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

pytestmark = pytest.mark.contract
HOST = {"env": Env.host(), "worker": "stub_crop_fixture", "worker_sources": {}}
EQUAL_NS = 400_000_000
"""The end of the span the two videos have equal frames in."""


@pytest.fixture(autouse=True)
def stub_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Cut on the stub frames in this environment, with a store and a cache of its own."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    registry = Registry()
    for task in REGISTRY.tasks():
        registry.add_task(task)
        for backend in REGISTRY.backends(task.name):
            stood = (task.name, backend.name) == ("signal.crop", "pyav")
            registry.add_backend(type(backend)(**{**dict(backend), **HOST}) if stood else backend)
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    profile = ExecutionProfile.load("laptop", {"devices": ["cpu"], "stack_preferences": {"signal.crop": ["pyav"]}})
    try:
        with sl.use(execution=profile, store=tmp_path / "store"):
            yield
    finally:
        use_packaged(previous)


@pytest.fixture
def given(tmp_path: Path) -> list[Video]:
    """Two files of equal first frames and different length."""
    return [synth_video(tmp_path / f"{frames}.avi", frames=frames) for frames in (12, 20)]


def _span(video: Video, end_ns: int = EQUAL_NS) -> Intervals:
    ends = (numpy.zeros(1, numpy.int64), numpy.full(1, end_ns, numpy.int64))
    return Intervals(start_ns=ends[0], end_ns=ends[1], label=["a"], clock_id=video.anchor.clock_id, time_step_ns=1)


def _cut(video: Video) -> tuple[Video, bool]:
    """Return the first clip of `video`, of 0.4 s, and whether it came from the store."""
    result = sl.signal.crop(video, _span(video))
    clips = result.outputs["clips"]
    assert isinstance(clips, list) and isinstance(clip := clips[0], Video)
    return clip, bool(result.reused)


def test_a_clip_cut_again_is_of_its_own_file(given: list[Video]) -> None:
    """The second is computed, not the stored result of the first; asked again, each comes from the store."""
    clips = [_cut(video)[0] for video in given]
    assert clips[0].identity == clips[1].identity
    again = [_cut(clip) for clip in clips]
    assert [(c.source, c.stamp.content) for c, _ in again] == [(v.source, v.stamp.content) for v in given]
    assert [reused for _, reused in again] == [False, False]
    assert [_cut(clip) for clip in clips] == [(clip, True) for clip, _ in again]


def test_a_clip_cut_again_in_a_graph_is_computed_for_each_file(given: list[Video]) -> None:
    """The clip is on an edge of the graph; the run over the first video, asked again, computes nothing."""
    pipeline = sl.Pipeline("twice")
    video = pipeline.map(pipeline.input("v", "list[Video]"))
    span, part = pipeline.input("s", "Intervals"), pipeline.input("p", "Intervals")
    clip = pipeline.map(pipeline.add(sl.signal.Crop(), id="first", series=video, spans=span).out.clips)
    pipeline.add(sl.signal.Crop(), id="second", series=clip, spans=part)
    part_of = _span(_cut(given[0])[0])
    kinds = []
    for whole in (*given, given[0]):
        rows = sl.Dataset.from_mapping({"one": {"v": whole}})
        found = sl.run(pipeline, rows, inputs={"s": _span(whole), "p": part_of})
        assert found.run is not None and not found.failures
        ended = terminal_events(found.run.events(own=True))
        kinds.append({node: event.kind for (node, _), event in ended.items()}["second"])
    assert kinds == ["finished", "finished", "cache_hit"]


def test_clips_of_equal_frames_are_apart_in_one_run_only_for_a_task_that_reads_their_place(given: list[Video]) -> None:
    """A run holds one value per content: cut again, both would be of the first file; their pictures are the same."""
    clips = [_cut(video)[0] for video in given]
    rows = {str(i): {"series": clip, "spans": _span(clip)} for i, clip in enumerate(clips)}
    with pytest.raises(ApiError, match="equal frames from two files or two spans.*run them separately"):
        sl.signal.Crop().map(sl.Dataset.from_mapping(rows))
    pictures = sl.Dataset.from_mapping({str(i): {"video": clip} for i, clip in enumerate(clips)})
    assert len(sl.plan(sl.video.FrameMetrics(), pictures).manifest.rows) == 2
