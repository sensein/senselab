"""A clip names its own file and has its sound, also when a clip of equal frames from another file was read before."""

from collections.abc import Iterator
from pathlib import Path

import numpy
import pytest
from api_test import _this_interpreter
from senselab._api.call import ApiError
from senselab._api.packaged import CATALOGUE
from senselab.video.tasks.localize_events.api import Label
from senselab_core.kernel.declare import REGISTRY, Env, Registry
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.runtime import clips
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.execution.events import terminal_events
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.synth_video import synth_video
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

pytestmark = pytest.mark.contract
STUBS = {("signal.crop", "pyav"): "stub_crop_fixture", ("multimodal.demux", "pyav"): "stub_demux_fixture"}
"""The worker that stands in for each backend, in this process."""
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
            worker = STUBS.get((task.name, backend.name))
            hosted: dict[str, object] = {"env": Env.host(), "worker": worker, "worker_sources": {}}
            registry.add_backend(type(backend)(**{**dict(backend), **hosted}) if worker else backend)
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    profile = ExecutionProfile.load(
        "laptop", {"devices": ["cpu"], "stack_preferences": {t: ["pyav"] for t, _ in STUBS}}
    )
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
    found = result.outputs["clips"]
    assert isinstance(found, list) and isinstance(clip := found[0], Video)
    return clip, bool(result.reused)


def test_a_clip_cut_again_is_of_its_own_file(given: list[Video]) -> None:
    """The second is computed, not the stored result of the first; asked again, each comes from the store."""
    pair = [_cut(video)[0] for video in given]
    assert pair[0].identity == pair[1].identity
    again = [_cut(clip) for clip in pair]
    assert [(c.source, c.stamp.content) for c, _ in again] == [(v.source, v.stamp.content) for v in given]
    assert [reused for _, reused in again] == [False, False]
    assert [_cut(clip) for clip in pair] == [(clip, True) for clip, _ in again]


def _sound(video: Video) -> tuple[numpy.ndarray, bool]:
    """Return the samples of `video`'s sound and whether they came from the store."""
    result = sl.multimodal.demux(video)
    audio = result.outputs["audio"]
    assert isinstance(audio, Audio)
    return audio.read(), bool(result.reused)


def test_the_sound_of_a_clip_is_that_of_its_own_file(given: list[Video]) -> None:
    """The two clips have equal pictures; the sound of the second is not the stored one of the first."""
    whole = [_sound(video)[0] for video in given]
    heard = [_sound(_cut(video)[0]) for video in given]
    assert [reused for _, reused in heard] == [False, False]
    for (part, _), sound in zip(heard, whole, strict=True):
        assert numpy.array_equal(part, sound[:, : part.shape[1]]) and part.size
    assert not numpy.array_equal(heard[0][0][:, :100], heard[1][0][:, :100])
    assert [_sound(_cut(video)[0])[1] for video in given] == [True, True]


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


def _still_windows(video: Video) -> list[Video]:
    """Return two windows of `video` as if every picture of it were the same."""
    windows = []
    for start in (0, 200_000_000):
        span = (start, start + 200_000_000)
        clips.record(video.stamp.content, span, "ab" * 32)
        form = video.model_dump(exclude={"identity", "anchor"}) | {"frames_root": "ab" * 32}
        clock = {"clock_id": Video.identity_of("", "ab" * 32), "absolute_start_ns": None}
        windows.append(
            Video.model_validate({**form, "span": {"start_ns": span[0], "end_ns": span[1]}, "anchor": clock})
        )
    return windows


def test_equal_windows_of_a_still_video_are_records_of_one_run_for_a_task_on_pictures(given: list[Video]) -> None:
    """A black screen gives many of them; each record has the one result."""
    rows = {str(i): {"video": clip} for i, clip in enumerate(_still_windows(given[0]))}
    manifest = sl.plan(sl.video.FrameMetrics(), sl.Dataset.from_mapping(rows)).manifest
    assert len(manifest.rows) == 2 and manifest.rows[0].inputs == manifest.rows[1].inputs


def test_clips_of_equal_frames_are_refused_as_records_for_a_task_that_reads_their_place(given: list[Video]) -> None:
    """A run holds one value per content: both records would be cut from, or heard at, the place of one of them."""
    pair = [_cut(video)[0] for video in given]
    rows = {str(i): {"series": clip, "spans": _span(clip)} for i, clip in enumerate(pair)}
    with pytest.raises(ApiError, match="equal frames from two files or two spans.*in one graph"):
        sl.signal.Crop().map(sl.Dataset.from_mapping(rows))
    noise = numpy.random.default_rng(0)
    heard = {
        str(i): {
            "video": clip,
            "audio": Audio.from_array(noise.random((1, 16_000), numpy.float32), 16_000).model_copy(
                update={"anchor": clip.anchor}
            ),
        }
        for i, clip in enumerate(_still_windows(given[0]))
    }
    task = sl.video.LocalizeEvents(instruction="List each x.", labels=(Label(name="x", definition="a sound"),))
    with pytest.raises(ApiError, match="equal frames from two files or two spans"):
        task.map(sl.Dataset.from_mapping(heard))
