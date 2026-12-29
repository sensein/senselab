"""`signal.stack` and `signal.mix` take sample 0 of every recording as one instant: known starts apart are refused."""

import platform
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy
import pytest
import soundfile
from senselab._api.call import ApiError
from senselab_core.kernel.dataset import Dataset, Record, StoredInput
from senselab_core.kernel.declare import REGISTRY, BackendSpec
from senselab_core.kernel.pipeline import Gathered, Port
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.call import Packaged, Result, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.results import ResultSet
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

pytestmark = [pytest.mark.contract, pytest.mark.usefixtures("own_store")]

RATE = 44_100.0
S = 1_000_000_000
STEP = 22_676
"""One sample at `RATE`, in ns."""
TASKS = pytest.mark.parametrize("task", [sl.signal.Stack(), sl.signal.Mix()], ids=["stack", "mix"])
Task = sl.signal.Stack | sl.signal.Mix


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)


@pytest.fixture
def own_store(tmp_path: Path) -> Iterator[None]:
    """A store of the test's own, on this tree's workers."""
    previous = use_packaged(Packaged(Catalogue(entries=()), _this_interpreter, REGISTRY, mit_lock_records))
    with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path / "store"):
        yield
    use_packaged(previous)


def _audio(seed: int, start_ns: int | None, seconds: float = 0.01) -> Audio:
    samples = numpy.random.default_rng(seed).uniform(-0.4, 0.4, (1, round(seconds * RATE))).astype(numpy.float32)
    made = Audio.from_array(samples, RATE)
    return made.model_copy(update={"anchor": TimeAnchor(clock_id=f"device{seed}", absolute_start_ns=start_ns)})


def _combined(task: Task, *series: Audio | Path) -> Result:
    return task(series=list(series))


def _in_a_pipeline(task: Task, *series: Audio) -> ResultSet:
    """Combine what a step gives for each record of a person, which the task reads from the store."""
    pipeline = sl.Pipeline("starts")
    audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
    mono = pipeline.add(sl.signal.Channels(op="mean"), series=audio)
    made = pipeline.add(task, series=mono.out.channels, over="person")
    pipeline.output(made=getattr(made.out, next(iter(task.spec.outputs))))
    records = [{"id": f"r{i}", "entities": {"person": "p1"}, "inputs": {"audio": s}} for i, s in enumerate(series)]
    return sl.run(pipeline, sl.Dataset.from_records(records))


@TASKS
def test_recordings_that_start_apart_are_refused(task: Task) -> None:
    """The message says which, by how much, and what makes them start together."""
    with pytest.raises(ApiError, match=r"value 1 .* starts 4 s after value 0.*signal\.crop"):
        _combined(task, _audio(1, 5 * S), _audio(2, 9 * S))


@TASKS
def test_two_clips_of_one_recording_are_refused(task: Task) -> None:
    """The start of a clip is that of its recording and the time it was cut at."""
    whole = _audio(1, 5 * S, seconds=0.3)
    spans = Intervals(
        start_ns=[0, S // 5], end_ns=[S // 10, 3 * S // 10], label=["a", "b"], clock_id="device1", time_step_ns=1
    )
    clips = sl.signal.crop(whole, spans).outputs["clips"]
    assert isinstance(clips, list)
    with pytest.raises(ApiError, match=r"value 1 .* starts 0\.2 s after value 0"):
        _combined(task, *clips)


@TASKS
@pytest.mark.parametrize(
    "starts",
    [(5 * S, 5 * S + STEP // 2), (5 * S, None), (None, 5 * S), (None, None)],
    ids=["half-a-sample", "second-unknown", "first-unknown", "unknown"],
)
def test_starts_that_agree_or_are_not_known_are_taken(task: Task, starts: tuple[int | None, int | None]) -> None:
    """An unknown start says nothing against sample 0 being one instant."""
    given = [_audio(i, start) for i, start in enumerate(starts, start=1)]
    assert _combined(task, *given).outputs
    assert not _in_a_pipeline(task, *given).failures


@TASKS
def test_more_than_half_a_sample_is_apart(task: Task) -> None:
    """The nearest sample to the start is then another one."""
    with pytest.raises(ApiError, match="starts .* after value 0"):
        _combined(task, _audio(1, 5 * S), _audio(2, 5 * S + STEP // 2 + 1))


@TASKS
def test_two_files_are_taken(task: Task, tmp_path: Path) -> None:
    """A file says no start."""
    files = [tmp_path / "a.wav", tmp_path / "b.wav"]
    for level, file in enumerate(files, start=1):
        soundfile.write(file, numpy.full(441, level / 10), 44_100)
    assert _combined(task, *files).outputs


@TASKS
def test_in_a_pipeline_they_are_refused_also_when_the_same_sound_was_combined_before(task: Task) -> None:
    """A stored result holds no time of the run, so it is not given for recordings that start apart."""
    assert not _in_a_pipeline(task, _audio(1, 5 * S), _audio(2, 5 * S)).failures
    results = _in_a_pipeline(task, _audio(1, 5 * S), _audio(2, 9 * S))
    [failure] = results.failures
    assert "value 1" in str(failure) and "starts 4 s after value 0" in str(failure), failure


def _clips_of(starts: Sequence[float], length_s: float = 0.01) -> tuple[Audio, Intervals]:
    """Return a recording that starts at 5 s and the spans of its clips, `length_s` each, from each of `starts`."""
    begin = [round(s * S) for s in starts]
    end = [b + round(length_s * S) for b in begin]
    spans = Intervals(start_ns=begin, end_ns=end, label=["clip"] * len(begin), clock_id="device1", time_step_ns=1)
    return _audio(1, 5 * S, seconds=max(starts) + 2 * length_s), spans


def _cropping() -> tuple[sl.Pipeline, Port]:
    """Return a pipeline that cuts the clips of each record, and the port that gives them."""
    pipeline = sl.Pipeline("clips")
    series = pipeline.map(pipeline.input("audio", "list[Audio]"))
    cut = pipeline.add(sl.signal.Crop(), series=series, spans=pipeline.map(pipeline.input("spans", "list[Intervals]")))
    return pipeline, cut.out.clips


def _record(starts: Sequence[float]) -> Dataset:
    audio, spans = _clips_of(starts)
    return sl.Dataset.from_records(
        [{"id": "r", "entities": {"person": "p1"}, "inputs": {"audio": audio, "spans": spans}}]
    )


def _crop_and_combine(task: Task, starts: Sequence[float], *, gather: bool, over: str | None) -> ResultSet:
    """Cut clips in one step and combine them in the next: the list as it is, or gathered clip by clip."""
    pipeline, cut = _cropping()
    clips: Port | Gathered = cut
    if gather:
        clips = pipeline.gather(pipeline.add(sl.signal.Channels(op="mean"), series=pipeline.map(cut)).out.channels)
    made = pipeline.add(task, series=clips, over=over)
    pipeline.output(made=getattr(made.out, next(iter(task.spec.outputs))))
    return sl.run(pipeline, _record(starts))


@TASKS
@pytest.mark.parametrize(
    ("gather", "over"), [(False, None), (True, None), (True, "person")], ids=["list", "gather", "over"]
)
def test_clips_cut_apart_in_one_step_are_refused_in_the_next(task: Task, gather: bool, over: str | None) -> None:
    """A list keeps the start of each of its clips however it is handed on; clips that start together are taken."""
    assert not _crop_and_combine(task, (0.1, 0.1), gather=gather, over=over).failures
    [failure] = _crop_and_combine(task, (0.0, 0.2), gather=gather, over=over).failures
    assert "value 1" in str(failure) and "starts 0.2 s after value 0" in str(failure), failure


@TASKS
def test_clips_a_run_stored_are_refused_in_a_later_run(task: Task) -> None:
    """`results.stored` names a list and hands on the start of each of its clips."""

    def later(starts: Sequence[float]) -> ResultSet:
        pipeline, clips = _cropping()
        pipeline.output(clips=clips)
        named = sl.run(pipeline, _record(starts)).stored("clips")["r"]
        assert isinstance(named, StoredInput)
        return sl.run(task, RecordSet([Record(id="r", inputs={"series": named})]))

    assert not later((0.1, 0.1)).failures
    [failure] = later((0.0, 0.2)).failures
    assert "starts 0.2 s after value 0" in str(failure), failure
