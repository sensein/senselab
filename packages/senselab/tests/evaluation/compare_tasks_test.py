"""`compare` with tools and metrics that run as tasks on the pool."""

import platform
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from senselab._api.call import ConfiguredTask
from senselab.evaluation import CompareSettings, Tool, compare
from senselab.evaluation.resampling import Resampling
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.results import Intervals, Transcript, TranscriptNode
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

pytestmark = pytest.mark.contract

TEXTS = {"r0": "red green blue pink", "r1": "oak elm", "r2": "salt rice"}
FEW = CompareSettings(intervals=Resampling(min_groups=2, draws=50))


class NoParams(TaskParams):
    """No params."""


TALK, GPU_TALK = (
    TaskSpec(
        name=name,
        version="1",
        kind="transform",
        inputs={"payload": "json"},
        outputs={"transcript": "Transcript"},
        params=NoParams,
    )
    for name in ("comparison_test.talk", "comparison_test.gpu_talk")
)


def _backend(spec: TaskSpec, stack: str, device: str, worker: str) -> BackendSpec:
    return BackendSpec(
        task=spec.name,
        name=f"talk-{device}-{stack}",
        version="1",
        stack=stack,
        env=Env.host(),
        devices=(device,),
        batch_invariant=True,
        worker=worker,
        load_stub={},
        requirements=("numpy",),
    )


TOYS = Registry()
for _spec in (TALK, GPU_TALK, *(REGISTRY.spec(name) for name in ("metrics.wer", "metrics.der"))):
    TOYS.add_task(_spec)
for _backend_spec in (
    _backend(TALK, "one", "cpu", "talker_fixture"),
    _backend(TALK, "two", "cpu", "zwei_talker_fixture"),
    _backend(GPU_TALK, "one", "cuda", "talker_fixture"),
    *(b for name in ("metrics.wer", "metrics.der") for b in REGISTRY.backends(name)),
):
    TOYS.add_backend(_backend_spec)


class Talk(ConfiguredTask):
    """`comparison_test.talk`."""

    name = TALK.name
    registry = TOYS

    def __init__(self) -> None:
        """Configure with nothing."""
        super().__init__(None, {}, None)


class GpuTalk(Talk):
    """`comparison_test.gpu_talk`, whose one backend needs a GPU."""

    name = GPU_TALK.name


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(sys.executable, platform.python_version(), "1" * 64, "2" * 64, None)


@pytest.fixture(autouse=True)
def toys(tmp_path: Path) -> Iterator[None]:
    """The executor reads the toy registry, opens envs as this interpreter, places on the CPU and stores afresh."""
    previous = use_packaged(Packaged(Catalogue(entries=()), _this_interpreter, TOYS, mit_lock_records))
    with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path / "store"):
        yield
    use_packaged(previous)


def _said(text: str) -> Transcript:
    return Transcript(segments=(TranscriptNode(text=text),))


def _recordings(**fields: Mapping[str, object]) -> Any:  # noqa: ANN401 - a Dataset
    return sl.Dataset.from_mapping({i: {"payload": {"text": t, **fields.get(i, {})}} for i, t in TEXTS.items()})


def test_a_task_a_function_and_given_outputs_are_scored_by_a_metric_task() -> None:
    """One tool of each kind is judged; a failed item keeps its fault, and text stands for a transcript."""
    result = compare(
        {
            "task": Talk(),
            "function": lambda payload: payload["text"].replace("red", "read"),
            "given": {i: _said(t) for i, t in TEXTS.items()},
        },
        _recordings(r1={"fail": True}),
        metric=sl.metrics.Wer(),
        references=TEXTS,
        settings=FEW,
    )
    assert {s.tool: (s.value, s.scored, s.failed) for s in result.scores} == {
        "task": (0, 2, 1),
        "function": (0.125, 3, 0),
        "given": (0, 3, 0),
    }
    [failed] = [i for i in result.items if i.outcome == "failed"]
    assert (failed.tool, failed.item, failed.stage) == ("task", "r1", "tool") and "asked to fail" in failed.message
    task, function, given = result.tools
    assert (task.kind, function.kind, given.kind) == ("task", "function", "outputs")
    assert task.what == "comparison_test.talk@1" and task.wall_s is not None and given.wall_s is None
    timed = {(i.tool, i.item) for i in result.items if i.seconds is not None}
    assert timed == {("task", "r0"), ("task", "r2"), *(("function", i) for i in TEXTS)}


def test_two_stacks_of_one_task_are_two_tools_and_a_stored_result_has_no_time() -> None:
    """Each stack's own output is scored; compared again, every item is marked reused and has neither time nor wall."""
    tools = {name: Tool(Talk(), stack=name) for name in ("one", "two")}
    first, again = (
        compare(tools, _recordings(), metric=sl.metrics.Wer(), references=TEXTS, settings=FEW) for _ in range(2)
    )
    assert [s.value for s in first.scores] == [0.0, 3 / 8] == [s.value for s in again.scores]
    assert [t.backend for t in first.tools] == ["talk-cpu-one@1", "talk-cpu-two@1"]
    assert all(i.seconds is not None and not i.reused for i in first.items)
    assert all(i.seconds is None and i.reused for i in again.items)
    assert [(t.wall_s, t.reused) for t in again.tools] == [(None, 3), (None, 3)] and first.digest == again.digest


def test_a_tool_this_host_cannot_run_is_refused_and_the_others_go_on() -> None:
    """A backend that needs a GPU has every item refused, with the reason beside it."""
    result = compare(
        {"gpu": GpuTalk(), "cpu": Talk()}, _recordings(), metric=sl.metrics.Wer(), references=TEXTS, settings=FEW
    )
    gpu, cpu = result.scores
    assert (gpu.refused, gpu.value, cpu.scored) == (3, None, 3)
    assert "cuda" in (result.tools[0].refusal or "") and "cuda" in str(result)


def test_times_given_on_another_clock_are_read_on_the_recordings() -> None:
    """References and outputs a user made are the recording's, whatever clock they name; a wrong type is a failure."""

    def turns(clock: str, end: int) -> Intervals:
        return Intervals.model_validate(
            {"start_ns": [0], "end_ns": [end], "label": ["a"], "clock_id": clock, "time_step_ns": 1}
        )

    result = compare(
        {"a": {"r0": turns("mine", 50), "r1": _said("not intervals")}},
        _recordings(),
        metric=sl.metrics.Der(),
        references={"r0": turns("labels", 100), "r1": turns("labels", 100)},
        settings=FEW,
    )
    assert result.scores[0].value == 0.5
    [failed] = [i for i in result.items if i.outcome == "failed"]
    assert (failed.item, failed.stage) == ("r1", "tool") and "Intervals" in failed.message
