"""`check_robustness` with a tool that runs as a task on the pool."""

import functools
import platform
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from senselab._api.call import ConfiguredTask
from senselab.evaluation import CheckSettings, check_robustness
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.workers import mit_lock_records
from senselab_core.vendor.pydra.workers.pool.settings import PoolSettings

import senselab as sl

pytestmark = pytest.mark.contract


class NoParams(TaskParams):
    """No params."""


FICKLE, GPU_FICKLE = (
    TaskSpec(
        name=name,
        version="1",
        kind="transform",
        inputs={"payload": "json"},
        outputs={"spans": "Intervals", "words": "Transcript"},
        params=NoParams,
    )
    for name in ("robustness_test.fickle", "robustness_test.gpu_fickle")
)
TOYS = Registry()
for _spec, _device in ((FICKLE, "cpu"), (GPU_FICKLE, "cuda")):
    TOYS.add_task(_spec)
    TOYS.add_backend(
        BackendSpec(
            task=_spec.name,
            name=f"fickle-{_device}",
            version="1",
            stack="one",
            env=Env.host(),
            devices=(_device,),
            batch_invariant=True,
            worker="fickle_fixture",
            load_stub={},
            requirements=("numpy",),
        )
    )


class Fickle(ConfiguredTask):
    """`robustness_test.fickle`."""

    name = FICKLE.name
    registry = TOYS

    def __init__(self) -> None:
        """Configure with nothing."""
        super().__init__(None, {}, None)


class GpuFickle(Fickle):
    """`robustness_test.gpu_fickle`, whose one backend needs a GPU."""

    name = GPU_FICKLE.name


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(sys.executable, platform.python_version(), "1" * 64, "2" * 64, None)


@pytest.fixture(autouse=True)
def toys(tmp_path: Path) -> Iterator[None]:
    """The executor reads the toy registry, opens envs as this interpreter, places on the CPU and stores afresh."""
    previous = use_packaged(Packaged(Catalogue(entries=()), _this_interpreter, TOYS, mit_lock_records))
    with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path / "store"):
        yield
    use_packaged(previous)


def _recordings(**payloads: dict[str, Any]) -> Any:  # noqa: ANN401 - a Dataset
    return sl.Dataset.from_records(
        {"id": i, "inputs": {"payload": p}, "sidecar": {"duration_s": 2}} for i, p in payloads.items()
    )


def test_each_way_a_task_can_end_is_told_apart_on_two_computed_runs(tmp_path: Path) -> None:
    """Every output of the task is read; a typed fault is a refusal and an untyped one is not; random values differ."""
    given = _recordings(
        fine={"do": "say"},
        half={"do": "half", "text": "elm"},
        lack={"do": "lack"},
        refused={"do": "refuse"},
        broken={"do": "break"},
        random={"do": "roll"},
    )
    result = check_robustness({"fickle": Fickle()}, given, directory=tmp_path)
    rows = {i.recording: i for i in result.items}
    assert {n: r.status for n, r in rows.items()} == {
        "fine": "ran",
        "half": "ran",
        "lack": "absent",
        "refused": "refused",
        "broken": "failed",
        "random": "ran",
    }
    assert rows["half"].reason == "words is absent: no-speech" and rows["lack"].reason == "no-speech"
    assert "two channels are needed" in rows["refused"].reason and rows["broken"].fault_type == "ValueError"
    assert {n for n, r in rows.items() if r.repeat == "differs"} == {"random"}
    assert (rows["random"].difference or 0) > 0 and rows["fine"].difference == 0
    assert rows["fine"].seconds is not None and rows["fine"].batch and rows["broken"].seconds is None
    [tool] = result.tools
    assert (tool.reused, tool.device_peak_bytes) == (0, None)
    text = str(result)
    assert "no accuracy" in text and "two channels" not in text and "numbers up to" in text


def test_a_call_past_the_time_limit_is_stopped_and_the_others_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pool kills the worker whose call never returns; the waits before it does are shortened."""
    started = functools.partialmethod(PoolSettings.__init__, timeout_grace=1.0)
    monkeypatch.setattr(PoolSettings, "__init__", started)
    given = _recordings(fine={"do": "say"}, stuck={"do": "hang"})
    quick = ExecutionProfile.load("laptop", {"devices": ["cpu"], "lease": {"stale_after_s": 20}})
    with sl.use(execution=quick):
        result = check_robustness({"fickle": Fickle()}, given, CheckSettings(time_limit_s=1, repeat=False))
    assert {i.recording: i.status for i in result.items} == {"fine": "ran", "stuck": "stopped"}
    assert {i.repeat for i in result.items} == {None}


def test_an_impossible_output_of_a_task_is_flagged() -> None:
    """A time past the end, a value outside its unit's range and a missing value are each flagged by the types alone."""
    given = _recordings(
        fine={"do": "say", "end_s": 2.01},
        late={"do": "say", "end_s": 3},
        sure={"do": "say", "value": 1.5},
        empty={"do": "say", "value": "nan"},
    )
    result = check_robustness({"fickle": Fickle()}, given, CheckSettings(repeat=False))
    assert {(f.recording, f.kind) for f in result.flags} == {
        ("late", "time_outside_recording"),
        ("sure", "value_outside_range"),
        ("empty", "no_value"),
    }


def test_a_tool_this_host_cannot_run_is_refused_and_the_others_go_on() -> None:
    """Its reason is printed once, for the whole tool."""
    given = _recordings(a={"do": "say"}, b={"do": "say", "text": "elm"})
    result = check_robustness({"gpu": GpuFickle(), "cpu": Fickle()}, given, CheckSettings(repeat=False))
    assert [i.status for i in result.items] == ["refused", "refused", "ran", "ran"]
    assert str(result).count("gpu cannot run here") == 1 and "cuda" in str(result)


def test_two_names_for_one_tool_are_both_computed() -> None:
    """The second is not read from the results of the first."""
    given = _recordings(a={"do": "roll"})
    result = check_robustness({"a": Fickle(), "b": Fickle()}, given, CheckSettings(repeat=False))
    assert [(t.computed, t.reused) for t in result.tools] == [(1, 0), (1, 0)]
