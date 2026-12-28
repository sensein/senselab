"""`check_robustness` with a tool that runs as a task on the pool."""

import platform
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from senselab._api.call import ApiError, ConfiguredTask
from senselab.evaluation import CheckSettings, check_robustness
from senselab.evaluation.conditions import SETTINGS
from senselab.evaluation.robustness import _checked, _session
from senselab.evaluation.tools import Answer, ToolRow
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution import warm
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.workers import mit_lock_records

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
READ = TaskSpec(
    name="robustness_test.read",
    version="1",
    kind="transform",
    inputs={"texts": "list[json]"},
    outputs={"transcript": "Transcript"},
    params=NoParams,
)
TOYS = Registry()
for _spec, _device, _worker in (
    (FICKLE, "cpu", "fickle_fixture"),
    (GPU_FICKLE, "cuda", "fickle_fixture"),
    (READ, "cpu", "reader_fixture"),
):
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
            worker=_worker,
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


class Read(Fickle):
    """`robustness_test.read`, whose one input is a list."""

    name = READ.name


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)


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


def test_a_tool_that_a_short_job_kept_from_running_is_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """In a Slurm job with less left than the time limit nothing is tried; the reason says so and what to do."""
    monkeypatch.setenv("SLURM_JOB_END_TIME", str(time.time() + 600))
    result = check_robustness({"fickle": Fickle()}, _recordings(a={"do": "say"}, b={"do": "say"}))
    assert [(i.status, i.repeat, i.fault_type) for i in result.items] == [("blocked", None, None)] * 2
    said = result.items[0].reason
    assert all(part in said for part in ("900 s", "time_limit_s", "longer job")) and "resume" not in said
    assert "it broke with an error" not in str(result) and "same on 2nd run: 0 of 2" not in str(result)


def test_a_second_run_that_a_short_job_kept_from_running_is_no_difference() -> None:
    """A recording that ran once and was not tried again says why, and does not count as run twice."""
    kept = {"a": Answer(value=1)}
    settings = CheckSettings()
    row = ToolRow("t", "task")
    again = {"a": Answer(none="not_run", reason="the job was too short")}
    _, [item], _ = _checked(row, kept, again, {"a": 1.0}, settings)
    assert (item.repeat, item.repeat_reason) == (None, "not run again: the job was too short")


def test_a_check_without_a_directory_leaves_no_workers_in_the_one_it_deletes() -> None:
    """The process's default session is closed before the directory that holds its pool is deleted."""
    result = check_robustness({"fickle": Fickle()}, _recordings(a={"do": "say"}), CheckSettings(repeat=False))
    assert [i.status for i in result.items] == ["ran"]
    assert [held.root for held in warm._DEFAULTS.values() if not held.root.exists()] == []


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
    assert "how much memory a tool used is not in the records of its run" in result.notes
    text = str(result)
    assert "no accuracy" in text and "two channels" not in text and "numbers up to" in text


@pytest.fixture
def quick() -> Iterator[None]:
    """Give up a worker that does not answer sooner."""
    waits = {"devices": ["cpu"], "pool": {"timeout_grace_s": 1}}
    with sl.use(execution=ExecutionProfile.load("laptop", waits)):
        yield


@pytest.mark.usefixtures("quick")
def test_a_tool_whose_calls_never_return_is_ended_and_what_is_known_is_kept() -> None:
    """The pool replaces the worker of a call past the limit; after `end_after` of them the tool is ended."""
    given = _recordings(a={"do": "say"}, b={"do": "hang"}, c={"do": "hang", "n": 2}, d={"do": "hang", "n": 3})
    settings = CheckSettings(time_limit_s=1, end_after=1)
    result = check_robustness({"stuck": Fickle(), "fine": lambda payload: payload["do"]}, given, settings)
    stuck, fine = result.items[:4], result.items[4:]
    counted = Counter(i.status for i in stuck)
    assert counted["stopped"] >= 1 and counted["not_run"] >= 1 and not counted["failed"] and not counted["refused"]
    assert {i.repeat for i in stuck if i.status != "ran"} == {None} and [i.status for i in fine] == ["ran"] * 4


ERRORS = {
    "untyped": ("RuntimeError", "stereo unsupported"),
    "nothing": ("ProtocolError", "one entry per item"),
    "few": ("ProtocolError", "one entry per item"),
    "leave": ("RuntimeError", "SystemExit: bye"),
    "mistyped": ("OutputTypeMismatch", "declared Intervals, got int"),
}


@pytest.mark.parametrize("do", ERRORS)
def test_an_error_that_is_no_refusal_fails_its_recording_alone_with_the_real_error(do: str) -> None:
    """The finished results are kept, whichever recording of a batch broke."""
    given = _recordings(a={"do": "say"}, b={"do": do}, c={"do": "say", "text": "elm"})
    result = check_robustness({"fickle": Fickle()}, given, CheckSettings(repeat=False))
    kind, message = ERRORS[do]
    assert [i.status for i in result.items] == ["ran", "failed", "ran"]
    assert result.items[1].fault_type == kind and message in result.items[1].reason
    assert result.tools[0].refusal is None


@pytest.mark.usefixtures("quick")
def test_a_worker_that_dies_has_failed_and_not_refused() -> None:
    """The process that called the tool ends; the other recording is finished by another one."""
    given = _recordings(a={"do": "say"}, b={"do": "die"})
    result = check_robustness({"fickle": Fickle()}, given, CheckSettings(repeat=False))
    assert [(i.status, i.fault_type) for i in result.items] == [("ran", None), ("failed", "JobCrashedWorker")]


@pytest.mark.parametrize("do", ["full", "lost"])
def test_a_fault_of_the_machine_is_no_answer_of_the_tool(do: str) -> None:
    """A full disk and a lack of memory leave their recording untried."""
    given = _recordings(a={"do": "say"}, b={"do": do})
    result = check_robustness({"fickle": Fickle()}, given)
    assert [(i.status, i.repeat) for i in result.items] == [("ran", "same"), ("blocked", None)]
    assert "cannot run here" in str(result)


def test_a_tool_that_does_not_start_is_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """It was not given a recording."""
    monkeypatch.setenv("FICKLE_START", "breaks")
    result = check_robustness({"fickle": Fickle()}, _recordings(a={"do": "say"}))
    assert [i.status for i in result.items] == ["blocked"] and "no weights" in result.items[0].reason


def test_a_tool_whose_environment_cannot_be_built_is_blocked() -> None:
    """A host without the program that builds it says nothing of the tool."""

    def unbuilt(*_: object) -> EnvHandle:
        raise FileNotFoundError("no program builds environments here")

    use_packaged(Packaged(Catalogue(entries=()), unbuilt, TOYS, mit_lock_records))
    result = check_robustness({"fickle": Fickle()}, _recordings(a={"do": "say"}, b={"do": "say"}))
    assert [i.status for i in result.items] == ["blocked"] * 2
    assert "no program builds environments" in result.items[0].reason


def test_another_error_before_a_call_is_not_of_the_environment() -> None:
    """Only the building of the environment and the start of the worker are."""

    class Unreadable:
        """An env that was built and cannot be described."""

        def __getattr__(self, name: str) -> object:
            raise ValueError(f"no {name}")

    use_packaged(Packaged(Catalogue(entries=()), lambda *_: Unreadable(), TOYS, mit_lock_records))  # type: ignore[arg-type]
    result = check_robustness({"fickle": Fickle()}, _recordings(a={"do": "say"}), CheckSettings(repeat=False))
    assert [(i.status, i.fault_type) for i in result.items] == [("failed", "ValueError")]


def test_errors_on_the_first_recordings_keep_no_later_one_from_being_tried() -> None:
    """More errors than `end_after`, then recordings the tool takes: each has its own end."""
    given = _recordings(**{f"r{n}": {"do": "untyped" if n < 3 else "say", "n": n} for n in range(5)})
    result = check_robustness({"fickle": Fickle()}, given, CheckSettings(end_after=2))
    assert [i.status for i in result.items] == ["failed"] * 3 + ["ran"] * 2
    assert {i.fault_type for i in result.items[:3]} == {"RuntimeError"}
    assert {i.repeat_reason for i in result.items[:3]} == {"not run again, as it breaks the tool on its own"}


@pytest.mark.usefixtures("quick")
def test_a_task_whose_workers_die_is_ended_after_a_few() -> None:
    """The others are not tried, and the print says why."""
    given = _recordings(**{f"r{n}": {"do": "die", "n": n} for n in range(4)})
    result = check_robustness({"fickle": Fickle()}, given, CheckSettings(end_after=1, repeat=False))
    counted = Counter(i.status for i in result.items)
    assert counted["failed"] >= 1 and counted["not_run"] >= 1 and counted["failed"] + counted["not_run"] == 4
    assert "its worker died" in str(result)


def test_one_recording_that_breaks_a_task_leaves_the_others_together(tmp_path: Path) -> None:
    """The recording is found by halves, in fewer runs than there are recordings, all kept in the check's directory."""
    given = _recordings(**{f"n{n:02}": {"do": "untyped" if n == 5 else "say", "n": n} for n in range(16)})
    result = check_robustness({"fickle": Fickle()}, given, CheckSettings(repeat=False), tmp_path)
    assert [i.recording for i in result.items if i.status != "ran"] == ["n05"]
    assert 1 < len(list(tmp_path.glob("check-*/runs/first-0/**/plan.json"))) <= 1 + 2 * 4 + 1


def test_a_check_reads_its_own_runs_alone() -> None:
    """A tool that works once in a process: a second run, and a later check, give what they computed themselves."""
    given = _recordings(**{f"r{n}": {"do": "once", "n": n} for n in range(4)})
    for _ in range(2):
        result = check_robustness({"fickle": Fickle()}, given)
        assert [(i.status, i.fault_type, i.repeat) for i in result.items] == [("ran", None, "same")] * 4


def test_the_check_gives_up_a_worker_sooner_only_on_this_host() -> None:
    """A shorter wait of the profile's own stays; on a cluster the profile's waits do."""
    own = ExecutionProfile.load("laptop", {"pool": {"timeout_grace_s": 2}})
    here = ExecutionProfile.load("laptop")
    commands = {"timeout_s": 60, "attempts": 3, "retry_first_s": 0.5}
    far = ExecutionProfile.load("laptop", {"substrate": {"kind": "slurm", "commands": commands}})
    for profile, grace in ((here, SETTINGS["timeout_grace_s"]), (own, 2), (far, None)):
        with sl.use(execution=profile):
            used = _session(CheckSettings(time_limit_s=7), Path("store")).execution
        assert used is not None and used.timeouts.request_s == 7
        assert used.pool.timeout_grace_s == grace and used.lease == profile.lease


def test_an_impossible_output_of_a_task_is_flagged() -> None:
    """A time past the end, a value outside its unit's range are flagged by the types alone; a missing value is said."""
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
    }
    assert [i.recording for i in result.items if "no row has a value of" in i.reason] == ["empty"]
    assert {i.recording: i.missing for i in result.items if i.missing} == {"empty": ("sure",)} and not any(
        i.empty for i in result.items
    )


def test_a_tool_this_host_cannot_run_is_blocked_and_the_others_go_on() -> None:
    """Its reason is printed once, for the whole tool."""
    given = _recordings(a={"do": "say"}, b={"do": "say", "text": "elm"})
    result = check_robustness({"gpu": GpuFickle(), "cpu": Fickle()}, given, CheckSettings(repeat=False))
    assert [i.status for i in result.items] == ["blocked", "blocked", "ran", "ran"]
    assert [t.device for t in result.tools] == [None, "cpu"]
    assert str(result).count("gpu cannot run here") == 1 and "cuda" in str(result)


def test_a_task_that_takes_a_list_is_run_on_lists_and_refused_on_one_value() -> None:
    """A record can hold the list; one that holds a single text is refused before any tool runs."""
    given = sl.Dataset.from_mapping({"a": {"texts": ["oak", "elm"]}, "b": {"texts": ["ash"]}})
    result = check_robustness({"read": Read()}, given)
    assert [(i.status, i.repeat) for i in result.items] == [("ran", "same")] * 2
    with pytest.raises(ApiError, match="'texts' takes a list of json, got one str"):
        check_robustness({"read": Read()}, sl.Dataset.from_mapping({"a": {"texts": "oak"}}))


def test_two_names_for_one_tool_are_both_computed() -> None:
    """The second is not read from the results of the first."""
    given = _recordings(a={"do": "roll"})
    result = check_robustness({"a": Fickle(), "b": Fickle()}, given, CheckSettings(repeat=False))
    assert [(t.computed, t.reused) for t in result.tools] == [(1, 0), (1, 0)]
