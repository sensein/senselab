"""The absence modes `propagate`, `accept`, `drop` and `fill` of the vendored pydra, under an external driver.

`Measure` is absent for `SILENT`; readers take its elements one by one or gathered. A probe pydra satisfies passes;
one it lacks is a strict xfail naming its gap.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from pydra_probe_fixture import Driven, drive
from senselab_core.runtime.execution.runner import SenselabStore
from senselab_core.vendor.pydra.compose import python, workflow
from senselab_core.vendor.pydra.engine.absent import Absent
from senselab_core.vendor.pydra.engine.job import Job
from senselab_core.vendor.pydra.engine.submitter import Submitter
from senselab_core.vendor.pydra.workers.pool import codec

pytestmark = [pytest.mark.contract, pytest.mark.filterwarnings("ignore::UserWarning")]

VALUES = [1, 2, 3]
SILENT = 2
"""The value `Measure` gives no measurement for."""
FILL = 0
"""What `Filled` reads in place of an absent element."""


def _measure(v: int) -> int | Absent:
    return Absent("no-speech") if v == SILENT else 10 * v


def _propagated(v: int) -> int:
    return v + 1


def _accepted(v: int | Absent) -> str:
    return v.cause if isinstance(v, Absent) else str(v)


def _as_read(vs: list[int]) -> list[int]:
    return list(vs)


Measure = python.define(_measure, version="1", outputs={"out": int}, name="Measure")
Propagated = python.define(_propagated, version="1", name="Propagated")
Accepted = python.define(_accepted, version="1", inputs={"v": python.arg(type=int, absent="accept")}, name="Accepted")
Dropped = python.define(_as_read, version="1", inputs={"vs": python.arg(type=list[int], absent="drop")}, name="Dropped")
Filled = python.define(
    _as_read, version="1", inputs={"vs": python.arg(type=list[int], absent="fill", fill=FILL)}, name="Filled"
)


def _modes(values: list[int]) -> Any:  # noqa: ANN401 - lazy outputs
    m = workflow.add(Measure().split(v=values), name="m")
    gathered = workflow.add(Measure().split(v=values).combine("v"), name="gathered")
    propagated = workflow.add(Propagated(v=m.out), name="propagated")
    accepted = workflow.add(Accepted(v=m.out), name="accepted")
    dropped = workflow.add(Dropped(vs=gathered.out), name="dropped")
    filled = workflow.add(Filled(vs=gathered.out), name="filled")
    return propagated.out, accepted.out, dropped.out, filled.out


Modes = workflow.define(_modes, version="1", outputs=["propagated", "accepted", "dropped", "filled"], name="Modes")
"""Each mode reading `Measure` over `values`: per element, then gathered."""


@pytest.fixture
def driven(tmp_path: Path) -> Driven:
    """The `Modes` workflow driven to its end over an in-memory store."""
    run = drive(Modes(values=VALUES), SenselabStore(tmp_path / "records"))
    assert run.graph.done and not run.graph.entries
    return run


def _filled(driven: Driven) -> Job:
    [filled] = [j for j, _ in driven.ran if j.name == "filled"]
    return filled


def test_absent_propagates_without_dispatch(driven: Driven) -> None:
    """A propagating reader of an absent element completes it absent and never hands it out."""
    silent = VALUES.index(SILENT)
    assert {j.state_index for j, _ in driven.ran if j.name == "propagated"} == set(range(len(VALUES))) - {silent}
    [settled] = [s for s in driven.settled if s.job.name == "propagated"]
    assert (settled.how, settled.job.state_index) == ("absent", silent)
    assert isinstance(settled.result.outputs.out, Absent)


def test_accept_mode_passes_absent(driven: Driven) -> None:
    """An accepting reader is handed the absent element and receives the `Absent` itself."""
    assert {i: o.out for i, o in driven.outputs("accepted").items()} == {0: "10", 1: "no-speech", 2: "30"}


def test_drop_mode_gathers_present_only(driven: Driven) -> None:
    """A dropping reader of a gather receives the present elements only, in order."""
    assert [o.out for o in driven.outputs("dropped").values()] == [[10 * v for v in VALUES if v != SILENT]]


def test_fill_mode_fills_absent(driven: Driven) -> None:
    """A filling reader of a gather receives `fill` in place of each absent element."""
    assert [o.out for o in driven.outputs("filled").values()] == [[FILL if v == SILENT else 10 * v for v in VALUES]]


def test_filled_job_checksum_carries_the_absence_suffix(driven: Driven, tmp_path: Path) -> None:
    """A filled job's checksum is that of the same task given the filled values outright, plus a suffix."""
    plain = Filled(vs=[FILL if v == SILENT else 10 * v for v in VALUES])
    with Submitter(worker="debug", store=SenselabStore(tmp_path / "plain"), telemetry=False) as submitter:
        bare = Job(task=plain, submitter=submitter, name="filled").checksum
    filled = _filled(driven).checksum
    assert filled.startswith(bare) and len(filled) > len(bare)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G-21: a job rebuilt on its task drops the suffix")
def test_job_rebuilt_from_its_task_keeps_the_checksum(driven: Driven) -> None:
    """A job built again from a handed-out filled job's task, under the same store, has the runner's checksum."""
    filled = _filled(driven)
    with Submitter(worker="debug", store=filled.store, telemetry=False) as submitter:
        assert Job(task=filled.task, submitter=submitter, name=filled.name).checksum == filled.checksum


@pytest.mark.xfail(strict=True, raises=AttributeError, reason="G-21: no public job carriage without pickle")
def test_filled_job_travels_as_json_with_its_checksum(driven: Driven, tmp_path: Path) -> None:
    """A filled job carried as JSON fields, and moved to another submitter, keeps the runner's checksum."""
    filled = _filled(driven)
    fields = json.loads(json.dumps(codec.job_fields(filled)))
    store = SenselabStore(tmp_path / "worker")
    assert codec.worker_job(filled.task, fields, store).checksum == filled.checksum
    with Submitter(worker="debug", store=store, telemetry=False) as submitter:
        assert filled.on(submitter).checksum == filled.checksum
