"""When a run or a plan's walk has ended, nothing in this process holds its plan or its inputs.

A run's input held in memory goes at once, without a collection of reference cycles.
"""

import gc
import threading
import weakref
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from backends.elements_backend_fixture import segment
from elements_fixture import FRAGILE, TITLE, packaged_here
from loops_fixture import BODY, looped
from routes_fixture import edge, task
from senselab_core.kernel.dataset import HeldInput, Record, ValueInput
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.compiler import compiled_plan
from senselab_core.runtime.execution.events import Event, EventLog
from senselab_core.runtime.execution.executor import RunCancelled
from senselab_core.runtime.execution.nodes import input_refs
from senselab_core.runtime.execution.run import bind_sources, start
from senselab_core.runtime.execution.warm import PoolSession
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE, served
from senselab_core.vendor.pydra.compose import python, workflow
from senselab_core.vendor.pydra.engine.workflow import Workflow

PLAIN: dict[str, Any] = {
    "inputs": {"start": "list[json]"},
    "nodes": [task("k", TITLE)],
    "edges": [edge("input.start", "k.title", "map")],
}
NESTED: dict[str, Any] = {
    "inputs": {"start": "list[json]"},
    "nodes": [{"id": "p", "kind": "pipeline", "graph": BODY}],
    "edges": [edge("input.start", "p.step", "map")],
}
TWO: dict[str, Any] = {
    "inputs": {"start": "list[json]"},
    "nodes": [task("k", TITLE), task("j", TITLE)],
    "edges": [edge("input.start", "k.title", "map"), edge("k.value", "j.title")],
}
HEARD: dict[str, Any] = {
    "inputs": {"audio": "list[Audio]"},
    "nodes": [task("h", FRAGILE)],
    "edges": [edge("input.audio", "h.fragile", "map")],
}
HEARD_BESIDE_A_LOOP = looped()
HEARD_BESIDE_A_LOOP["inputs"] |= HEARD["inputs"]
HEARD_BESIDE_A_LOOP["nodes"] += HEARD["nodes"]
HEARD_BESIDE_A_LOOP["edges"] += HEARD["edges"]
GRAPHS = {"plain": PLAIN, "pipeline": NESTED, "two": TWO}


class Interrupted(BaseException):
    """What ends a block at a point the test chooses."""


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


@pytest.fixture
def uncollected() -> Iterator[None]:
    """Reference cycles are not collected while the test runs."""
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def _heard(graph: dict[str, Any], letter: str) -> tuple[Plan, "weakref.ref[object]"]:
    """Return a plan over the recording of `letter`, held in memory by the plan alone, and a reference to it."""
    audio = segment(letter, 0)
    start = {"start": ValueInput(value="0|u2")} if "start" in graph["inputs"] else {}
    records = RecordSet([Record(id="r0", inputs={"audio": HeldInput(value=audio), **start})])
    placed = plan(Graph.model_validate(graph), records, config=RunConfig(), execution=POOL_PROFILE)
    return placed, weakref.ref(next(iter(placed.live.values())))


class CancelsMidway(EventLog):
    """A log that cancels its run once one of its jobs has finished."""

    cancel: threading.Event

    def append(self, event: Event) -> None:
        """Append `event`, and cancel after a finished job."""
        super().append(event)
        if event.kind == "finished":
            self.cancel.set()


def _planned(graph: str, start: str = "0|u2") -> Plan:
    records = RecordSet([Record(id="r0", inputs={"start": ValueInput(value=start)})])
    return plan(Graph.model_validate(GRAPHS[graph]), records, config=RunConfig(), execution=POOL_PROFILE)


def _run(placed: Plan, session: PoolSession, root: Path, end: str) -> str:
    """Run `placed`, cancelled as `end` says, and return how it ended; no error, which holds the run, is kept."""
    cancel = threading.Event()
    log = (CancelsMidway if end == "cancelled midway" else EventLog)(root / "run", "a1", 1)
    if isinstance(log, CancelsMidway):
        log.cancel = cancel
    elif end == "cancelled":
        cancel.set()
    try:
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=bind_sources(placed), events=log, cancel=cancel
        )
    except RunCancelled:
        return end if end.startswith("cancelled") else "cancelled"
    return "done" if all(r.failure is None for refs in outcome.results.values() for r in refs) else "failed"


@pytest.mark.contract
@pytest.mark.parametrize(
    ("graph", "start", "end"),
    [
        ("plain", "0", "done"),
        ("pipeline", "0|u2", "done"),
        ("plain", "fail", "failed"),
        ("plain", "1", "cancelled"),
        ("pipeline", "1|u2", "cancelled"),
        ("two", "0|u2", "cancelled midway"),
    ],
)
def test_an_ended_run_holds_no_plan(graph: str, start: str, end: str, tmp_path: Path) -> None:
    """The pool stays open, as a session's does, and the plan goes once the caller lets it go."""
    placed = _planned(graph, start)
    with served(tmp_path / "pool") as (session, _):
        assert _run(placed, session, tmp_path, end) == end
        gone = weakref.ref(placed)
        del placed
        gc.collect()
        assert gone() is None


@pytest.mark.contract
@pytest.mark.usefixtures("uncollected")
@pytest.mark.parametrize(
    ("graph", "letter", "failures"), [(HEARD, "b", 0), (HEARD, "a", 1), (HEARD_BESIDE_A_LOOP, "b", 0)]
)
def test_an_ended_run_frees_a_value_held_in_memory(
    graph: dict[str, Any], letter: str, failures: int, tmp_path: Path
) -> None:
    """The run object stays, and the caller's plan keeps its value until the caller drops it."""
    placed, gone = _heard(graph, letter)
    with served(tmp_path / "pool") as (session, _):
        run = start(placed, session)
        assert sum(run.wait().faults.values()) == failures
        assert gone() is not None
        del placed
        assert gone() is None


@pytest.mark.contract
@pytest.mark.parametrize("graph", GRAPHS)
def test_an_explained_plan_is_let_go(graph: str, tmp_path: Path) -> None:
    """The walk behind `explain` keeps no plan either."""
    placed = _planned(graph)
    placed.explain(store=tmp_path / "store")
    gone = weakref.ref(placed)
    del placed
    gc.collect()
    assert gone() is None


@pytest.mark.logic
@pytest.mark.parametrize("graph", GRAPHS)
def test_a_failed_block_lets_the_compiled_plan_go(graph: str) -> None:
    """An error or an interrupt inside `compiled_plan` leaves no constructed workflow behind."""
    placed = _planned(graph)
    with pytest.raises(Interrupted), compiled_plan(placed, input_refs(placed, bind_sources(placed))) as compiled:
        assert compiled.construct() is compiled.construct()
        raise Interrupted
    gone = weakref.ref(placed)
    del placed, compiled
    gc.collect()
    assert gone() is None


def _one(x: int) -> int:
    return x


def _users(x: int) -> object:
    return workflow.add(python.define(_one, version="1", name="One")(x=x)).out


@pytest.mark.logic
def test_a_users_own_workflow_stays_constructed() -> None:
    """Letting a plan go clears no other workflow pydra holds, nor another plan's."""
    own = workflow.define(_users, version="1", outputs=["out"], name="Own")(x=1)
    placed, other = _planned("plain"), _planned("pipeline")
    with compiled_plan(other, input_refs(other, bind_sources(other))) as still:
        held = [Workflow.construct(own), still.construct()]
        with compiled_plan(placed, input_refs(placed, bind_sources(placed))) as compiled:
            compiled.construct()
        assert all(a is b for a, b in zip([Workflow.construct(own), still.construct()], held, strict=True))
    Workflow.clear_cache(own)
