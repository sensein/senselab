"""What pydra hashes of a compiled plan's workflows: their inputs, never the code or process state behind them."""

import gc
import logging
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy
import pytest
from elements_fixture import TITLE, packaged_here
from loops_fixture import BODY, looped
from routes_fixture import ONE_CASE, edge, route_plan, task
from runs_fixture import run_served
from senselab_core.kernel._base import frozen_array, held_npy_digest
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.compiler import compile_plan
from senselab_core.runtime.execution.nodes import input_refs
from senselab_core.runtime.execution.run import bind_sources
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE
from senselab_core.vendor.pydra.utils.hash import hash_function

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
GRAPHS = {"plain": PLAIN, "pipeline": NESTED, "loop": looped()}
READS_NOW = "%r is mutable and is hashed by the value it holds now"
"""What pydra logs of a mutable value a walked function reads."""


class _LettingGo(logging.Handler):
    """Lets its frozen arrays go, their digests with them, once pydra logs the hash of one of those digests."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.arrays = [frozen_array(numpy.full(2, i)) for i in range(2)]
        self.digests = {held_npy_digest(a) for a in self.arrays}
        self.reached = False

    def emit(self, record: logging.LogRecord) -> None:
        if isinstance(record.args, tuple) and any(isinstance(a, str) and a in self.digests for a in record.args):
            self.reached = True
            self.arrays.clear()


@contextmanager
def _letting_go() -> Iterator[_LettingGo]:
    """Yield a `_LettingGo` that hears pydra's log within the block."""
    logger, handler = logging.getLogger("pydra"), _LettingGo()
    logger.addHandler(handler)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)


def _mutable_reads(caplog: pytest.LogCaptureFixture) -> set[object]:
    """Return the name of each mutable value pydra logged that a walked function or class reads."""
    return {r.args[0] for r in caplog.records if r.msg == READS_NOW and isinstance(r.args, tuple)}


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _planned(graph: str) -> Plan:
    if graph == "route":
        return route_plan(ONE_CASE, [("yes", "no"), ("no", "no")])
    records = RecordSet([Record(id="r0", inputs={"start": ValueInput(value="0|u2")})])
    return plan(Graph.model_validate(GRAPHS[graph]), records, config=RunConfig(), execution=POOL_PROFILE)


def _compiled(graph: str) -> Any:  # noqa: ANN401 - a pydra workflow task
    placed = _planned(graph)
    return compile_plan(placed, input_refs(placed, bind_sources(placed)))


def _constructed(compiled: Any) -> list[str]:  # noqa: ANN401 - a pydra workflow task
    """Construct the plan's workflow; return pydra's hash of its constructor and of each nested workflow's."""
    nested = [n._task for n in compiled.construct().nodes if hasattr(n._task, "constructor")]
    return [hash_function(w.constructor) for w in (compiled, *nested)]


@pytest.mark.logic
@pytest.mark.parametrize("graph", [*GRAPHS, "route"])
def test_a_plan_is_constructed_while_arrays_are_let_go(graph: str, caplog: pytest.LogCaptureFixture) -> None:
    """Hashing a workflow reads no digest held for a live array, which goes with the array at any moment."""
    compiled = _compiled(graph)
    with caplog.at_level(logging.DEBUG, logger="pydra"):
        with _letting_go() as planted:
            hash_function(list(planted.digests))
        with _letting_go() as held:
            _constructed(compiled)
    assert planted.reached and not held.reached


@pytest.mark.logic
@pytest.mark.parametrize("graph", [*GRAPHS, "route"])
def test_a_constructor_hashes_alike_after_an_array_is_let_go(graph: str) -> None:
    """A loop finds a repeated round by its body's checksum, which holds its constructor's hash."""
    compiled = _compiled(graph)
    array = frozen_array(numpy.arange(3))
    held_npy_digest(array)
    gone = weakref.ref(array)
    held = _constructed(compiled)
    del array
    gc.collect()
    assert gone() is None
    assert _constructed(compiled) == held


@pytest.mark.contract
@pytest.mark.parametrize("graph", [*GRAPHS, "route"])
def test_a_run_hashes_no_mutable_value_through_code(
    graph: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """No function or class pydra walks during a run reads a mutable value; one planted here is reported."""
    held = [1]
    with caplog.at_level(logging.DEBUG, logger="pydra"):
        hash_function(lambda: held)
        assert _mutable_reads(caplog) == {"held"}
        caplog.clear()
        outcome, _, _ = run_served(_planned(graph), tmp_path)
    assert outcome.done
    assert _mutable_reads(caplog) == set()
