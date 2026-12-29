"""What pydra hashes of a compiled plan's workflows: their inputs, never the code or process state behind them."""

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import TITLE, packaged_here
from loops_fixture import BODY, looped
from routes_fixture import edge, task
from runs_fixture import run_served
from senselab_core.kernel import _base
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


class _Vanishing(dict[int, str]):
    """A cache one of whose keys a garbage collection removes while it is iterated."""

    def __iter__(self) -> Iterator[int]:
        yield from [*super().__iter__(), 0]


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
@pytest.mark.parametrize("graph", GRAPHS)
def test_a_plan_is_constructed_while_the_digests_held_lose_an_entry(
    graph: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No hash of a workflow iterates `_NPY_DIGESTS`, which a garbage collection changes at any moment."""
    monkeypatch.setattr(_base, "_NPY_DIGESTS", _Vanishing())
    assert _constructed(_compiled(graph))


@pytest.mark.logic
@pytest.mark.parametrize("graph", GRAPHS)
def test_a_constructor_hashes_alike_whatever_digests_are_held(graph: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A loop finds a repeated round by its body's checksum, which holds its constructor's hash."""
    compiled = _compiled(graph)
    monkeypatch.setattr(_base, "_NPY_DIGESTS", {})
    empty = _constructed(compiled)
    monkeypatch.setattr(_base, "_NPY_DIGESTS", {1: "npy@1:held"})
    assert _constructed(compiled) == empty


@pytest.mark.contract
@pytest.mark.parametrize("graph", GRAPHS)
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
