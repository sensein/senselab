"""A node paired over two upstream nodes runs each record's job on that record's values, at any number of records.

An element is a row of the plan's manifest, whose records are in id order: the record ending in 10 is row 2 of twelve.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
from elements_fixture import BOTH, TITLE, packaged_here
from runs_fixture import run_results, run_served
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.planner import plan
from senselab_core.testing.pools import POOL_PROFILE

pytestmark = pytest.mark.contract

ROWS = 12
"""More records than one digit counts, so an element ordered by its text would be out of place."""


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def test_a_node_paired_over_two_upstreams_reads_its_own_record(tmp_path: Path) -> None:
    """`both` reads `t` and `u` of its own record: element `i` holds the titles of the manifest's row `i`.

    Each record's result, read by its id, holds that record's own titles.
    """
    graph = Graph.model_validate(
        {
            "inputs": {"first": "list[json]", "second": "list[json]"},
            "nodes": [
                {"id": n, "task": t.name, "task_version": "1"} for n, t in (("t", TITLE), ("u", TITLE), ("b", BOTH))
            ],
            "edges": [
                {"source": "input.first", "target": "t.title", "kind": "map"},
                {"source": "input.second", "target": "u.title", "kind": "map"},
                {"source": "t.value", "target": "b.left"},
                {"source": "u.value", "target": "b.right"},
            ],
        }
    )
    records = [
        Record(id=f"r{i}", inputs={"first": ValueInput(value=f"x{i}"), "second": ValueInput(value=f"y{i}")})
        for i in range(ROWS)
    ]
    placed = plan(graph, RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)
    rows = [r.id for r in placed.manifest.rows]
    assert rows == sorted(rows) and rows[2].endswith("10")
    outcome, values, events = run_served(placed, tmp_path)
    assert outcome.done
    for node in ("t", "b"):
        by_record = {rows[e[0]]: v for e, v in values[node].items()}
        assert by_record == {f"r{i}": f"t:x{i}&t:y{i}" if node == "b" else f"t:x{i}" for i in range(ROWS)}, node
    assert {e.job.element for e in events if e.job and e.node == "b" and e.kind == "finished"} == {
        (i,) for i in range(ROWS)
    }


def test_outputs_are_keyed_by_record_id(tmp_path: Path) -> None:
    """`outputs(port)` maps each record's id to its value, whatever order the ids sort in."""
    graph = Graph.model_validate(
        {
            "inputs": {"first": "list[json]"},
            "nodes": [{"id": "t", "task": TITLE.name, "task_version": "1"}],
            "edges": [{"source": "input.first", "target": "t.title", "kind": "map"}],
            "outputs": {"value": "t.value"},
        }
    )
    records = [Record(id=f"r{i}", inputs={"first": ValueInput(value=f"x{i}")}) for i in range(ROWS)]
    placed = plan(graph, RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)
    assert [r.id for r in placed.manifest.rows] != [r.id for r in records]
    assert run_results(placed, tmp_path).outputs("value") == {f"r{i}": f"t:x{i}" for i in range(ROWS)}
