"""A list port fed by graph inputs beside steps' results: each graph input is read as itself, at its position."""

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
from elements_fixture import ADMITTED, BOTH, ECHO, FIRST, HEAR, JOIN, PARTS, TITLE, packaged_here
from routes_fixture import edge, task
from runs_fixture import run_results, run_served
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import HeldInput, Record, ValueInput
from senselab_core.kernel.graph import Graph
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.ancestry import SourceNode
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE

pytestmark = pytest.mark.contract

A_LIST = ["input.y", "t.value", "input.x"]
"""An input, a result of another input, and that input."""


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _rows(rows: Sequence[Any]) -> RecordSet:
    """Return a record per mapping of `rows`, its inputs those values."""
    given = [{k: (HeldInput if isinstance(v, Absent) else ValueInput)(value=v) for k, v in row.items()} for row in rows]
    return RecordSet([Record(id=f"r{i}", inputs=inputs) for i, inputs in enumerate(given)])


def _joined(
    sources: Sequence[str], rows: Sequence[Any], *, nested: bool = False, given: dict[str, Any] | None = None
) -> Plan:
    """Return the plan that joins `sources` in order, per record of `rows`; `given` are values for all records.

    With `nested`, the steps are in a pipeline `p`.
    """
    shared, kind = given or {}, "plain" if nested else "map"
    nodes: list[dict[str, Any]] = [task("t", TITLE), task("j", JOIN)]
    edges = [edge("input.x", "t.title", kind)]
    for i, source in enumerate(sources):
        mapped = source in ("input.x", "input.y") and not nested
        edges.append(edge(source, "j.values", "map" if mapped else "collect") | {"position": i})
    names = [*rows[0], *shared]
    if nested:
        inner = {
            "inputs": dict.fromkeys(names, "json"),
            "nodes": nodes,
            "edges": edges,
            "outputs": {"value": "j.value"},
        }
        nodes = [{"id": "p", "kind": "pipeline", "graph": inner}]
        edges = [edge(f"input.{n}", f"p.{n}", "plain" if n in shared else "map") for n in names]
    inputs = {n: "json" if n in shared else "list[json]" for n in names}
    graph = Graph.model_validate({"inputs": inputs, "nodes": nodes, "edges": edges})
    return plan(graph, _rows(rows), inputs=shared, config=RunConfig(), execution=POOL_PROFILE)


ROWS = [{"x": "a", "y": "a2"}, {"x": "b", "y": "b2"}, {"x": "a", "y": "b2"}]
"""Values two records share, on either input."""


@pytest.mark.parametrize("nested", [False, True], ids=["at-the-root", "in-a-pipeline"])
@pytest.mark.parametrize(
    ("sources", "expected"),
    [
        (A_LIST, ["a2+t:a+a", "b2+t:b+b", "b2+t:a+a"]),
        (["t.value", "input.y"], ["t:a+a2", "t:b+b2", "t:a+b2"]),
        (["input.y", "input.x", "input.x"], ["a2+a+a", "b2+b+b", "b2+a+a"]),
        (["input.y"], ["a2", "b2", "b2"]),
    ],
    ids=["around-a-result", "after-a-result", "inputs-alone", "one-input"],
)
def test_each_member_is_of_its_record_and_at_its_place(
    sources: list[str], expected: list[str], nested: bool, tmp_path: Path
) -> None:
    """The list of a record holds its own inputs and results, in the order written, and no other record's."""
    placed = _joined(sources, ROWS, nested=nested)
    outcome, values, _ = run_served(placed, tmp_path)
    assert outcome.done
    assert values["p/j" if nested else "j"] == {(i,): v for i, v in enumerate(expected)}


def test_an_item_of_each_record_stands_in_a_list_beside_what_the_record_gives(tmp_path: Path) -> None:
    """A step on each item of a list has the item, the record's input and a value for all records in one list."""
    nodes = [task("c", PARTS), task("l", JOIN), task("j", JOIN)]
    edges = [
        edge("input.x", "c.parts", "map"),
        edge("c.answers", "l.values", "map") | {"position": 0},
        edge("input.y", "l.values", "map") | {"position": 1},
        edge("input.all", "l.values", "collect") | {"position": 2},
        edge("l.value", "j.values", "gather"),
    ]
    graph = {"inputs": {"x": "list[json]", "y": "list[json]", "all": "json"}, "nodes": nodes, "edges": edges}
    rows = _rows([{"x": "a,b", "y": "1"}, {"x": "c", "y": "2"}])
    placed = plan(Graph.model_validate(graph), rows, inputs={"all": "z"}, config=RunConfig(), execution=POOL_PROFILE)
    outcome, values, _ = run_served(placed, tmp_path)
    assert outcome.done
    assert values["j"] == {(0,): "a+1+z+b+1+z", (1,): "c+2+z"}


def test_an_item_is_read_beside_its_records_input(tmp_path: Path) -> None:
    """A step on each item of a list reads the mapped input of the item's record on another port."""
    nodes = [task("c", PARTS), task("b", BOTH)]
    edges = [
        edge("input.x", "c.parts", "map"),
        edge("c.answers", "b.left", "map"),
        edge("input.y", "b.right", "map"),
    ]
    graph = Graph.model_validate({"inputs": {"x": "list[json]", "y": "list[json]"}, "nodes": nodes, "edges": edges})
    rows = _rows([{"x": "a,b", "y": "1"}, {"x": "c", "y": "2"}])
    outcome, values, _ = run_served(plan(graph, rows, config=RunConfig(), execution=POOL_PROFILE), tmp_path)
    assert outcome.done
    assert values["b"] == {(0, 0): "a&1", (0, 1): "b&1", (1, 0): "c&2"}


def test_an_absent_input_is_a_member_a_step_accepts(tmp_path: Path) -> None:
    """A step that takes absent values reads one given as an input at its place in the list."""
    nodes = [task("t", TITLE), task("j", ADMITTED)]
    edges = [
        edge("input.x", "t.title", "map"),
        edge("input.y", "j.admitted", "map") | {"position": 0},
        edge("t.value", "j.admitted", "collect") | {"position": 1},
    ]
    graph = Graph.model_validate({"inputs": {"x": "list[json]", "y": "list[json]"}, "nodes": nodes, "edges": edges})
    gone = Absent(cause_class="content", cause="no-speech")
    rows = _rows([{"x": "a", "y": gone}, {"x": "b", "y": "c"}])
    placed = plan(graph, rows, config=RunConfig(), execution=POOL_PROFILE)
    outcome, values, _ = run_served(placed, tmp_path)
    assert outcome.done
    assert "no-speech" in values["j"][(0,)] and "c" in values["j"][(1,)]


def test_sounds_given_and_computed_stand_in_one_list(tmp_path: Path) -> None:
    """A recording given as an input keeps its samples beside one a step gave, on either side of it."""
    short, long = (Audio.from_array(numpy.full(n, 0.5, dtype=numpy.float32), 8000) for n in (80, 160))
    nodes = [task("e", ECHO), task("f", FIRST), task("g", FIRST), task("h", HEAR), task("i", HEAR)]
    edges = [
        edge("input.a", "e.echo", "map"),
        edge("input.b", "f.first", "map") | {"position": 0},
        edge("e.audio", "f.first", "collect") | {"position": 1},
        edge("e.audio", "g.first", "collect") | {"position": 0},
        edge("input.b", "g.first", "map") | {"position": 1},
        edge("f.audio", "h.audio"),
        edge("g.audio", "i.audio"),
    ]
    graph = Graph.model_validate({"inputs": {"a": "list[Audio]", "b": "list[Audio]"}, "nodes": nodes, "edges": edges})
    records = RecordSet([Record(id="r", inputs={"a": HeldInput(value=short), "b": HeldInput(value=long)})])
    outcome, values, _ = run_served(plan(graph, records, config=RunConfig(), execution=POOL_PROFILE), tmp_path)
    assert outcome.done
    assert float(values["h"][(0,)]) == 2 * float(values["i"][(0,)])


def _key(placed: Plan, root: Path) -> list[str]:
    """Return the key of each record's list step in a run of `placed`."""
    outcome, _, _ = run_served(placed, root)
    return [r.key_digest for r in sorted(outcome.results["j"], key=lambda r: r.job.element)]


def test_a_changed_input_or_order_changes_the_key(tmp_path: Path) -> None:
    """A list's key is of its members in order: another value of an input, or another order, is another key."""
    plans = {
        "first": _joined(A_LIST, [{"x": "a", "y": "c"}]),
        "again": _joined(A_LIST, [{"x": "a", "y": "c"}]),
        "changed": _joined(A_LIST, [{"x": "a", "y": "d"}]),
        "ordered": _joined(["t.value", "input.y", "input.x"], [{"x": "a", "y": "c"}]),
    }
    keys = {name: _key(placed, tmp_path / name) for name, placed in plans.items()}
    assert keys["first"] == keys["again"]
    assert len({k for name in ("first", "changed", "ordered") for k in keys[name]}) == 3


def test_an_input_given_and_an_equal_result_give_one_key(tmp_path: Path) -> None:
    """The key is of the values, so a list of `t:a` given has the key of a list of `t:a` computed."""
    computed = _key(_joined(["t.value"], [{"x": "a"}]), tmp_path / "computed")
    assert computed == _key(_joined(["input.y"], [{"x": "a", "y": "t:a"}]), tmp_path / "given")


def test_a_value_for_all_records_is_a_member_of_each_list(tmp_path: Path) -> None:
    """An input given once stands in every record's list, beside the record's own."""
    placed = _joined(["input.label", *A_LIST], ROWS, given={"label": "all"})
    outcome, values, _ = run_served(placed, tmp_path)
    assert outcome.done
    assert values["j"] == {(0,): "all+a2+t:a+a", (1,): "all+b2+t:b+b", (2,): "all+b2+t:a+a"}


def test_the_lineage_names_each_input_at_its_place(tmp_path: Path) -> None:
    """The lineage of a list names the inputs that are its members, each at its position, and the step between them."""
    found = run_results(_with_output(_joined(A_LIST, ROWS)), tmp_path).lineage("joined", "r1")
    top = found.nodes[0]
    held = [(e.position, found.nodes[e.node]) for e in top.inputs]  # type: ignore[union-attr]
    names = {position: node.name for position, node in held if isinstance(node, SourceNode)}
    assert names == {0: "input 'y' of record 'r1'", 2: "input 'x' of record 'r1'"}
    assert len(held) == 3


def _with_output(placed: Plan) -> Plan:
    """Return `placed` with the list step's value as output `joined`."""
    graph = placed.logical.graph.model_copy(update={"outputs": {"joined": "j.value"}})
    return plan(graph, _rows(ROWS), config=RunConfig(), execution=POOL_PROFILE)


def test_a_record_without_the_value_is_named() -> None:
    """A record that lacks an input of the list is refused by its id, so no other member takes its place."""
    with pytest.raises(ValueError, match="no input 'y' in 1 of 2 records, first 'r1'"):
        _joined(A_LIST, [{"x": "a", "y": "c"}, {"x": "b"}])
