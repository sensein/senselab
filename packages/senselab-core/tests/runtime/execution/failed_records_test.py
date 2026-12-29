"""A record that fails ends only its own jobs: each other record finishes, whatever joins its steps read."""

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import BOTH, COUNTED_BESIDE, FRAGILE, GATE, JOIN, LISTED, TAG, TITLE, packaged_here
from loops_fixture import BODY
from routes_fixture import branch, edge, task
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig, bind_input
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import EventLog, read_events
from senselab_core.runtime.execution.portable import read_outputs
from senselab_core.runtime.planner import plan
from senselab_core.testing.pools import POOL_PROFILE, served

GOOD = {"b,c": "2:79.0+118.5", "d,e,f": "3:158.0+197.5+237.0", "": "0:"}
"""What `listed` gives for each record's letters; the lists differ in length."""
BAD = "c,a"
"""Letters whose second item fails, inside the element split."""

NODES = [task("title", TITLE), task("cut", COUNTED_BESIDE), task("frag", FRAGILE), task("listed", LISTED)]
EDGES = [
    edge("input.spans", "cut.counted", "map"),
    edge("cut.segments", "frag.fragile", "map"),
    edge("frag.value", "listed.values", "gather"),
    edge("cut.value", "listed.label"),
]


def _collected(node: str, *sources: str) -> list[dict[str, Any]]:
    """Return the edges that give `node` one list of what `sources` gave."""
    return [edge(s, f"{node}.values", "collect") | {"position": i} for i, s in enumerate(sources)]


PLACED = {
    "nodes": NODES,
    "edges": [*EDGES, edge("input.name", "title.title", "map"), edge("title.value", "cut.beside")],
}
"""A list step reading the records and another step, a step per item, and the join of its results with the list step."""
READ_AGAIN = {
    "nodes": [*NODES, task("after", BOTH), task("last", BOTH)],
    "edges": [
        *PLACED["edges"],
        edge("listed.value", "after.left"),
        edge("input.name", "after.right", "map"),
        edge("after.value", "last.left"),
        edge("cut.value", "last.right"),
    ],
}
"""`PLACED`, whose join two more steps read, each beside the records or the list step."""
ROUTED = {
    "nodes": [
        task("g", GATE),
        {
            "id": "r",
            "kind": "route",
            "cases": [{"id": "yes", "when": "g.ok", "graph": branch("a", TITLE, "title")}],
            "otherwise": branch("o", TITLE, "title"),
        },
        *NODES[1:],
    ],
    "edges": [
        *EDGES,
        edge("input.name", "g.answer", "map"),
        edge("input.name", "r.title", "map"),
        edge("r.value", "cut.beside"),
    ],
}
"""`PLACED`, whose list step reads a route's merged value."""
LOOPED = {
    "nodes": [{"id": "l", "kind": "loop", "body": BODY, "until": "done", "carry": {"step": "value"}}, *NODES[1:]],
    "edges": [*EDGES, edge("input.name", "l.step", "map"), edge("l.value", "cut.beside")],
}
"""`PLACED`, whose list step reads a loop's output."""
LISTS = {
    "nodes": [*NODES, task("first", JOIN), task("second", JOIN), task("tag", TAG), task("tagged", JOIN)],
    "edges": [
        *EDGES,
        edge("input.name", "title.title", "map"),
        *_collected("first", "title.value", "title.value"),
        edge("first.value", "cut.beside"),
        *_collected("second", "first.value", "listed.value", "title.value"),
        edge("cut.segments", "tag.segment", "map"),
        edge("second.value", "tag.label"),
        edge("tag.value", "tagged.values", "gather"),
    ],
}
"""`PLACED`, whose list step reads a joined list, and a step per item beside a list of all of them, joined again."""


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The runner reads the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _run(shape: dict[str, Any], rows: Sequence[tuple[str, str]], root: Path) -> tuple[dict[str, Any], set[Any]]:
    """Run `shape` over `rows` of (letters, name); return each node's `value` per element, and the events not good."""
    graph = Graph.model_validate({"inputs": {"spans": "list[json]", "name": "list[json]"}, **shape})
    records = [
        Record(id=f"r{i}", inputs={"spans": ValueInput(value=s), "name": ValueInput(value=n)})
        for i, (s, n) in enumerate(rows)
    ]
    placed = plan(graph, RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)
    values = {bind_input("x", "json", v)[0]: v for row in rows for v in row}
    with served(root / "pool") as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=values, events=EventLog(root / "run", "a1", 1)
        )
        found: dict[str, Any] = {}
        for node, refs in outcome.results.items():
            for r in refs:
                if r.failure is None and r.entry is not None and r.output_identity is not None:
                    outputs = read_outputs(session.store, r.entry, r.output_identity)
                    assert outputs is not None
                    found.setdefault(node, {})[r.job.element] = outputs.get("value")
    kinds = ("failed", "blocked")
    return (
        found,
        {(e.kind, e.job.node, e.job.element) for e in read_events(root / "run") if e.kind in kinds and e.job},
    )


@pytest.mark.contract
@pytest.mark.parametrize(
    "shape",
    [PLACED, READ_AGAIN, ROUTED, LOOPED, LISTS],
    ids=["placed", "read-again", "routed", "looped", "lists"],
)
@pytest.mark.parametrize(
    "letters",
    [
        ("b,c", "d,e,f", ""),
        (BAD, "b,c", "d,e,f"),
        ("b,c", BAD, "d,e,f"),
        ("b,c", "d,e,f", BAD),
        (BAD, "b,c", BAD),
    ],
    ids=["none", "first", "middle", "last", "two"],
)
def test_a_failed_item_ends_only_its_own_record(
    shape: dict[str, Any], letters: tuple[str, ...], tmp_path: Path
) -> None:
    """Every other record gives its joined result, and the failed ones are blocked at the join by their own item."""
    names = [f"{i}|u2" if shape is LOOPED else "yes" if i else "no" for i in range(len(letters))]
    found, ended = _run(shape, list(zip(letters, names, strict=True)), tmp_path)
    bad = {i for i, s in enumerate(letters) if s == BAD}
    assert found["listed"] == {(i,): GOOD[s] for i, s in enumerate(letters) if i not in bad}
    assert {e for k, n, e in ended if (k, n) == ("failed", "frag")} == {(i, 1) for i in bad}
    readers = {n["id"] for n in shape["nodes"]} & {"listed", "after", "last", "second", "tagged"}
    assert {(n, e) for k, n, e in ended if k == "blocked" and n != "tag"} == {(n, (i,)) for n in readers for i in bad}
    assert not [n for k, n, _ in ended if k == "failed" and n != "frag"]
    assert all(set(found[n]) == set(found["listed"]) for n in readers)


@pytest.mark.contract
def test_a_failed_step_before_the_list_ends_only_its_own_record(tmp_path: Path) -> None:
    """A record whose list step never runs, as what it reads beside the records failed, blocks no other record."""
    found, ended = _run(READ_AGAIN, [("b,c", "x"), ("d,e,f", "fail"), ("", "z")], tmp_path)
    assert found["last"] == {(0,): "2:79.0+118.5&x&2", (2,): "0:&z&0"}
    assert ("failed", "title", (1,)) in ended
    assert {e for _, _, e in ended} == {(1,)}
