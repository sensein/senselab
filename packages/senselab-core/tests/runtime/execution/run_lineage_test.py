"""`ResultSet.lineage`: where an output of a run comes from, each value followed to the job of the run that gave it."""

import random
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import BOTH, DROPPED, HEAR, JOIN, KEPT, MAYBE, SPLIT, STEP, THRESHOLDED, TITLE, packaged_here
from lineage_fixture import EQUAL, lineage_plan
from loops_fixture import BODY, loop_plan, looped
from routes_fixture import TWO_CASES, edge, route_plan, task
from senselab_core.kernel.dataset import Record, StoredInput, ValueInput
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.ancestry import (
    AbsentNode,
    Edge,
    EntryNode,
    Lineage,
    Node,
    SourceNode,
    UnrecordedNode,
)
from senselab_core.runtime.execution.provenance_check import check_provenance
from senselab_core.runtime.execution.results import Output, ResultSet, read_results
from senselab_core.runtime.execution.run import bind_sources, start
from senselab_core.runtime.planner import Plan, plan
from senselab_core.runtime.provenance import PROV_DIR, document_job
from senselab_core.testing.pools import POOL_PROFILE, served
from senselab_core.vendor.pydra.engine.portable.reuse import Miss
from senselab_core.vendor.pydra.engine.portable.store import PortableStore

pytestmark = pytest.mark.contract


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _results(tmp_path: Path, *plans: Plan) -> list[ResultSet]:
    """Run `plans` in turn on one pool and one store; return the results of each."""
    found = []
    with served(tmp_path / "pool", POOL_PROFILE) as (session, _):
        for placed in plans:
            run = start(placed, session, values=bind_sources(placed))
            assert run.wait(timeout=120).done
            found.append(run.results())
    return found


def _read(found: Lineage, node: Node, port: str | None = None) -> list[tuple[Edge, Node]]:
    """Return each value `node` read, on `port` or any, with the node it came from."""
    assert isinstance(node, EntryNode)
    return [(e, found.nodes[e.node]) for e in node.inputs if port is None or e.port == port]


def _names(found: Lineage) -> list[str | None]:
    return [n.name for n in found.nodes if isinstance(n, SourceNode)]


CHAIN: tuple[list[dict[str, Any]], list[dict[str, Any]]] = (
    [task("t", TITLE), task("u", TITLE)],
    [edge("input.name", "t.title", "map"), edge("t.value", "u.title")],
)


def test_a_row_of_a_run_is_followed_to_its_record(tmp_path: Path) -> None:
    """The lineage of one record's output names its jobs' entries and the record's own input."""
    [results] = _results(tmp_path, lineage_plan(*CHAIN, ["x", "y"], outputs={"value": "u.value"}))
    found = results.lineage("value", "r1")
    top, below, source = found.nodes
    assert isinstance(top, EntryNode) and isinstance(below, EntryNode)
    [(_, given)] = [(r, o) for r, o in results if r.id == "r1"]
    assert isinstance(given, Output) and top.stored.entry == given.entries["value"]
    assert [(n.node, n.element) for n in (top, below)] == [("u", (1,)), ("t", (1,))]
    assert isinstance(source, SourceNode) and source.name == "input 'name' of record 'r1'"
    assert found.complete and not found.reused


def test_a_records_lineage_reads_its_own_provenance_alone(tmp_path: Path) -> None:
    """It is the same when the provenance of every other record of the run cannot be read."""
    [results] = _results(tmp_path, lineage_plan(*CHAIN, ["x", "y", "z"], outputs={"value": "u.value"}))
    assert results.run is not None
    whole = results.lineage("value", "r1")
    documents = (results.run.run_dir / PROV_DIR).iterdir()
    others = {p: text for p in documents if '"@value":[1]' not in (text := p.read_text())}
    assert len(others) >= 4  # noqa: PLR2004 - two jobs of each of the two others
    for document in others:
        document.write_text("{")
    again = results.run.results()
    assert whole.complete and again.lineage("value", "r1") == whole
    with pytest.raises(ValueError, match="not canonical"):
        again.lineage("value", "r0")
    for document, text in others.items():
        document.write_text(text)


def test_a_document_about_another_job_than_its_name_says_is_refused(tmp_path: Path) -> None:
    """With the names of two records' documents swapped, neither lineage is given and the check names both."""
    [results] = _results(tmp_path, lineage_plan(*CHAIN, ["x", "y"], outputs={"value": "u.value"}))
    assert results.run is not None
    folder, swapped = results.run.run_dir / PROV_DIR, tmp_path / "swapped"
    [first], [second] = ([p for p in folder.iterdir() if p.name.startswith(document_job("t", [i]))] for i in (0, 1))

    def swap() -> None:
        first.rename(swapped)
        second.rename(first)
        swapped.rename(second)

    swap()
    again = results.run.results()
    for index in (0, 1):
        said = rf"named for t\[{index}\] is about t\[{1 - index}\]: {(first, second)[index].name}"
        with pytest.raises(ValueError, match=said):
            again.lineage("value", f"r{index}")
        assert any(re.search(said, p) for p in check_provenance(results.run.run_dir).problems)
    swap()
    assert again.lineage("value", "r0").complete


def test_a_job_without_a_document_of_its_own_is_a_problem(tmp_path: Path) -> None:
    """Under the names of an earlier version no job has one: each is named, and a lineage says which it lacks."""
    [results] = _results(tmp_path, lineage_plan(*CHAIN, ["x", "y"], outputs={"value": "u.value"}))
    assert results.run is not None
    own = {n: document_job(n, [0]) for n in "tu"}
    for node, name in own.items():
        [path] = [p for p in (results.run.run_dir / PROV_DIR).iterdir() if p.name.startswith(name)]
        old = path.rename(path.with_name(path.name[len(name) :]))
        assert check_provenance(results.run.run_dir).problems == (f"{node}[0] has no document of its own",)
        if node == "t":
            assert not results.run.results().lineage("value", "r0").complete
        else:
            with pytest.raises(LookupError, match=r"no document about u\[0\]"):
                results.run.results().lineage("value", "r0")
        old.rename(path)


def test_records_of_equal_input_are_each_named(tmp_path: Path) -> None:
    """Two records of equal input share their entries; each one's lineage names its own record."""
    [results] = _results(tmp_path, lineage_plan(*CHAIN, ["x", "x"], outputs={"value": "u.value"}))
    for name in ("r0", "r1"):
        found = results.lineage("value", name)
        assert _names(found) == [f"input 'name' of record {name!r}"] and not found.reused


def test_a_gather_names_each_member_and_each_drop_by_its_record(tmp_path: Path) -> None:
    """An output made once follows each member, kept and dropped, to its record, equal ones in record order."""
    nodes, edges = [task("t", MAYBE), task("d", DROPPED)], [edge("input.name", "t.maybe", "map")]
    names, edges = ["x", "content", "x", "content"], [*edges, edge("t.value", "d.items", "gather")]
    [results] = _results(tmp_path, lineage_plan(nodes, edges, names, outputs={"joined": "d.value"}))
    found = results.lineage("joined")
    read = [(e.position, _names(Lineage((s,)))) for e, n in _read(found, found.nodes[0]) for _, s in _read(found, n)]
    wanted = [(None, "r0"), (None, "r2"), (1, "r1"), (3, "r3")]
    assert read == [(position, [f"input 'name' of record {record!r}"]) for position, record in wanted]


def test_a_groups_output_follows_the_groups_records(tmp_path: Path) -> None:
    """An output of a node that runs per group is asked for by the group's value and names its records alone."""
    nodes = [task("t", TITLE), {**task("j", JOIN), "over": "site"}]
    edges = [edge("input.name", "t.title", "map"), edge("t.value", "j.values")]
    placed = lineage_plan(nodes, edges, ["a", "b", "c"], outputs={"value": "j.value"}, groups=["p", "q", "p"])
    [results] = _results(tmp_path, placed)
    assert _names(results.lineage("value", "p")) == [f"input 'name' of record {r!r}" for r in ("r0", "r2")]


def test_a_served_entry_shows_what_this_run_read_and_what_it_was_first_made_from(tmp_path: Path) -> None:
    """A job served an entry another run made from something else of equal content shows both, at any depth."""
    first = lineage_plan(*CHAIN, ["x"], outputs={"value": "u.value"})
    nodes = [task("u", TITLE), task("z", TITLE)]
    edges = [edge("input.name", "u.title", "map"), edge("u.value", "z.title")]
    _, results = _results(tmp_path, first, lineage_plan(nodes, edges, ["t:x"], outputs={"value": "z.value"}))
    found = results.lineage("value", "r0")
    [(_, below)] = _read(found, found.nodes[0])
    [(_, source)] = _read(found, below)
    assert isinstance(below, EntryNode) and below.first_inputs is not None and found.reused
    assert isinstance(source, SourceNode) and source.name == "input 'name' of record 'r0'"
    made_from = found.nodes[below.first_inputs[0].node]
    assert isinstance(made_from, EntryNode) and (made_from.node, made_from.run) == ("t", f"plan:{first.hash}")
    assert _names(found) == [source.name, None]


def test_a_job_that_lost_its_address_reads_the_entry_that_was_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that made a result another run had stored meanwhile records the kept entry as served, and leads to it."""
    first = lineage_plan(*CHAIN, ["x"], outputs={"value": "u.value"})
    nodes = [task("u", TITLE), task("z", TITLE)]
    edges = [edge("input.name", "u.title", "map"), edge("u.value", "z.title")]
    second = lineage_plan(nodes, edges, ["t:x"], outputs={"value": "z.value"})
    with served(tmp_path / "pool", POOL_PROFILE) as (session, _):
        assert start(first, session, values=bind_sources(first)).wait(timeout=120).done
        monkeypatch.setattr(PortableStore, "find", lambda *_, **__: Miss())
        run = start(second, session, values=bind_sources(second))
        assert run.wait(timeout=120).done
    report = check_provenance(run.run_dir)
    assert report.complete and (report.executions, report.reuses) == (2, 1)
    assert [(e.kind, e.reuse) for e in run.events() if e.node == "u" and e.entry] == [("cache_hit", "exact")]
    found = run.results().lineage("value", "r0")
    [(_, below)] = _read(found, found.nodes[0])
    assert found.complete and isinstance(below, EntryNode) and below.run == f"plan:{first.hash}"
    assert below.first_inputs is not None and _names(found)[0] == "input 'name' of record 'r0'"
    [reuse] = [d for d in (run.run_dir / PROV_DIR).iterdir() if '"senselab:Reuse"' in d.read_text()]
    held = reuse.read_bytes()
    reuse.unlink()
    [problem] = check_provenance(run.run_dir).problems
    reuse.write_bytes(held)
    assert problem.endswith(f"of lineage {below.stored.lineage[:12]}")


def test_two_producers_of_equal_bytes_are_each_followed(tmp_path: Path) -> None:
    """A job that read equal bytes from two jobs leads to both."""
    [results] = _results(tmp_path, lineage_plan(*EQUAL, ["x"], outputs={"value": "b.value"}))
    found = results.lineage("value", "r0")
    assert [n.node for _, n in _read(found, found.nodes[0]) if isinstance(n, EntryNode)] == ["t", "j"]


def test_an_item_of_a_list_is_followed_to_the_job_that_cut_it(tmp_path: Path) -> None:
    """A gather over the elements of a list leads through each element's job to the item it read."""
    nodes = [task("s", SPLIT), task("h", HEAR), task("j", JOIN)]
    edges = [
        edge("input.name", "s.spans", "map"),
        edge("s.segments", "h.audio", "map"),
        edge("h.value", "j.values", "gather"),
    ]
    [results] = _results(tmp_path, lineage_plan(nodes, edges, ["b,c"], outputs={"value": "j.value"}))
    found = results.lineage("value", "r0")
    items = [e.item for _, n in _read(found, found.nodes[0]) for e, _ in _read(found, n)]
    assert items == [0, 1] and _names(found) == ["input 'name' of record 'r0'"]


def test_a_loops_rounds_lead_back_to_the_record(tmp_path: Path) -> None:
    """The reader of a loop's result leads through its rounds, the last first, each to the round before."""
    [results] = _results(tmp_path, loop_plan(looped(), ["0|u3", "0|u2"]))
    found = results.lineage("value", "r0")
    assert [n.node for n in found.nodes if isinstance(n, EntryNode)] == ["k", "l/r2/s", "l/r1/s", "l/r0/s"]
    assert _names(found) == ["input 'start' of record 'r0'"]


def test_a_loop_at_a_fixed_point_ends(tmp_path: Path) -> None:
    """The third round is served the second's entry; the run's own reads still lead through each to the record."""
    [results] = _results(tmp_path, loop_plan(looped(4), ["0|c1"]))
    found = results.lineage("value", "r0")
    node, steps = found.nodes[0], 0
    while isinstance(node, EntryNode):
        [(_, node)], steps = _read(found, node), steps + 1
    assert steps == 4 and isinstance(node, SourceNode) and node.name == "input 'start' of record 'r0'"


def test_an_absent_output_leads_to_what_made_it_absent(tmp_path: Path) -> None:
    """An output absent through a job is the lineage of the entry that stored the absence, else its cause."""
    nodes = [task("t", MAYBE), task("m", TITLE)]
    edges = [edge("input.name", "t.maybe", "map"), edge("t.value", "m.title")]
    stored = lineage_plan(nodes, edges, ["content"], outputs={"value": "m.value"})
    unfitted = DatasetProfile(name="unfitted", fitted={"threshold": None})
    nodes, edges = [task("t", THRESHOLDED)], [edge("input.name", "t.level", "map")]
    unstored = lineage_plan(nodes, edges, ["x"], unfitted, {"value": "t.value"})
    first, second = _results(tmp_path, stored, unstored)
    top = first.lineage("value", "r0").nodes[0]
    assert isinstance(top, EntryNode) and top.node == "t"
    assert second.lineage("value", "r0").nodes == (AbsentNode("content", "unfitted"),)


INNER = {
    "inputs": {"title": "json"},
    "nodes": [task("x", TITLE), task("y", TITLE)],
    "edges": [edge("input.title", "x.title"), edge("x.value", "y.title")],
    "outputs": {"value": "y.value"},
}
SKIPPED = {
    "nodes": ([task("u", TITLE), task("w", TITLE)], [edge("t.value", "u.title"), edge("u.value", "w.title")], "w"),
    "pipeline": ([{"id": "p", "kind": "pipeline", "graph": INNER}], [edge("t.value", "p.title")], "p"),
}
"""What runs between `t`, which may store an absence, and its reader, and is skipped by it: nodes, edges, the last."""


@pytest.mark.parametrize("between", SKIPPED)
def test_an_absence_through_a_skipped_node_leads_to_the_records_own_input(tmp_path: Path, between: str) -> None:
    """Records of repeated input share an absence, and each reader and gather of it still ends at its own record."""
    names = random.Random(850).choices(["content", "x", "y"], k=7)  # noqa: S311 - a test's input
    assert names.count("content") > 1
    nodes, edges, last = SKIPPED[between]
    nodes = [task("t", MAYBE), *nodes, task("k", KEPT), task("d", DROPPED)]
    edges = [
        edge("input.name", "t.maybe", "map"),
        *edges,
        edge(f"{last}.value", "k.kept"),
        edge(f"{last}.value", "d.items", "gather"),
    ]
    outputs = {"absent": f"{last}.value", "value": "k.value", "joined": "d.value"}
    [results] = _results(tmp_path, lineage_plan(nodes, edges, names, outputs=outputs))
    for output in ("absent", "value"):
        for i in range(len(names)):
            found = results.lineage(output, f"r{i}")
            assert found.complete and _names(found) == [f"input 'name' of record 'r{i}'"]
    joined = results.lineage("joined")
    read = [(e.position, _names(Lineage((s,)))) for e, n in _read(joined, joined.nodes[0]) for _, s in _read(joined, n)]
    absent = [i for i, name in enumerate(names) if name == "content"]
    assert joined.complete
    assert [r for r in read if r[0] is not None] == [(i, [f"input 'name' of record 'r{i}'"]) for i in absent]
    assert sorted(map(str, _names(joined))) == [f"input 'name' of record 'r{i}'" for i in range(len(names))]


def test_an_absent_list_leads_to_its_first_absent_member(tmp_path: Path) -> None:
    """A node, or a pipeline of two that read the list, is absent by the first member that is, of equal ones."""
    inner = {
        "inputs": {"values": "list[json]"},
        "nodes": [task("x", JOIN), task("y", JOIN)],
        "edges": [edge("input.values", "x.values"), edge("input.values", "y.values")],
        "outputs": {"value": "y.value"},
    }
    nodes = [task("t", MAYBE), task("j", JOIN), {"id": "p", "kind": "pipeline", "graph": inner}]
    edges = [
        edge("input.name", "t.maybe", "map"),
        edge("t.value", "j.values", "gather"),
        edge("t.value", "p.values", "gather"),
    ]
    outputs = {"node": "j.value", "pipeline": "p.value"}
    names = ["x", "content", "content"]
    [results] = _results(tmp_path, lineage_plan(nodes, edges, names, outputs=outputs))
    for output in outputs:
        found = results.lineage(output)
        assert found.complete and _names(found) == ["input 'name' of record 'r1'"]


def test_the_items_of_an_absent_list_lead_to_what_made_it_absent(tmp_path: Path) -> None:
    """A gather of the items of a record's absent list dropped them all, by the record's own input."""
    nodes = [task("t", MAYBE), task("s", SPLIT), task("h", HEAR), task("d", DROPPED)]
    edges = [edge("input.name", "t.maybe", "map"), edge("t.value", "s.spans"), edge("s.segments", "h.audio", "map")]
    edges = [*edges, edge("h.value", "d.items", "gather")]
    names = ["content", "environment"]
    [results] = _results(tmp_path, lineage_plan(nodes, edges, names, outputs={"value": "d.value"}))
    for name in ("r0", "r1"):
        found = results.lineage("value", name)
        [(read, given)] = _read(found, found.nodes[0])
        assert found.complete and read.dropped and _names(Lineage((given,))) == []
        assert [_names(Lineage((s,))) for _, s in _read(found, given)] == [[f"input 'name' of record {name!r}"]]


def test_a_skipped_pipeline_leads_to_what_another_node_of_it_reads(tmp_path: Path) -> None:
    """A node whose own input is there is absent with its pipeline, by the input that is not."""
    inner = {
        "inputs": {"given": "json", "missing": "json"},
        "nodes": [task("x", TITLE), task("y", TITLE)],
        "edges": [edge("input.missing", "x.title"), edge("input.given", "y.title")],
        "outputs": {"value": "y.value"},
    }
    nodes = [task("t", MAYBE), task("s", TITLE), {"id": "p", "kind": "pipeline", "graph": inner}]
    edges = [edge("input.name", "t.maybe", "map"), edge("input.name", "s.title", "map")]
    edges += [edge("t.value", "p.missing"), edge("s.value", "p.given")]
    [results] = _results(tmp_path, lineage_plan(nodes, edges, ["content"] * 2, outputs={"value": "p.value"}))
    for name in ("r0", "r1"):
        found = results.lineage("value", name)
        assert found.complete and _names(found) == [f"input 'name' of record {name!r}"]


@pytest.mark.parametrize("skipped", [True, False])
def test_a_loop_that_ended_absent_leads_through_the_records_own_rounds(tmp_path: Path, skipped: bool) -> None:
    """Loops that end at one shared round are each followed through the rounds they took, to their own start."""
    graph = looped()
    graph["nodes"] = [graph["nodes"][0], task("u", TITLE), task("k", KEPT)]
    source = "u.value" if skipped else "l.value"
    graph["edges"] = [graph["edges"][0], edge("l.value", "u.title"), edge(source, "k.kept")]
    starts = [f"{n}|a3" for n in (2, 1, 0, 1, 2)]
    [results] = _results(tmp_path, loop_plan(graph, starts))
    for i, start_ in enumerate(starts):
        found = results.lineage("value", f"r{i}")
        node, path = found.nodes[0], []
        while isinstance(node, EntryNode):
            path.append((node.node, node.element))
            node = found.nodes[node.inputs[0].node]
        assert len(path) == 1 + 3 - int(start_[0])
        assert found.complete and isinstance(node, SourceNode) and node.name == f"input 'start' of record 'r{i}'"


def test_an_absent_gate_leads_to_the_records_own_answer(tmp_path: Path) -> None:
    """A route whose gate is absent makes its reader absent by the gate's job of that record."""
    [results] = _results(tmp_path, route_plan(TWO_CASES, [("maybe", "no"), ("maybe", "no")]))
    for i in range(2):
        found = results.lineage("value", f"r{i}")
        assert found.complete and _names(found) == [f"input 'first' of record 'r{i}'"]


def test_of_two_nodes_of_a_loop_that_share_an_entry_the_one_that_ended_it_is_named(tmp_path: Path) -> None:
    """The absence that ended a loop is its `until` node's, though another node of the round was served its entry."""
    body = {**BODY, "nodes": [task("s", STEP), task("q", STEP)], "outputs": {"value": "s.value", "done": "q.done"}}
    body["edges"] = [edge("input.step", "s.step"), edge("input.step", "q.step")]
    graph = looped()
    graph["nodes"] = [{**graph["nodes"][0], "body": body}, task("u", TITLE), task("k", KEPT), task("i", KEPT)]
    graph["edges"] = [
        graph["edges"][0],
        edge("l.value", "u.title"),
        edge("u.value", "k.kept"),
        edge("l.value", "i.kept"),
    ]
    graph["outputs"] = {"absent": "u.value", "through": "k.value", "direct": "i.value"}
    [results] = _results(tmp_path, loop_plan(graph, ["0|a1"]))
    for output in graph["outputs"]:
        found = results.lineage(output, "r0")
        assert found.complete and _names(found) == ["input 'start' of record 'r0'"]
    assert results.run is not None
    [absent] = [e.absent for e in results.run.events() if e.absent is not None]
    assert absent.source == "l/r0/q[0].done"


def test_equal_gates_that_are_both_absent_are_told_apart(tmp_path: Path) -> None:
    """Of two gates of a route that share one absence, the first is the one that made its reader absent."""
    [results] = _results(tmp_path, route_plan(TWO_CASES, [("maybe", "maybe")]))
    found = results.lineage("value", "r0")
    assert found.complete and _names(found) == ["input 'first' of record 'r0'"]


def test_a_value_whose_job_the_events_do_not_name_is_not_complete(tmp_path: Path) -> None:
    """Where no event says which job gave a value, its lineage ends there, not at the run that first made it."""
    placed = lineage_plan(*CHAIN, ["x"], outputs={"value": "u.value"})
    [results] = _results(tmp_path, placed)
    assert results.run is not None
    known = [e for e in results.run.events() if e.job is None or e.job.node != "t"]
    found = read_results(placed, known, lambda *_: None, results.run).lineage("value", "r0")
    [(edge_, last)] = _read(found, found.nodes[0])
    assert edge_.output is None and not found.complete
    assert isinstance(last, UnrecordedNode) and last.reason == "job-unknown"


def test_what_has_no_lineage_is_named(tmp_path: Path) -> None:
    """An unknown output or record, one that failed, and results of no run are each a `LookupError` that says so."""
    nodes = [task("t", TITLE), task("u", TITLE)]
    edges = [edge("input.name", "t.title", "map"), edge("t.value", "u.title")]
    placed = lineage_plan(nodes, edges, ["fail", "x"], outputs={"value": "u.value"})
    [results] = _results(tmp_path, placed)
    asked: Mapping[tuple[str, str | None], str] = {
        ("other", "r1"): "other",
        ("value", "r9"): "it has",
        ("value", None): "it has",
        ("value", "r0"): "blocked",
    }
    for (output, record), says in asked.items():
        with pytest.raises(LookupError, match=says):
            results.lineage(output, record)
    assert results.lineage("value", "r1").complete
    with pytest.raises(LookupError, match="not of a run"):
        ResultSet([(Record(id="a"), Output({"value": 1}))]).lineage("value", "a")


@pytest.mark.parametrize("stored", ["left", "right"])
@pytest.mark.parametrize("elsewhere", ["y", "x"], ids=["two branches", "diamond"])
def test_only_the_paths_through_a_stored_input_are_marked(tmp_path: Path, stored: str, elsewhere: str) -> None:
    """Every path through an entry another run made is marked and no other, also where both lead to one entry."""
    made = "right" if stored == "left" else "left"
    nodes = [task("t", TITLE), task("j", JOIN)]
    edges = [edge("input.name", "t.title", "map"), {**edge("t.value", "j.values", "collect"), "position": 0}]
    graph = {
        "inputs": {"name": "list[json]", "other": "list[json]"},
        "nodes": [task("t", TITLE), task("b", BOTH)],
        "edges": [
            edge("input.name", "t.title", "map"),
            edge("t.value", f"b.{made}"),
            edge("input.other", f"b.{stored}", "map"),
        ],
        "outputs": {"value": "b.value"},
    }
    with served(tmp_path / "pool", POOL_PROFILE) as (session, _):

        def ran(placed: Plan) -> ResultSet:
            run = start(placed, session, values=bind_sources(placed))
            assert run.wait(timeout=120).done
            return run.results()

        [(_, first)] = ran(lineage_plan(nodes, edges, [elsewhere], outputs={"value": "j.value"}))
        assert isinstance(first, Output)
        entry = first.entries["value"]
        other = StoredInput(
            checksum=entry.checksum,
            fingerprint=entry.fingerprint,
            outputs=first.identities["value"],
            port="value",
        )
        record = Record(id="r0", inputs={"name": ValueInput(value="x"), "other": other})
        placed = plan(
            Graph.model_validate(graph), RecordSet([record]), execution=POOL_PROFILE, store=Path(session.store.path)
        )
        results = ran(placed)
    found = results.lineage("value", "r0")
    top = found.nodes[0]
    [(_, plain)], [(_, joined)] = _read(found, top, made), _read(found, top, stored)
    assert isinstance(top, EntryNode) and isinstance(plain, EntryNode) and isinstance(joined, EntryNode)
    assert top.first_inputs is None and plain.first_inputs is None and joined.first_inputs is not None
    assert [n for _, n in _read(found, plain)] == [
        SourceNode(placed.manifest.rows[0].inputs["name"], "input 'name' of record 'r0'")
    ]
    [behind] = [found.nodes[e.node] for e in joined.first_inputs]
    assert isinstance(behind, EntryNode) and behind.first_inputs is not None and joined.inputs == behind.inputs == ()
    assert (behind.stored == plain.stored) == (elsewhere == "x")
    assert str(found).count("the same content was first made from") == 2  # noqa: PLR2004 - the join and its title
