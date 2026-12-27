"""What a job read is recorded with what gave it, not with another of equal value: each `Absent`, each list member."""

import random
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import BOTH, DROPPED, FLAGS, GATE, KEPT, MAYBE, TITLE, packaged_here
from loops_fixture import BODY
from routes_fixture import branch, edge, task
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.graph import Graph
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.call import RunConfig, TaskCall
from senselab_core.runtime.datasets import from_mapping
from senselab_core.runtime.execution.ancestry import AbsentNode, EntryNode, Lineage, SourceNode, ancestry
from senselab_core.runtime.execution.calls import call
from senselab_core.runtime.execution.executor import Stored
from senselab_core.runtime.execution.portable import LINEAGE, StoredContexts, read_context, recorded_sections
from senselab_core.runtime.execution.provenance_check import check_provenance
from senselab_core.runtime.execution.run import Run, bind_sources, start
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE, served
from senselab_core.vendor.pydra.engine.portable.store import PortableStore

pytestmark = pytest.mark.contract

Row = dict[str, Any]
Gives = Callable[[Row], str | None]
"""The graph input of the record whose job gave the `Absent` a value is, "" for one no job gave, None for a value."""


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _gate(answer: str) -> bool | None:
    return {"yes": True, "no": False}.get(answer)


def _route(source: str, given: Gives, rng: random.Random, name: str) -> tuple[list[Any], list[Any], Gives]:
    """Return a route over the gates `g` and `h` in a random order, its branches reading `source`."""
    gates = rng.choice([[("g", "first")], [("g", "first"), ("h", "second")], [("h", "second"), ("g", "first")]])
    specs = [rng.choice([(TITLE, "title"), (KEPT, "kept")]) for _ in range(len(gates) + 1)]
    cases = [
        {"id": f"c{k}", "when": f"{gate}.ok", "graph": branch("a", *specs[k])} for k, (gate, _) in enumerate(gates)
    ]
    otherwise = branch("o", *specs[-1]) if rng.random() < 0.5 else None

    def gives(row: Row) -> str | None:
        taken = next(((k, field) for k, (_, field) in enumerate(gates) if _gate(row[field]) is not False), None)
        if taken is not None and _gate(row[taken[1]]) is None:
            return taken[1]
        if taken is None and otherwise is None:
            return ""
        return None if specs[-1 if taken is None else taken[0]][0] is KEPT else given(row)

    route = {"id": name, "kind": "route", "cases": cases, "otherwise": otherwise}
    return [route], [edge(source, f"{name}.title")], gives


def _pipeline(source: str, given: Gives, rng: random.Random, name: str) -> tuple[list[Any], list[Any], Gives]:
    """Return a pipeline of two nodes reading `source`, whose first may accept its absence."""
    first, port = rng.choice([(TITLE, "title"), (KEPT, "kept")])
    graph = {
        "inputs": {"title": "json"},
        "nodes": [task("x", first), task("y", TITLE)],
        "edges": [edge("input.title", f"x.{port}"), edge("x.value", "y.title")],
        "outputs": {"value": "y.value"},
    }
    held = [{"id": name, "kind": "pipeline", "graph": graph}]
    return held, [edge(source, f"{name}.title")], (lambda _: None) if first is KEPT else given


def _title(source: str, given: Gives, rng: random.Random, name: str) -> tuple[list[Any], list[Any], Gives]:  # noqa: ARG001 - as `_route`
    """Return a node that `source`'s absence passes through."""
    return [task(name, TITLE)], [edge(source, f"{name}.title")], given


def _both(source: str, given: Gives, rng: random.Random, name: str) -> tuple[list[Any], list[Any], Gives]:
    """Return a node that reads `source` at one port, in a random order, and at the other a step that has a value."""
    ports = rng.sample(["left", "right"], k=2)
    beside = edge("input.first", f"{name}b.title", "map")
    read = [edge(value, f"{name}.{port}") for value, port in zip((source, f"{name}b.value"), ports, strict=True)]
    return [task(f"{name}b", TITLE), task(name, BOTH)], [beside, *read], given


def _flags(rng: random.Random) -> list[bool | Absent]:
    """Return a list of flags, some equal and some absent."""
    causes = [Absent(cause_class="content", cause=cause) for cause in ("no-speech", "unfitted")]
    members: list[bool | Absent] = [True, False, *causes]
    return [rng.choice(members) for _ in range(rng.randint(1, 5))]


def _random(seed: int) -> tuple[Plan, dict[str, Gives], list[Row]]:
    """Return a plan of routes, pipelines, skipped nodes and a loop, what each value read is given by, its records.

    `fe` reads each record's list of flags and `fa` one given to all. Each `k<i>` accepts, and each `d<i>` drops from a
    list over the records, the value of its name in what is returned.
    """
    rng = random.Random(seed)  # noqa: S311 - a test's plan
    nodes = [task("g", GATE), task("h", GATE), task("t", MAYBE), task("lu", TITLE)]
    nodes += [{"id": "l", "kind": "loop", "body": BODY, "until": "done", "carry": {"step": "value"}}]
    edges = [edge("input.first", "g.answer", "map"), edge("input.second", "h.answer", "map")]
    edges += [edge("input.title", "t.maybe", "map"), edge("input.start", "l.step", "map"), edge("l.value", "lu.title")]
    values: dict[str, Gives] = {
        "t.value": lambda row: "title" if row["title"] == "content" else None,
        "lu.value": lambda row: "start" if "a" in row["start"] else None,
    }
    for i in range(rng.randint(2, 4)):
        source = rng.choice(list(values))
        made, into, gives = rng.choice([_route, _route, _pipeline, _title, _both])(source, values[source], rng, f"n{i}")
        nodes += [*made, task(f"n{i}u", TITLE)]
        edges += [*into, edge(f"n{i}.value", f"n{i}u.title")]
        values[f"n{i}u.value"] = gives
    read: dict[str, Gives] = {}
    for i, source in enumerate(rng.sample(list(values)[1:], k=min(3, len(values) - 1))):
        nodes += [task(f"k{i}", KEPT), task(f"d{i}", DROPPED)]
        accepted = rng.choice([source, source.replace("u.", ".")])
        edges += [edge(accepted, f"k{i}.kept"), edge(source, f"d{i}.items", "gather")]
        read[str(i)] = values[source]
    nodes += [task("fe", FLAGS), task("fa", FLAGS)]
    edges += [edge("input.each", "fe.flags", "map"), edge("input.all", "fa.flags")]
    rows = [
        {
            "each": _flags(rng),
            "first": rng.choice(["yes", "no", f"first {i}", "first"]),
            "second": rng.choice(["yes", "no", f"second {i}", "first"]),
            "start": f"{rng.randint(0, 1)}|{rng.choice('ua')}{'0' * i}3",
            "title": rng.choice(["content", f"title {i}"]),
        }
        for i in range(5)
    ]
    outputs = {name: f"{name}.value" for name in ("fe", "fa", *(f"{kind}{i}" for i in read for kind in "kd"))}
    return _plan({"nodes": nodes, "edges": edges, "outputs": outputs}, rows, {"all": _flags(rng)}), read, rows


def _plan(graph: dict[str, Any], rows: list[Row], shared: Row | None = None) -> Plan:
    """Return `graph` planned over a record per row, given those of its inputs that `graph` reads, and `shared`."""
    shared = shared or {}
    used = sorted({e["source"].removeprefix("input.") for e in graph["edges"] if e["source"].startswith("input.")})
    kinds = {k: {"each": "list[list[bool]]", "all": "list[bool]"}.get(k, "list[json]") for k in used}
    document = Graph.model_validate({"inputs": kinds, **graph})
    cells = [{k: row[k] for k in used if k not in shared} for row in rows]
    for held in (c for c in cells if "each" in c):
        held["each"] = [wire_form(v) if isinstance(v, Absent) else v for v in held["each"]]
    records = from_mapping({f"r{i}": held for i, held in enumerate(cells)})
    return plan(document, records, inputs=shared, config=RunConfig(), execution=POOL_PROFILE)


def _runs(tmp_path: Path, placed: Plan) -> tuple[list[Run], PortableStore]:
    """Return `placed` run twice, the second served by the first, each with a complete provenance, and the store."""
    with served(tmp_path / "pool", POOL_PROFILE) as (session, _):
        runs = []
        for _ in range(2):
            runs.append(start(placed, session, values=bind_sources(placed)))
            assert runs[-1].wait(timeout=120).done
            check_provenance(runs[-1].run_dir).require()
        return runs, session.store


def _absent(found: Lineage) -> Iterator[tuple[int | None, list[str | None], list[str]]]:
    """Yield each `Absent` the result of `found` read: its position, and the names and identities it leads to."""
    top = found.nodes[0]
    assert isinstance(top, EntryNode)
    for read in (e for e in top.inputs if e.absent is not None):
        pending, sources = [read.node], []
        while pending:
            node = found.nodes[pending.pop()]
            if isinstance(node, SourceNode):
                sources.append(node)
            pending += [e.node for e in node.inputs] if isinstance(node, EntryNode) else []
        yield read.position, [s.name for s in sources], [s.identity for s in sources]


def _members(found: Lineage) -> list[tuple[int | None, str | None, str | None, str | None]]:
    """Return each member the result of `found` read: its position, absence, and its source's name and identity."""
    top = found.nodes[0]
    assert isinstance(top, EntryNode)
    held = []
    for read in top.inputs:
        source = found.nodes[read.node]
        assert isinstance(source, AbsentNode if read.absent else SourceNode)
        name, identity = (source.name, source.identity) if isinstance(source, SourceNode) else (None, None)
        held.append((read.position, read.absent, name, identity))
    return held


def _given(flags: list[bool | Absent], name: str | None) -> list[tuple[int, str | None, str | None, str | None]]:
    """Return what `_members` returns for `flags` given as the input `name`, member by member."""
    return [
        (i, f"{f.cause_class}: {f.cause}", None, None) if isinstance(f, Absent) else (i, None, name, input_identity(f))
        for i, f in enumerate(flags)
    ]


def _check_lists(placed: Plan, rows: list[Row], run: Run, store: PortableStore) -> None:
    """Compare each member of the lists `fe` and `fa` read, as stored and as this run read it, with the list given.

    A list of JSON values given to all records is one value.
    """
    results = run.results()
    values = bind_sources(placed)
    shared: Any = values[placed.manifest.rows[0].inputs["all"]]
    wanted = {f"r{i}": (row["each"], f"input 'each' of record 'r{i}'") for i, row in enumerate(rows)}
    for record, (flags, name) in wanted.items():
        assert _members(results.lineage("fe", record)) == _given(flags, name)

    def whole(name: str | None) -> list[tuple[int | None, str | None, str | None, str | None]]:
        if any(isinstance(f, Absent) for f in shared):
            return [*_given(shared, name)]
        return [(None, None, name, input_identity(shared))]

    assert _members(results.lineage("fa")) == whole("input 'all'")
    for event in run.events():
        if event.kind != "finished" or event.job is None or event.job.node not in ("fe", "fa"):
            continue
        assert event.entry is not None and event.output is not None
        recorded = recorded_sections(read_context(store, event.entry))[LINEAGE]
        stored = ancestry(StoredContexts(store), Stored(event.entry, event.output, recorded))
        own = whole(None) if event.job.node == "fa" else _given(rows[event.job.element[0]]["each"], None)
        assert _members(stored) == own


def _check(placed: Plan, read: dict[str, Gives], rows: list[Row], run: Run, store: PortableStore) -> None:
    """Compare what each reader's `Absent`s lead to, as stored and as this run read it, with the job that gave it."""
    results = run.results()
    identities = [row.inputs for row in placed.manifest.rows]
    entries = {(e.job.node, e.job.element): e for e in run.events() if e.job is not None and e.entry is not None}

    def given(position: int | None, row: int, field: str) -> tuple[int | None, list[str], list[str]]:
        named = [f"input {field!r} of record 'r{row}'"] if field else []
        return position, named, [identities[row][field]] if field else []

    for i, gives in read.items():
        absent = {row: field for row, held in enumerate(rows) if (field := gives(held)) is not None}
        dropped = [given(row, row, field) for row, field in absent.items()]
        found = results.lineage(f"d{i}")
        assert found.complete and list(_absent(found)) == dropped
        [event] = [e for (node, _), e in entries.items() if node == f"d{i}"]
        if event.kind == "finished":  # a served entry holds what the job that made it read
            assert event.entry is not None and event.output is not None
            recorded = recorded_sections(read_context(store, event.entry))[LINEAGE]
            stored = ancestry(StoredContexts(store), Stored(event.entry, event.output, recorded))
            assert stored.complete
            assert [(at, ids) for at, _, ids in _absent(stored)] == [(at, ids) for at, _, ids in dropped]
        for row in range(len(rows)):
            found = results.lineage(f"k{i}", f"r{row}")
            assert found.complete
            assert list(_absent(found)) == ([given(None, row, absent[row])] if row in absent else [])


def test_answers_of_one_cause_behind_a_route_are_each_records_own(tmp_path: Path) -> None:
    """A route's readers name the gate of their own record, whose answers differ and are absent for one cause."""
    route = {"id": "r", "kind": "route", "cases": [{"id": "c", "when": "g.ok", "graph": branch("a", TITLE, "title")}]}
    graph = {
        "nodes": [task("g", GATE), route, task("u", TITLE), task("k0", KEPT), task("d0", DROPPED)],
        "edges": [
            edge("input.first", "g.answer", "map"),
            edge("input.title", "r.title", "map"),
            edge("r.value", "u.title"),
            edge("r.value", "k0.kept"),
            edge("u.value", "d0.items", "gather"),
        ],
        "outputs": {"k0": "k0.value", "d0": "d0.value"},
    }
    rows = [{"first": first, "title": f"x{i}"} for i, first in enumerate(["q1", "q2", "yes", "q3"])]
    placed = _plan(graph, rows)
    runs, store = _runs(tmp_path, placed)
    for run in runs:
        _check(placed, {"0": lambda row: None if row["first"] == "yes" else "first"}, rows, run, store)


@pytest.mark.parametrize("seed", range(2))
def test_each_absence_leads_to_the_job_that_gave_it(tmp_path: Path, seed: int) -> None:
    """Behind routes, pipelines, skipped nodes and loops, each record's absence leads to its own input."""
    placed, read, rows = _random(seed)
    runs, store = _runs(tmp_path, placed)
    for run in runs:
        _check(placed, read, rows, run, store)
        _check_lists(placed, rows, run, store)


@pytest.mark.parametrize("seed", range(3))
def test_each_member_of_a_list_given_to_a_call_is_named_in_order(tmp_path: Path, seed: int) -> None:
    """A direct call's lineage has a line for each member of its list, an absent one with its cause."""
    flags = _flags(random.Random(seed))  # noqa: S311 - a test's list
    asked = TaskCall.model_validate({"task": FLAGS.name, "inputs": {"flags": flags}})
    with served(tmp_path / "pool", POOL_PROFILE) as (session, _):
        for _ in range(2):
            found = call(asked, profile=POOL_PROFILE, session=session).lineage()
            assert _members(found) == _given(flags, "a value given to the call")
            assert found.complete and not found.reused
    lines = [line.strip() for line in str(found).splitlines()[1:]]
    assert [line.partition(":")[0] for line in lines] == [f"flags[{i}]" for i in range(len(flags))]
