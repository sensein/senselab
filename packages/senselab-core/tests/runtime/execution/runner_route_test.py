"""Routes compiled onto pydra: each case's nodes gated by `when=`/`unless=`, the outputs merged by `select(n)`."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from elements_fixture import GATE, HEAR, JOIN, SPLIT, TITLE, packaged_here
from routes_fixture import CLASSIFIED, ONE_CASE, TWO_CASES, branch, edge, route_plan, task
from runs_fixture import ended as _ended
from runs_fixture import forget, run_results
from runs_fixture import run_served as _run
from runs_fixture import sent as _sent
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import read_events, run_dir_of
from senselab_core.runtime.execution.records import add_plan_entity
from senselab_core.runtime.execution.results import Output, ResultSet
from senselab_core.runtime.planner import NotRunYet, plan, resume
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.pools import POOL_PROFILE, served, session_root

pytestmark = pytest.mark.contract

NOT_ROUTED = Absent(cause_class="content", cause="not-routed")
UNFITTED = Absent(cause_class="content", cause="unfitted")


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _causes(outcome: runner.RunOutcome, node: str) -> dict[tuple[int, ...], str]:
    return {e: a.cause for e, a in outcome.absent.get(node, {}).items()}


ROWS = [("yes", "yes"), ("no", "yes"), ("yes", "no"), ("no", "no")]
"""Both gates true, the second alone, the first alone, neither."""


def test_route_runs_only_first_true_case(tmp_path: Path) -> None:
    """Each record runs the first case whose gate is true, else `otherwise`; no other case's job is sent."""
    outcome, values, events = _run(route_plan(TWO_CASES, ROWS), tmp_path)
    assert outcome.done
    assert values["r/first/a"] == {(0,): "t:x0", (2,): "t:x2"} and _sent(events, "r/first/a") == {(0,), (2,)}
    assert values["r/second/b"] == {(1,): "m:x1"} and _sent(events, "r/second/b") == {(1,)}
    assert values["r/otherwise/o"] == {(3,): "k:x3"} and _sent(events, "r/otherwise/o") == {(3,)}
    assert _causes(outcome, "r/first/a") == {(1,): "not-routed", (3,): "not-routed"}
    assert _causes(outcome, "r/second/b") == {(0,): "not-routed", (2,): "not-routed", (3,): "not-routed"}
    assert _causes(outcome, "r/otherwise/o") == {(0,): "not-routed", (1,): "not-routed", (2,): "not-routed"}
    assert values["k"] == {(0,): "t:t:x0", (1,): "t:m:x1", (2,): "t:t:x2", (3,): "t:k:x3"}
    for node in ("r/first/a", "r/second/b", "r/otherwise/o"):
        assert set(_ended(events, node)) == {(i,) for i in range(len(ROWS))}


def test_route_without_otherwise_gives_not_routed(tmp_path: Path) -> None:
    """With no `otherwise` and every gate false, the route's value is `Absent(not-routed)`: propagated, or accepted.

    An absent gate makes its case's job and the route's value its own `Absent`.
    """
    rows = [("yes", ""), ("no", ""), ("unknown", "")]
    outcome, values, events = _run(route_plan(ONE_CASE, rows), tmp_path)
    assert outcome.done
    assert values["r/yes/a"] == {(0,): "t:x0"} and _sent(events, "r/yes/a") == {(0,)}
    assert _causes(outcome, "r/yes/a") == {(1,): "not-routed", (2,): UNFITTED.cause}
    assert values["k"] == {(0,): "t:t:x0"} and _causes(outcome, "k") == {(1,): "not-routed", (2,): UNFITTED.cause}
    assert values["q"] == {(0,): "k:t:x0", (1,): "absent:not-routed", (2,): f"absent:{UNFITTED.cause}"}
    assert _ended(events, "q") == dict.fromkeys([(0,), (1,), (2,)], "finished")


def test_resume_takes_recorded_branch(tmp_path: Path) -> None:
    """A resume reads each gate from the store: it executes no job, and every record takes the branch it took."""
    store = tmp_path / "store"
    placed = route_plan(TWO_CASES, ROWS)
    with served(tmp_path / "pool", store=store) as (session, _):
        first = placed.run(session, store=store)
        assert first.wait(60).done
        resumed = resume(placed.hash, execution=POOL_PROFILE, store=store, session=session)
        assert resumed.wait(60).done
    events = read_events(resumed.run_dir)
    last = max(e.ordinal for e in events)
    before = [e for e in events if e.ordinal != last]
    after = [e for e in events if e.ordinal == last]
    assert not [e for e in after if e.kind == "finished"]
    served_kinds = {"finished": "cache_hit", "cache_hit": "cache_hit", "absent": "absent"}
    for node in ("g", "h", "r/first/a", "r/second/b", "r/otherwise/o", "k"):
        assert _ended(after, node) == {e: served_kinds[k] for e, k in _ended(before, node).items()}, node
    assert _ended(after, "r/first/a") == {(0,): "cache_hit", (1,): "absent", (2,): "cache_hit", (3,): "absent"}
    given = [[o.outputs["value"] if isinstance(o, Output) else o for _, o in run.results()] for run in (first, resumed)]
    assert given[1] == given[0] and all(isinstance(o, Output) for _, o in resumed.results())


def test_route_branch_ids_in_provenance(tmp_path: Path) -> None:
    """Each activity of a routed node names its branch in its node id, `<route>/<case>/<node>`; a gated job has none."""
    placed = route_plan(TWO_CASES, ROWS)
    outcome, _, _ = _run(placed, tmp_path)
    assert outcome.done
    entity = ProvStore()
    add_plan_entity(entity, placed.hash)
    run_dir = run_dir_of(placed.hash, session_root(tmp_path / "pool"))
    entity.write(run_dir)
    named: dict[str, int] = {}
    for activity in ProvStore.read(run_dir).activities():
        [association] = cast("list[dict[str, Any]]", activity.node()["prov:qualifiedAssociation"])
        node = association["prov:hadRole"]["senselab:nodeId"]
        named[node] = named.get(node, 0) + 1
    assert named == {"g": 4, "h": 4, "r/first/a": 2, "r/second/b": 1, "r/otherwise/o": 1, "k": 4}


def test_route_output_as_graph_output_is_refused_at_plan() -> None:
    """A graph output naming a route's output is refused at plan: the run reads each graph output from one node."""
    document = {**ONE_CASE, "outputs": {"value": "r.value"}}
    with pytest.raises(NotRunYet, match="route"):
        route_plan(document, [("yes", "")])


def _one_case(held: dict[str, Any]) -> dict[str, Any]:
    return {"id": "r", "kind": "route", "cases": [{"id": "yes", "when": "g.ok", "graph": held}]}


UNPAIRED = {
    "over-reader": {
        "inputs": {"first": "list[json]", "title": "list[json]"},
        "nodes": [task("g", GATE), _one_case(branch("a", TITLE, "title")), task("j", JOIN, over="participant")],
        "edges": [
            edge("input.first", "g.answer", "map"),
            edge("input.title", "r.title", "map"),
            edge("r.value", "j.values"),
        ],
    },
    "gate-per-group": {
        "inputs": {"first": "list[json]", "title": "list[json]"},
        "nodes": [
            task("t", TITLE),
            task("j", JOIN, over="participant"),
            task("g", GATE),
            _one_case(branch("a", TITLE, "title")),
            task("k", TITLE),
        ],
        "edges": [
            edge("input.first", "t.title", "map"),
            edge("t.value", "j.values"),
            edge("j.value", "g.answer"),
            edge("input.title", "r.title", "map"),
            edge("r.value", "k.title"),
        ],
    },
    "branch-split-less-than-gate": {
        "inputs": {"first": "list[json]", "title": "json"},
        "nodes": [task("g", GATE), _one_case(branch("a", TITLE, "title")), task("k", TITLE)],
        "edges": [
            edge("input.first", "g.answer", "map"),
            edge("input.title", "r.title"),
            edge("r.value", "k.title"),
        ],
    },
}
"""Routes whose gate, branches and readers have no pairing of their splits."""


@pytest.mark.parametrize("document", list(UNPAIRED.values()), ids=list(UNPAIRED))
def test_a_route_with_no_pairing_of_splits_is_refused_at_plan(document: dict[str, Any]) -> None:
    """A gate split other than its branches' split or a prefix of it, or an `over` read of a route, is refused."""
    broadcast = document["inputs"]["title"] == "json"
    records = [
        Record(
            id=f"r{i}",
            entities={"participant": "p0" if i < 2 else "p1"},
            inputs={"first": ValueInput(value="yes")} | ({} if broadcast else {"title": ValueInput(value=f"x{i}")}),
        )
        for i in range(3)
    ]
    given = {"title": "x"} if broadcast else None
    with pytest.raises(NotRunYet, match="route"):
        plan(
            Graph.model_validate(document), RecordSet(records), config=RunConfig(), execution=POOL_PROFILE, inputs=given
        )


def test_each_record_takes_its_own_branch_at_twelve_records(tmp_path: Path) -> None:
    """Twelve records, ordered by id in the manifest, each run the case their own gates choose and read their value."""
    rows = [ROWS[i % len(ROWS)] for i in range(12)]
    placed = route_plan(TWO_CASES, rows)
    ids = [r.id for r in placed.manifest.rows]
    outcome, values, _ = _run(placed, tmp_path)
    assert outcome.done and ids == sorted(ids) and ids[2].endswith("10")
    expected = {}
    for i, (first, second) in enumerate(rows):
        expected[f"r{i}"] = f"t:t:x{i}" if first == "yes" else f"t:m:x{i}" if second == "yes" else f"t:k:x{i}"
    assert {ids[e[0]]: v for e, v in values["k"].items()} == expected


def test_a_gate_from_a_mapped_classifier_pairs_with_the_branchs_reads_by_record(tmp_path: Path) -> None:
    """At thirteen records, each branch job reads its own record's classifier gate, `x` value and input, by id."""
    rows = [("yes" if i % 3 else "no", f"s{i}") for i in range(13)]
    results = run_results(route_plan(CLASSIFIED, rows), tmp_path)
    expected = {f"r{i}": f"t:t:x{i}&s{i}" if first == "yes" else f"t:t:t:x{i}" for i, (first, _) in enumerate(rows)}
    assert results.outputs("value") == expected


def _classes(outcome: runner.RunOutcome, node: str) -> dict[tuple[int, ...], tuple[str, str]]:
    return {e: (a.cause_class, a.cause) for e, a in outcome.absent.get(node, {}).items()}


def test_an_absent_gate_decides_the_route(tmp_path: Path) -> None:
    """The first gate that is not false decides: an `Absent` one makes every remaining branch and the output absent.

    A later true gate is not consulted, and the earlier gated-off branch is `not-routed`.
    """
    rows = [("unknown", "yes"), ("no", "unknown"), ("yes", "unknown")]
    outcome, values, events = _run(route_plan(TWO_CASES, rows), tmp_path)
    assert outcome.done
    assert _sent(events, "r/first/a") == {(2,)} and not _sent(events, "r/second/b") | _sent(events, "r/otherwise/o")
    unfitted = UNFITTED.cause
    assert _causes(outcome, "r/first/a") == {(0,): unfitted, (1,): "not-routed"}
    assert _causes(outcome, "r/second/b") == {(0,): unfitted, (1,): unfitted, (2,): "not-routed"}
    assert _causes(outcome, "r/otherwise/o") == {(0,): unfitted, (1,): unfitted, (2,): "not-routed"}
    assert values["k"] == {(2,): "t:t:x2"} and _causes(outcome, "k") == {(0,): unfitted, (1,): unfitted}


def test_an_environment_gate_runs_no_branch_until_resolved(tmp_path: Path) -> None:
    """A gate awaiting review sends no branch job; every branch and the reader are absent with its environment cause.

    The resume recomputes the gate, never served: resolved, it runs that gate, its branch and the reader, nothing else.
    """
    reviewed = tmp_path / "reviewed"
    store = tmp_path / "store"
    placed = route_plan(TWO_CASES, [(f"review:{reviewed}", "yes"), ("no", "no")])
    with served(tmp_path / "pool", store=store) as (session, _):
        first = placed.run(session, store=store)
        assert first.wait(60).done
        events = read_events(first.run_dir)
        assert not any(_sent(events, n) & {(0,)} for n in ("r/first/a", "r/second/b", "r/otherwise/o"))
        for node in ("r/first/a", "r/second/b", "r/otherwise/o", "k"):
            assert _ended(events, node)[(0,)] == "absent", node
            [held] = [
                e.absent for e in events if e.kind == "absent" and e.job and (e.node, e.job.element) == (node, (0,))
            ]
            assert held is not None and (held.cause_class, held.cause) == ("environment", "awaiting-review"), node
        reviewed.touch()
        resumed = resume(placed.hash, execution=POOL_PROFILE, store=store, session=session)
        assert resumed.wait(60).done
    events = read_events(resumed.run_dir)
    after = [e for e in events if e.ordinal == max(e.ordinal for e in events)]
    finished = sorted((e.node, e.job.element) for e in after if e.kind == "finished" and e.job)
    assert finished == [("g", (0,)), ("k", (0,)), ("r/first/a", (0,))]
    assert _ended(after, "r/second/b")[(0,)] == "absent" and _ended(after, "r/otherwise/o")[(0,)] == "absent"


def test_a_partly_run_branch_resumes_its_missing_jobs(tmp_path: Path) -> None:
    """A resume after a branch's jobs were partly stored serves the gates and done jobs and runs only the missing ones.

    No job of another branch is sent.
    """
    store = tmp_path / "store"
    placed = route_plan(TWO_CASES, [("yes", "no"), ("yes", "no"), ("yes", "no"), ("no", "yes")])
    with served(tmp_path / "pool", store=store) as (session, _):
        first = placed.run(session, store=store)
        assert first.wait(60).done
        events = read_events(first.run_dir)
        done = {e.job.element: e.key for e in events if e.node == "r/first/a" and e.kind == "finished" and e.job}
        assert sorted(done) == [(0,), (1,), (2,)]
        forget(store, [k for k in (done[(0,)], done[(2,)]) if k is not None])
        resumed = resume(placed.hash, execution=POOL_PROFILE, store=store, session=session)
        assert resumed.wait(60).done
    events = read_events(resumed.run_dir)
    after = [e for e in events if e.ordinal == max(e.ordinal for e in events)]
    assert _ended(after, "g") == dict.fromkeys([(0,), (1,), (2,), (3,)], "cache_hit")
    assert _ended(after, "r/first/a") == {(0,): "finished", (1,): "cache_hit", (2,): "finished", (3,): "absent"}
    assert _sent(after, "r/first/a") == {(0,), (2,)}
    assert not _sent(after, "r/second/b") and not _sent(after, "r/otherwise/o")
    assert _ended(after, "r/second/b")[(3,)] == "cache_hit"


def _heard(node: str) -> dict[str, Any]:
    """Return a branch of one `HEAR` node reading the route's `audio`, its `value` the branch's."""
    return {
        "inputs": {"audio": "Audio"},
        "nodes": [task(node, HEAR)],
        "edges": [edge("input.audio", f"{node}.audio")],
        "outputs": {"value": f"{node}.value"},
    }


PER_ELEMENT = {
    "inputs": {"first": "list[json]", "second": "list[json]", "spans": "list[json]"},
    "nodes": [
        task("g", GATE),
        task("h", GATE),
        task("s", SPLIT),
        {
            "id": "r",
            "kind": "route",
            "cases": [
                {"id": "yes", "when": "g.ok", "graph": _heard("a")},
                {"id": "also", "when": "h.ok", "graph": _heard("b")},
            ],
            "otherwise": _heard("o"),
        },
        task("k", TITLE),
    ],
    "edges": [
        edge("input.first", "g.answer", "map"),
        edge("input.second", "h.answer", "map"),
        edge("input.spans", "s.spans", "map"),
        edge("s.segments", "r.audio", "map"),
        edge("r.value", "k.title"),
    ],
}
"""A route gated per record by two gate nodes, whose branches run per element of the record's split."""


def test_a_route_gated_per_record_runs_its_branches_per_element(tmp_path: Path) -> None:
    """Each element of a record runs the branch its record's gate chooses, and the reader reads that branch's value."""
    answers = [("yes", "no", "b,c"), ("no", "yes", "d"), ("no", "no", "e,f")]
    records = [
        Record(
            id=f"r{i}", inputs={k: ValueInput(value=v) for k, v in zip(("first", "second", "spans"), row, strict=True)}
        )
        for i, row in enumerate(answers)
    ]
    placed = plan(Graph.model_validate(PER_ELEMENT), RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)
    outcome, values, _ = _run(placed, tmp_path)
    assert outcome.done
    assert set(values["r/yes/a"]) == {(0, 0), (0, 1)} and set(values["r/also/b"]) == {(1, 0)}
    assert set(values["r/otherwise/o"]) == {(2, 0), (2, 1)}
    branches = ("r/yes/a", "r/also/b", "r/otherwise/o")
    assert values["k"] == {e: f"t:{v}" for node in branches for e, v in values[node].items()}


def _given(results: ResultSet) -> list[tuple[str, object]]:
    """Return each record's id and graph output `value`, an `Absent` as its class and cause."""
    found = []
    for record, given in results:
        assert isinstance(given, Output), given
        value = given.outputs["value"]
        found.append((record.id, (value.cause_class, value.cause) if isinstance(value, Absent) else value))
    return found


def test_results_give_a_routed_absent_graph_output_as_its_absent(tmp_path: Path) -> None:
    """A record whose route ends absent gives that `Absent` as its graph output: the gate's, or `not-routed`."""
    routed = run_results(route_plan(TWO_CASES, [("unknown", "yes"), ("yes", "no")]), tmp_path / "two")
    assert _given(routed) == [("r0", ("content", UNFITTED.cause)), ("r1", "t:t:x1")]
    unrouted = run_results(route_plan({**ONE_CASE, "outputs": {"value": "q.value"}}, [("no", "")]), tmp_path / "one")
    assert _given(unrouted) == [("r0", "absent:not-routed")]
    propagated = run_results(route_plan(ONE_CASE, [("no", "")]), tmp_path / "propagated")
    assert _given(propagated) == [("r0", ("content", NOT_ROUTED.cause))]
