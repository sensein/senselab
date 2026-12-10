"""Routes compiled onto pydra: each case's nodes gated by `when=`/`unless=`, the outputs merged by `select(n)`."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from elements_fixture import GATE, JOIN, TITLE, packaged_here
from routes_fixture import ONE_CASE, TWO_CASES, branch, edge, route_plan, task
from runs_fixture import ended as _ended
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
from senselab_core.runtime.execution.run import Output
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
    """With no `otherwise` and no true gate, the route's value is `Absent(not-routed)`: propagated, or accepted.

    An absent gate completes its case's job with the gate's `Absent`, and is not true. The accepting reader's two jobs
    of one `Absent` are twins.
    """
    rows = [("yes", ""), ("no", ""), ("unknown", "")]
    outcome, values, events = _run(route_plan(ONE_CASE, rows), tmp_path)
    assert outcome.done
    assert values["r/yes/a"] == {(0,): "t:x0"} and _sent(events, "r/yes/a") == {(0,)}
    assert _causes(outcome, "r/yes/a") == {(1,): "not-routed", (2,): UNFITTED.cause}
    assert values["k"] == {(0,): "t:t:x0"} and _causes(outcome, "k") == {(1,): "not-routed", (2,): "not-routed"}
    assert values["q"] == {(0,): "k:t:x0", (1,): "absent:not-routed", (2,): "absent:not-routed"}
    assert _ended(events, "q")[(0,)] == "finished"
    assert sorted(_ended(events, "q")[e] for e in [(1,), (2,)]) == ["cache_hit", "finished"]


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
