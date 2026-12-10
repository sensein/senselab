"""Routes compiled onto pydra: each case's nodes gated by `when=`/`unless=`, the outputs merged by `select(n)`."""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from elements_fixture import GATE, KEPT, MAYBE, TITLE, packaged_here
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
from senselab_core.runtime.planner import NotRunYet, Plan, plan, resume
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.pools import POOL_PROFILE, served, session_root

pytestmark = pytest.mark.contract

NOT_ROUTED = Absent(cause_class="content", cause="not-routed")
UNFITTED = Absent(cause_class="content", cause="unfitted")


def _task(node: str, task: Any) -> dict[str, Any]:  # noqa: ANN401 - a TaskSpec
    return {"id": node, "task": task.name, "task_version": "1"}


def _edge(source: str, target: str, kind: str = "plain") -> dict[str, Any]:
    return {"source": source, "target": target, "kind": kind}


def _branch(node: str, task: Any, port: str) -> dict[str, Any]:  # noqa: ANN401 - a TaskSpec
    """Return a branch of one `task` node reading the route's `title` on `port`, its `value` the branch's."""
    return {
        "inputs": {"title": "json"},
        "nodes": [_task(node, task)],
        "edges": [_edge("input.title", f"{node}.{port}")],
        "outputs": {"value": f"{node}.value"},
    }


def _routed(cases: Sequence[dict[str, Any]], otherwise: dict[str, Any] | None, *readers: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return a graph gating route `r` on `g` (and `h`) over the records' answers, `readers` reading `r.value`.

    Its output is the value of reader `k`.
    """
    route = {"id": "r", "kind": "route", "cases": list(cases), "otherwise": otherwise}
    return {
        "inputs": {"first": "list[json]", "second": "list[json]", "title": "list[json]"},
        "nodes": [_task("g", GATE), _task("h", GATE), route, *(_task(n, t) for n, t, _ in readers)],
        "edges": [
            _edge("input.first", "g.answer", "map"),
            _edge("input.second", "h.answer", "map"),
            _edge("input.title", "r.title", "map"),
            *(_edge("r.value", f"{n}.{p}") for n, _, p in readers),
        ],
        "outputs": {"value": "k.value"},
    }


TWO_CASES = _routed(
    [
        {"id": "first", "when": "g.ok", "graph": _branch("a", TITLE, "title")},
        {"id": "second", "when": "h.ok", "graph": _branch("b", MAYBE, "maybe")},
    ],
    _branch("o", KEPT, "kept"),
    ("k", TITLE, "title"),
)
"""Two cases and `otherwise`, `k` reading the merged value."""
ONE_CASE = _routed(
    [{"id": "yes", "when": "g.ok", "graph": _branch("a", TITLE, "title")}],
    None,
    ("k", TITLE, "title"),
    ("q", KEPT, "kept"),
)
"""One case and no `otherwise`, `k` propagating and `q` accepting the merged value."""


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _plan(document: Mapping[str, Any], rows: Sequence[tuple[str, str]]) -> Plan:
    """Return `document` planned over records of (first answer, second answer), each titled by its index."""
    records = [
        Record(
            id=f"r{i}",
            inputs={
                "first": ValueInput(value=first),
                "second": ValueInput(value=second),
                "title": ValueInput(value=f"x{i}"),
            },
        )
        for i, (first, second) in enumerate(rows)
    ]
    return plan(Graph.model_validate(document), RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)


def _causes(outcome: runner.RunOutcome, node: str) -> dict[tuple[int, ...], str]:
    return {e: a.cause for e, a in outcome.absent.get(node, {}).items()}


ROWS = [("yes", "yes"), ("no", "yes"), ("yes", "no"), ("no", "no")]
"""Both gates true, the second alone, the first alone, neither."""


def test_route_runs_only_first_true_case(tmp_path: Path) -> None:
    """Each record runs the first case whose gate is true, else `otherwise`; no other case's job is sent."""
    outcome, values, events = _run(_plan(TWO_CASES, ROWS), tmp_path)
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
    outcome, values, events = _run(_plan(ONE_CASE, rows), tmp_path)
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
    placed = _plan(TWO_CASES, ROWS)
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
    placed = _plan(TWO_CASES, ROWS)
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
        _plan(document, [("yes", "")])
