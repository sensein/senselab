"""Element splits per segment, groups of records (`over`) and `collect` ports, run through the plan runner."""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import BOTH, FLAGS, FRAGILE, GATE, HEAR, JOIN, LISTED, NESTED, SPLIT, TITLE, packaged_here
from loops_fixture import looped
from runs_fixture import run_results
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import TERMINAL, EventLog, read_events
from senselab_core.runtime.execution.executor import FaultRecord, ResultRef
from senselab_core.runtime.execution.portable import read_outputs
from senselab_core.runtime.execution.results import Group, NotRun, OnceJob, Output
from senselab_core.runtime.execution.run import bind_sources
from senselab_core.runtime.planner import InvalidGraph, NotRunYet, Plan, plan
from senselab_core.testing.pools import POOL_PROFILE, entry_contexts, served

pytestmark = pytest.mark.contract

SEGMENTS = ["b,c", "d", "e,f,g"]
"""Three records' spans: two, one and three segments."""


def _task(node: str, task: Any, **fields: Any) -> dict[str, Any]:  # noqa: ANN401 - a TaskSpec and node fields
    return {"id": node, "task": task.name, "task_version": "1", **fields}


def _edge(source: str, target: str, kind: str = "plain", **fields: Any) -> dict[str, Any]:  # noqa: ANN401
    return {"source": source, "target": target, "kind": kind, **fields}


def _segments(reader: Any) -> dict[str, Any]:  # noqa: ANN401 - a TaskSpec
    return {
        "inputs": {"spans": "list[json]"},
        "nodes": [_task("split", SPLIT), _task("read", reader)],
        "edges": [_edge("input.spans", "split.spans", "map"), _edge("split.segments", "read.audio", "map")],
    }


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _plan(
    document: Mapping[str, Any],
    rows: Sequence[Mapping[str, str]],
    entities: Sequence[str | Mapping[str, str]] = (),
    inputs: Mapping[str, object] | None = None,
) -> Plan:
    """Plan `document` over `rows` with graph `inputs`; `entities[i]` is record i's participant, or its entities."""
    held = [{"participant": e} if isinstance(e, str) else dict(e) for e in entities] or [{}] * len(rows)
    records = [
        Record(id=f"r{i}", entities=held[i], inputs={k: ValueInput(value=v) for k, v in row.items()})
        for i, row in enumerate(rows)
    ]
    return plan(
        Graph.model_validate(document), RecordSet(records), config=RunConfig(), execution=POOL_PROFILE, inputs=inputs
    )


def _run(placed: Plan, root: Path) -> tuple[runner.RunOutcome, dict[str, dict[tuple[int, ...], Any]]]:
    """Run `placed` on a pool served under `root`; return its outcome and each node's `value` by element.

    Every job the run queued reaches a terminal event.
    """
    with served(root / "pool") as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=bind_sources(placed), events=EventLog(root / "run", "a1", 1)
        )
        values = {
            node: {r.job.element: _value(session.store, r) for r in refs if r.failure is None}
            for node, refs in outcome.results.items()
        }
    events = read_events(root / "run")
    queued = {(e.job.node, e.job.element) for e in events if e.job and e.kind == "queued"}
    ended = {(e.job.node, e.job.element) for e in events if e.job and e.kind in TERMINAL}
    assert queued <= ended, sorted(queued - ended)
    return outcome, values


def _value(store: Any, ref: ResultRef) -> object:  # noqa: ANN401 - the session's store
    assert ref.entry is not None and ref.output_identity is not None
    outputs = read_outputs(store, ref.entry, ref.output_identity)
    assert outputs is not None
    return outputs.get("value")


def test_map_over_segments_runs_per_segment(tmp_path: Path) -> None:
    """Splitting each of three records into segments and reading each runs the reader once per segment."""
    document = {**_segments(HEAR), "nodes": [_task("split", SPLIT), _task("read", HEAR)]}
    outcome, values = _run(_plan(document, [{"spans": s} for s in SEGMENTS]), tmp_path)
    expected = [(r, i) for r, spans in enumerate(SEGMENTS) for i in range(len(spans.split(",")))]
    assert outcome.done and [r.job.element for r in outcome.results["read"]] == expected
    assert sorted(values["read"]) == expected


def test_partial_split_fails_only_its_element(tmp_path: Path) -> None:
    """A segment its reader refuses fails that element alone; every other segment of every record is read."""
    document = {
        **_segments(FRAGILE),
        "nodes": [_task("split", SPLIT), _task("read", FRAGILE)],
        "edges": [_edge("input.spans", "split.spans", "map"), _edge("split.segments", "read.fragile", "map")],
    }
    outcome, values = _run(_plan(document, [{"spans": s} for s in ("b,a", "c")]), tmp_path)
    failed = [r.job.element for r in outcome.results["read"] if r.failure is not None]
    assert failed == [(0, 1)] and sorted(values["read"]) == [(0, 0), (1, 0)]
    assert not any(outcome.blocked.values())


def test_unknown_grouping_key_refused_at_plan() -> None:
    """A node grouping by a key that is not one of the dataset's entities is refused when planned."""
    document = {
        "inputs": {"name": "list[json]"},
        "nodes": [_task("t", TITLE), _task("j", JOIN, over="session")],
        "edges": [_edge("input.name", "t.title", "map"), _edge("t.value", "j.values")],
    }
    with pytest.raises(InvalidGraph, match="groups over 'session'"):
        _plan(document, [{"name": "x"}], entities=["p1"])


def _over(
    rows: Sequence[str],
    entities: Sequence[str | Mapping[str, str]],
    *extra: dict[str, Any],
    outputs: Mapping[str, str] | None = None,
) -> Plan:
    """Plan `t` titling each record and `j` joining `t` over participant, with the `extra` nodes and edges."""
    document = {
        "inputs": {"name": "list[json]"},
        "outputs": dict(outputs or {}),
        "nodes": [_task("t", TITLE), _task("j", JOIN, over="participant"), *(n for n in extra if "id" in n)],
        "edges": [
            _edge("input.name", "t.title", "map"),
            _edge("t.value", "j.values"),
            *(e for e in extra if "source" in e),
        ],
    }
    return _plan(document, [{"name": n} for n in rows], entities=entities)


def test_over_participant_gathers_each_group_in_record_order(tmp_path: Path) -> None:
    """A node over `participant` runs once per participant, reading its records' results in record order."""
    outcome, values = _run(_over("abcd", ["p2", "p1", "p2", "p1"]), tmp_path)
    assert outcome.done and values["j"] == {(0,): "t:b+t:d", (1,): "t:a+t:c"}


def test_over_groups_are_ragged(tmp_path: Path) -> None:
    """Groups of three records and of one are each gathered in record order, one job per group."""
    outcome, values = _run(_over("abcd", ["p1", "p1", "p2", "p1"]), tmp_path)
    assert outcome.done and values["j"] == {(0,): "t:a+t:b+t:d", (1,): "t:c"}
    assert [r.job.element for r in outcome.results["t"]] == [(0,), (1,), (2,), (3,)]
    queued = {
        e.job.element for e in read_events(tmp_path / "run") if e.job and e.job.node == "j" and e.kind == "queued"
    }
    assert sorted(queued) == [(0,), (1,)]


def test_over_group_whose_only_record_failed_is_blocked(tmp_path: Path) -> None:
    """A group whose one record failed is reported blocked on it; the other group runs."""
    outcome, values = _run(_over(["a", "fail", "c"], ["p1", "p2", "p1"]), tmp_path)
    failed = [r.job.element for r in outcome.results["t"] if r.failure is not None]
    assert failed == [(1,)] and values["j"] == {(0,): "t:a+t:c"}
    assert outcome.blocked["j"] == ((1,),)


def test_two_groupings_in_one_plan(tmp_path: Path) -> None:
    """Nodes over participant and over session each gather their own groups of the one record axis."""
    entities = [{"participant": p, "session": s} for p, s in [("p1", "s2"), ("p2", "s1"), ("p1", "s1")]]
    placed = _over("abc", entities, _task("k", JOIN, over="session"), _edge("t.value", "k.values"))
    assert placed.groups == {"participant": ((0, 2), (1,)), "session": ((1, 2), (0,))}
    outcome, values = _run(placed, tmp_path)
    assert outcome.done and values["j"] == {(0,): "t:a+t:c", (1,): "t:b"}
    assert values["k"] == {(0,): "t:b+t:c", (1,): "t:a"}


def test_per_group_readers_pair_by_group(tmp_path: Path) -> None:
    """A reader of an over node runs per group; an over node reading it and the records pairs them by group."""
    extra = (
        _task("k", TITLE),
        _task("m", LISTED, over="participant"),
        _edge("j.value", "k.title"),
        _edge("k.value", "m.label"),
        _edge("t.value", "m.values"),
    )
    outcome, values = _run(_over("abc", ["p2", "p1", "p2"], *extra), tmp_path)
    assert outcome.done and values["k"] == {(0,): "t:t:b", (1,): "t:t:a+t:c"}
    assert values["m"] == {(0,): "t:t:b:t:b", (1,): "t:t:a+t:c:t:a+t:c"}


def test_over_node_reading_only_group_nodes_runs_per_group(tmp_path: Path) -> None:
    """An over node whose inputs are all per group, one of them not itself `over`, runs once per group."""
    extra = (
        _task("k", TITLE),
        _task("u", BOTH, over="participant"),
        _edge("j.value", "k.title"),
        _edge("j.value", "u.left"),
        _edge("k.value", "u.right"),
    )
    outcome, values = _run(_over("abc", ["p2", "p1", "p2"], *extra), tmp_path)
    assert outcome.done and values["u"] == {(0,): "t:b&t:t:b", (1,): "t:a+t:c&t:t:a+t:c"}


_UNREACHED = [
    _task("b", TITLE),
    _task("k", TITLE, over="participant"),
    _edge("input.label", "b.title"),
    _edge("b.value", "k.title"),
]


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param((), id="alone"),
        pytest.param(
            (_task("m", LISTED, over="participant"), _edge("t.value", "m.values"), _edge("k.value", "m.label")),
            id="read_beside_records",
        ),
    ],
)
def test_over_node_no_record_reaches_refused_at_plan(extra: tuple[dict[str, Any], ...]) -> None:
    """An over node that no per-record or per-group read reaches is refused when planned."""
    document = {
        "inputs": {"name": "list[json]", "label": "json"},
        "nodes": [_task("t", TITLE), *(n for n in (*_UNREACHED, *extra) if "id" in n)],
        "edges": [_edge("input.name", "t.title", "map"), *(e for e in (*_UNREACHED, *extra) if "source" in e)],
    }
    with pytest.raises(InvalidGraph, match="'k' groups over 'participant' with no per-record or per-group read"):
        _plan(document, [{"name": n} for n in "abc"], ["p1", "p2", "p1"], inputs={"label": "l"})


def test_record_without_the_grouping_key_refused_at_plan() -> None:
    """A record holding no value of an over node's key is refused when planned."""
    with pytest.raises(NotRunYet, match="record 'r1' holds no 'participant'"):
        _over("ab", ["p1", {"session": "s1"}])


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param((_task("u", BOTH), _edge("t.value", "u.left"), _edge("j.value", "u.right")), id="beside_record"),
        pytest.param(
            (_task("u", BOTH), _edge("input.name", "u.left", "map"), _edge("j.value", "u.right")), id="record_input"
        ),
    ],
)
def test_per_record_read_of_a_group_value_refused_at_plan(extra: tuple[dict[str, Any], ...]) -> None:
    """A node run per record that reads a node run per group is refused when planned."""
    with pytest.raises(NotRunYet, match="node 'u' uses a per-record read of j.value, which runs per participant"):
        _over("ab", ["p1", "p2"], *extra)


_PIPELINE = {
    "id": "p",
    "kind": "pipeline",
    "graph": {
        "inputs": {"title": "json"},
        "nodes": [_task("q", TITLE)],
        "edges": [_edge("input.title", "q.title")],
        "outputs": {"value": "q.value"},
    },
}


@pytest.mark.parametrize(
    ("extra", "refused"),
    [
        ((_task("g", JOIN), _edge("j.value", "g.values", "gather")), "node 'g' uses a gather read of j.value"),
        (
            (_task("k", TITLE), _task("g", JOIN), _edge("j.value", "k.title"), _edge("k.value", "g.values", "gather")),
            "node 'g' uses a gather read of k.value",
        ),
        ((_PIPELINE, _edge("j.value", "p.title")), "node 'p' uses a plain read of j.value"),
        (
            (
                _PIPELINE,
                _task("k", JOIN, over="participant"),
                _edge("t.value", "p.title"),
                _edge("p.value", "k.values"),
            ),
            "node 'k' uses a read of pipeline output p.value",
        ),
        (
            (_task("k", JOIN, over="participant"), _edge("input.name", "k.values", "map")),
            "node 'k' uses a map of input.name",
        ),
        (
            (_task("k", NESTED, over="participant"), _edge("t.value", "k.lists", "collect", position=0)),
            "node 'k' uses a collect of t.value",
        ),
    ],
    ids=[
        "gather_of_over",
        "gather_of_group_reader",
        "pipeline_reads_over",
        "over_reads_pipeline",
        "over_maps_input",
        "over_collects",
    ],
)
def test_reads_beside_groups_refused_at_plan(extra: tuple[dict[str, Any], ...], refused: str) -> None:
    """Reads next to an `over` node that the runner does not run are refused when planned."""
    with pytest.raises(NotRunYet, match=refused):
        _over("ab", ["p1", "p2"], *extra)


def test_collect_of_a_graph_input_refused_at_plan() -> None:
    """A `collect` edge from a graph input is refused when planned."""
    document = {
        "inputs": {"name": "list[json]", "label": "json"},
        "nodes": [_task("a", TITLE), _task("j", JOIN)],
        "edges": [_edge("input.name", "a.title", "map"), _edge("input.label", "j.values", "collect", position=0)],
    }
    with pytest.raises(NotRunYet, match="node 'j' uses a collect of graph input input.label"):
        _plan(document, [{"name": "x"}])


def _windows(reader: Any = JOIN, port: str = "values") -> dict[str, Any]:  # noqa: ANN401 - a TaskSpec
    """Split each record's spans into segments, read each, and gather them into `j` over participant."""
    document = _segments(HEAR)
    document["nodes"] = [*document["nodes"], _task("j", reader, over="participant")]
    document["edges"] = [*document["edges"], _edge("read.value", f"j.{port}", "gather")]
    return document


def _pooled(
    spans: Sequence[str], entities: Sequence[str], root: Path
) -> tuple[dict[str, Any], dict[tuple[int, ...], str]]:
    """Run `_windows` over records of `spans` and `entities`; return the reads by element and `j`'s key per group."""
    outcome, values = _run(_plan(_windows(), [{"spans": s} for s in spans], entities), root)
    assert outcome.done
    return values, {r.job.element: r.key_digest for r in outcome.results["j"]}


def test_over_gathers_each_groups_elements_into_one_flat_list(tmp_path: Path) -> None:
    """Segments of two records of one participant reach the over node as one list, by record then by segment."""
    values, _ = _pooled(SEGMENTS, ["p1", "p2", "p1"], tmp_path)
    read = values["read"]
    first = [read[(r, i)] for r in (0, 2) for i in range(len(SEGMENTS[r].split(",")))]
    assert values["j"] == {(0,): "+".join(first), (1,): read[(1, 0)]}


def test_over_gather_of_a_failed_element_blocks_its_group_alone(tmp_path: Path) -> None:
    """An element its reader refuses blocks its group's over node; the other group runs."""
    document = _windows()
    document["nodes"][1] = _task("read", FRAGILE)
    document["edges"][1] = _edge("split.segments", "read.fragile", "map")
    outcome, values = _run(_plan(document, [{"spans": s} for s in ("b,a", "c", "d")], ["p1", "p2", "p1"]), tmp_path)
    assert values["j"] == {(1,): values["read"][(1, 0)]} and outcome.blocked["j"] == ((0,),)


def test_over_gather_skips_empty_records_and_gives_an_empty_group_an_empty_list(tmp_path: Path) -> None:
    """A record of no element adds nothing to its group's list; a group of such records reads the empty list."""
    values, _ = _pooled(["b", "", "", "c"], ["p1", "p1", "p2", "p1"], tmp_path)
    assert values["j"] == {(0,): f"{values['read'][(0, 0)]}+{values['read'][(3, 0)]}", (1,): ""}


def test_over_gather_identity_is_the_ordered_elements(tmp_path: Path) -> None:
    """A group's key moves when its elements' order does, and holds when only another group changes."""
    _, keys = _pooled(SEGMENTS, ["p1", "p2", "p1"], tmp_path / "a")
    _, other_group = _pooled([SEGMENTS[0], "h", SEGMENTS[2]], ["p1", "p2", "p1"], tmp_path / "b")
    _, reordered = _pooled(["c,b", "d", "e,f,g"], ["p1", "p2", "p1"], tmp_path / "c")
    _, records_swapped = _pooled([SEGMENTS[2], "d", SEGMENTS[0]], ["p1", "p2", "p1"], tmp_path / "d")
    assert other_group[(0,)] == keys[(0,)] and other_group[(1,)] != keys[(1,)]
    assert reordered[(0,)] != keys[(0,)] and records_swapped[(0,)] != keys[(0,)]
    assert reordered[(1,)] == records_swapped[(1,)] == keys[(1,)]


def test_over_gather_into_a_list_of_lists_port_is_refused_at_plan() -> None:
    """A gather into an over node is one flat list per group, so a `list[list[json]]` port does not take it."""
    with pytest.raises(InvalidGraph, match=r"list\[json\] is not list\[list\[json\]\]"):
        _plan(_windows(NESTED, "lists"), [{"spans": s} for s in SEGMENTS], entities=["p1", "p2", "p1"])


def test_over_gather_of_a_per_record_node_beside_a_group_read_is_every_record(tmp_path: Path) -> None:
    """A gather of a per-record node into an over node read per group too is every record, in record order."""
    extra = (
        _task("k", LISTED, over="participant"),
        _edge("t.value", "k.values", "gather"),
        _edge("j.value", "k.label"),
    )
    outcome, values = _run(_over("abc", ["p1", "p2", "p1"], *extra), tmp_path)
    assert outcome.done and values["k"] == {(0,): "t:a+t:c:t:a+t:b+t:c", (1,): "t:b:t:a+t:b+t:c"}


def test_over_gather_of_a_per_record_node_alone_is_refused_at_plan() -> None:
    """A gather of a per-record node is every record, so an over node it alone reads is invalid, not not run yet."""
    with pytest.raises(InvalidGraph, match="'k' groups over 'participant' with no per-record or per-group read"):
        _over("ab", ["p1", "p2"], _task("k", JOIN, over="participant"), _edge("t.value", "k.values", "gather"))


def _collect(*sources: str) -> list[dict[str, Any]]:
    return [_edge(s, "j.values", "collect", position=i) for i, s in enumerate(sources)]


def test_collect_runs_once_all_sources_done(tmp_path: Path) -> None:
    """A port fed by two `collect` edges runs once per record, after both sources, reading them in position order."""
    document = {
        "inputs": {"name": "list[json]"},
        "nodes": [_task("a", TITLE), _task("b", TITLE), _task("j", JOIN)],
        "edges": [_edge("input.name", "a.title", "map"), _edge("a.value", "b.title"), *_collect("b.value", "a.value")],
    }
    outcome, values = _run(_plan(document, [{"name": "x"}, {"name": "y"}]), tmp_path)
    assert outcome.done and values["j"] == {(0,): "t:t:x+t:x", (1,): "t:t:y+t:y"}


def test_collect_of_siblings_runs_once_per_record(tmp_path: Path) -> None:
    """Three sibling nodes of the records, collected, give one job per record (n, not n³), each its own record's."""
    document = {
        "inputs": {"name": "list[json]"},
        "nodes": [_task("a", TITLE), _task("b", TITLE), _task("c", TITLE), _task("j", JOIN)],
        "edges": [
            *(_edge("input.name", f"{n}.title", "map") for n in "abc"),
            *_collect("c.value", "a.value", "b.value"),
        ],
    }
    outcome, values = _run(_plan(document, [{"name": n} for n in "xyz"]), tmp_path)
    assert outcome.done and values["j"] == {(i,): f"t:{n}+t:{n}+t:{n}" for i, n in enumerate("xyz")}


def test_collect_of_a_record_node_and_a_broadcast_node(tmp_path: Path) -> None:
    """An unsplit source collected beside a per-record one is read whole by every record's job."""
    document = {
        "inputs": {"name": "list[json]", "label": "json"},
        "nodes": [_task("a", TITLE), _task("b", TITLE), _task("j", JOIN)],
        "edges": [
            _edge("input.name", "a.title", "map"),
            _edge("input.label", "b.title"),
            *_collect("a.value", "b.value"),
        ],
    }
    records = RecordSet([Record(id=f"r{i}", inputs={"name": ValueInput(value=n)}) for i, n in enumerate("xy")])
    placed = plan(
        Graph.model_validate(document), records, config=RunConfig(), execution=POOL_PROFILE, inputs={"label": "l"}
    )
    outcome, values = _run(placed, tmp_path)
    assert outcome.done and values["j"] == {(0,): "t:x+t:l", (1,): "t:y+t:l"}


def test_collect_of_a_failed_source_blocks_its_record_alone(tmp_path: Path) -> None:
    """A collected source that failed in one record blocks that record's reader; every other record runs."""
    document = {
        "inputs": {"name": "list[json]"},
        "nodes": [_task("a", TITLE), _task("b", TITLE), _task("j", JOIN)],
        "edges": [_edge("input.name", "a.title", "map"), _edge("a.value", "b.title"), *_collect("a.value", "b.value")],
    }
    outcome, values = _run(_plan(document, [{"name": n} for n in ("x", "fail", "y")]), tmp_path)
    assert values["j"] == {(0,): "t:x+t:t:x", (2,): "t:y+t:t:y"} and outcome.blocked["j"] == ((1,),)


def test_collect_holds_an_absent_member_in_its_record_alone(tmp_path: Path) -> None:
    """A collected source absent in one record reaches that record's reader in its position; others read values."""
    document = {
        "inputs": {"answer": "list[json]"},
        "nodes": [_task("a", GATE), _task("b", GATE), _task("j", FLAGS)],
        "edges": [
            _edge("input.answer", "a.answer", "map"),
            _edge("input.answer", "b.answer", "map"),
            *(_edge(s, "j.flags", "collect", position=i) for i, s in enumerate(("a.ok", "b.ok"))),
        ],
    }
    outcome, values = _run(_plan(document, [{"answer": a} for a in ("yes", "maybe")]), tmp_path)
    assert outcome.done and values["j"] == {(0,): "True+True", (1,): "absent:unfitted+absent:unfitted"}


GROUPED = {"joined": "j.value"}
"""The graph output of `_over`'s node over participant."""


@pytest.mark.parametrize(
    ("entities", "joined"),
    [
        pytest.param(["p1", "p1", "p2"], {"p1": "t:a+t:b", "p2": "t:c"}, id="more_records_than_groups"),
        pytest.param(["p1", "p2", "p1"], {"p1": "t:a+t:c", "p2": "t:b"}, id="groups_out_of_record_order"),
        pytest.param(["p3", "p1", "p2"], {"p1": "t:b", "p2": "t:c", "p3": "t:a"}, id="one_record_each"),
    ],
)
def test_results_give_an_over_output_per_group_by_key_value(
    tmp_path: Path, entities: list[str], joined: dict[str, str]
) -> None:
    """`ResultSet.outputs` of an over node's output is one value per group, keyed by the group's participant."""
    results = run_results(_over("abc", entities, outputs=GROUPED), tmp_path)
    assert results.outputs("joined") == joined and results.failures == []
    ids = {p: tuple(f"r{i}" for i, e in enumerate(entities) if e == p) for p in joined}
    assert [(g.value, g.records) for g, _ in results.groups["participant"]] == sorted(ids.items())
    assert len(entry_contexts(results.run)) == len(joined)


def test_a_run_over_no_records_says_so_and_has_no_groups(tmp_path: Path) -> None:
    """The plan and the printed results say that there are no records; a step over a group runs over none."""
    placed = _over("", [], outputs={**GROUPED, "titled": "t.value"})
    assert "\nrecords: none, so " in placed.explain() and "records: none" not in _over("a", ["p1"]).explain()
    with served(tmp_path / "pool", store=tmp_path / "store") as (session, _):
        ran = placed.run(session, store=tmp_path / "store")
        ran.wait(60)
        results = ran.results()
    assert repr(results) == "<results of 0 records: there were none to run over>"
    assert results.outputs("joined") == results.outputs("titled") == {} and results.groups == {"participant": []}
    assert results.failures == []


def test_results_say_what_each_output_is_of_and_name_the_outputs_there_are(tmp_path: Path) -> None:
    """By record, by group, and once for all records; a wrong name lists the outputs also when every record failed."""
    every = (_task("g", JOIN), _edge("t.value", "g.values", "gather"))
    named = {**GROUPED, "titled": "t.value", "union": "g.value"}
    results = run_results(_over("abc", ["p1", "p2", "p1"], *every, outputs=named), tmp_path / "whole")
    assert results.outputs("titled") == {"r0": "t:a", "r1": "t:b", "r2": "t:c"}
    assert results.outputs("joined") == {"p1": "t:a+t:c", "p2": "t:b"}
    assert results.outputs("union") == {"all records": "t:a+t:b+t:c"}
    failed = run_results(_over(["fail"], ["p1"], *every, outputs=named), tmp_path / "failed")
    assert isinstance(failed.outputs("union")["all records"], NotRun)
    for given in (results, failed):
        with pytest.raises(KeyError, match=r"no output 'unions'; there are \['joined', 'titled', 'union'\]"):
            given.outputs("unions")


def test_results_give_a_failed_group_its_failure(tmp_path: Path) -> None:
    """A group whose over job failed gives that failure, in `failures` as the group; the other group its value."""
    results = run_results(_over(["a", "veto", "c"], ["p1", "p2", "p1"], outputs=GROUPED), tmp_path)
    joined = results.outputs("joined")
    assert joined["p1"] == "t:a+t:c" and isinstance(joined["p2"], FaultRecord) and joined["p2"].type == "Vetoed"
    assert results.failures == [(Group("participant", "p2", ("r1",)), joined["p2"])]


def test_results_read_per_record_and_per_group_outputs_of_one_graph(tmp_path: Path) -> None:
    """A per-record output is keyed by record and a per-group one by group; a failed record blocks its group."""
    outputs = {**GROUPED, "titled": "t.value"}
    results = run_results(_over(["a", "b", "fail"], ["p1", "p1", "p2"], outputs=outputs), tmp_path)
    titled, joined = results.outputs("titled"), results.outputs("joined")
    failed = titled["r2"]
    assert isinstance(failed, FaultRecord) and failed.type == "Untitled"
    assert titled == {"r0": "t:a", "r1": "t:b", "r2": failed}
    assert joined == {"p1": "t:a+t:b", "p2": NotRun("blocked", failed)}
    assert [r for r, _ in results.failures] == [Record(id="r2", entities={"participant": "p2"})]


def test_results_key_two_groupings_by_their_own_values(tmp_path: Path) -> None:
    """Outputs of nodes over participant and over session are keyed by participant and by session."""
    entities = [{"participant": p, "session": s} for p, s in [("p1", "s2"), ("p2", "s1"), ("p1", "s1")]]
    extra = (_task("k", JOIN, over="session"), _edge("t.value", "k.values"))
    results = run_results(_over("abc", entities, *extra, outputs={**GROUPED, "sessions": "k.value"}), tmp_path)
    assert results.outputs("joined") == {"p1": "t:a+t:c", "p2": "t:b"}
    assert results.outputs("sessions") == {"s1": "t:b+t:c", "s2": "t:a"}


def test_results_read_records_beside_per_element_jobs(tmp_path: Path) -> None:
    """A record gives its gather of per-element reads, or a failed element's failure."""
    document = {
        "inputs": {"spans": "list[json]"},
        "nodes": [_task("split", SPLIT), _task("read", FRAGILE), _task("j", JOIN)],
        "edges": [
            _edge("input.spans", "split.spans", "map"),
            _edge("split.segments", "read.fragile", "map"),
            _edge("read.value", "j.values", "gather"),
        ],
        "outputs": {"joined": "j.value"},
    }
    results = run_results(_plan(document, [{"spans": s} for s in ("b,c", "a", "d")]), tmp_path)
    joined = results.outputs("joined")
    assert isinstance(joined["r1"], FaultRecord) and joined["r1"].type == "Unhearable"
    assert isinstance(joined["r0"], str) and joined["r0"].count("+") == 1 and isinstance(joined["r2"], str)


def test_a_per_element_graph_output_is_refused_at_plan() -> None:
    """A graph output of a node run per element has no value per record or group, so planning refuses it."""
    document = {**_segments(HEAR), "outputs": {"heard": "read.value"}}
    with pytest.raises(InvalidGraph, match="output 'heard' runs per element"):
        _plan(document, [{"spans": s} for s in SEGMENTS])


def test_results_name_a_failed_once_job_as_the_cause_and_failure(tmp_path: Path) -> None:
    """A failed job run once blocks the records and groups reading it, naming its fault, and is in `failures`."""
    document = {
        "inputs": {"name": "list[json]"},
        "nodes": [
            _task("t", TITLE),
            _task("g", JOIN),
            _task("j", LISTED, over="participant"),
            _task("u", BOTH),
        ],
        "edges": [
            _edge("input.name", "t.title", "map"),
            _edge("t.value", "g.values", "gather"),
            _edge("t.value", "j.values"),
            _edge("g.value", "j.label"),
            _edge("t.value", "u.left"),
            _edge("g.value", "u.right"),
        ],
        "outputs": {"joined": "j.value", "both": "u.value"},
    }
    results = run_results(_plan(document, [{"name": n} for n in ("a", "veto", "c")], ["p1", "p2", "p1"]), tmp_path)
    [(job, fault)] = results.failures
    assert job == OnceJob("g", ()) and fault.type == "Vetoed"
    assert results.outputs("joined") == {"p1": NotRun("blocked", fault), "p2": NotRun("blocked", fault)}
    assert results.outputs("both") == {f"r{i}": NotRun("blocked", fault) for i in range(3)}


def test_results_give_an_over_gather_of_elements_per_group(tmp_path: Path) -> None:
    """An over node gathering per-element reads gives one value per group, keyed by participant."""
    document = {**_windows(), "outputs": GROUPED}
    results = run_results(_plan(document, [{"spans": s} for s in SEGMENTS], ["p1", "p2", "p1"]), tmp_path)
    joined = results.outputs("joined")
    first, second = joined["p1"], joined["p2"]
    assert sorted(joined) == ["p1", "p2"] and isinstance(first, str) and isinstance(second, str)
    assert first.count("+") == 4 and "+" not in second


def test_results_give_loop_ends_to_records_alone(tmp_path: Path) -> None:
    """Each record's output holds how its loop ended; a group's holds no loop end of the record at its index."""
    document = looped()
    document["nodes"] = [*document["nodes"], _task("j", JOIN, over="participant")]
    document["edges"] = [*document["edges"], _edge("k.value", "j.values")]
    document["outputs"] = {**document["outputs"], **GROUPED}
    results = run_results(_plan(document, [{"start": "0|u2"}, {"start": "0|u1"}], ["p1", "p2"]), tmp_path)
    records = [o for _, o in results]
    groups = [o for _, o in results.groups["participant"]]
    assert all(isinstance(o, Output) for o in [*records, *groups])
    assert [o.loops["l"].rounds for o in records if isinstance(o, Output)] == [2, 1]
    assert [o.loops for o in groups if isinstance(o, Output)] == [{}, {}]


def test_results_name_only_an_upstream_failure_as_the_cause(tmp_path: Path) -> None:
    """A blocked group names the failure of a job it reads, never that of a failed once job it does not read."""
    document = {
        "inputs": {"name": "list[json]", "other": "list[json]"},
        "nodes": [_task("t", TITLE), _task("u", TITLE), _task("a", JOIN), _task("j", JOIN, over="participant")],
        "edges": [
            _edge("input.name", "t.title", "map"),
            _edge("input.other", "u.title", "map"),
            _edge("u.value", "a.values", "gather"),
            _edge("t.value", "j.values"),
        ],
        "outputs": GROUPED,
    }
    rows = [{"name": "x", "other": "veto"}, {"name": "fail", "other": "y"}]
    results = run_results(_plan(document, rows, ["p1", "p2"]), tmp_path)
    joined = results.outputs("joined")
    assert joined["p1"] == "t:x" and isinstance(joined["p2"], NotRun) and joined["p2"].kind == "blocked"
    assert joined["p2"].because is not None and joined["p2"].because.type == "Untitled"


def test_results_name_a_failure_reached_through_a_route_gate(tmp_path: Path) -> None:
    """A record blocked only through its route's gate names the failure upstream of the gate."""
    branch = {
        "inputs": {"title": "json"},
        "nodes": [_task("b", TITLE)],
        "edges": [_edge("input.title", "b.title")],
        "outputs": {"value": "b.value"},
    }
    document = {
        "inputs": {"name": "list[json]", "title": "list[json]"},
        "nodes": [
            _task("t", TITLE),
            _task("a", JOIN),
            _task("g", GATE),
            {"id": "r", "kind": "route", "cases": [{"id": "yes", "when": "g.ok", "graph": branch}], "otherwise": None},
            _task("k", TITLE),
        ],
        "edges": [
            _edge("input.name", "t.title", "map"),
            _edge("t.value", "a.values", "gather"),
            _edge("a.value", "g.answer"),
            _edge("input.title", "r.title", "map"),
            _edge("r.value", "k.title"),
        ],
        "outputs": {"routed": "k.value"},
    }
    results = run_results(_plan(document, [{"name": "x", "title": "y"}, {"name": "veto", "title": "z"}]), tmp_path)
    [(_, fault)] = results.failures
    assert fault.type == "Vetoed"
    assert results.outputs("routed") == {"r0": NotRun("blocked", fault), "r1": NotRun("blocked", fault)}


def test_results_name_a_failure_of_another_record_reached_through_a_once_job(tmp_path: Path) -> None:
    """A record blocked by a gather of every record names the failed record the gather read."""
    document = {
        "inputs": {"name": "list[json]"},
        "nodes": [_task("t", TITLE), _task("u", TITLE), _task("g", JOIN), _task("k", BOTH)],
        "edges": [
            _edge("input.name", "t.title", "map"),
            _edge("input.name", "u.title", "map"),
            _edge("t.value", "g.values", "gather"),
            _edge("u.value", "k.left"),
            _edge("g.value", "k.right"),
        ],
        "outputs": {"labelled": "k.value"},
    }
    results = run_results(_plan(document, [{"name": n} for n in ("a", "fail", "c")]), tmp_path)
    labelled = results.outputs("labelled")
    failed = labelled["r1"]
    assert isinstance(failed, FaultRecord) and failed.type == "Untitled"
    assert labelled == {"r0": NotRun("blocked", failed), "r1": failed, "r2": NotRun("blocked", failed)}


def _reads_records_and_a_gather(reader: dict[str, Any], *edges: dict[str, Any], output: str) -> dict[str, Any]:
    """A graph: `t` titles each record, `g` gathers `t` once, and `reader` reads `t` and `g` by `edges`."""
    return {
        "inputs": {"name": "list[json]"},
        "nodes": [_task("t", TITLE), _task("g", JOIN), reader],
        "edges": [_edge("input.name", "t.title", "map"), _edge("t.value", "g.values", "gather"), *edges],
        "outputs": {"read": output},
    }


def test_results_name_a_failure_of_another_record_read_directly_and_through_a_once_job(tmp_path: Path) -> None:
    """A record reading its own `t` and a gather of every `t` names another record's failed `t`, read via the gather."""
    document = _reads_records_and_a_gather(
        _task("k", BOTH), _edge("t.value", "k.left"), _edge("g.value", "k.right"), output="k.value"
    )
    results = run_results(_plan(document, [{"name": n} for n in ("a", "fail", "c")]), tmp_path)
    read = results.outputs("read")
    failed = read["r1"]
    assert isinstance(failed, FaultRecord) and failed.type == "Untitled"
    assert read == {"r0": NotRun("blocked", failed), "r1": failed, "r2": NotRun("blocked", failed)}


def test_results_name_a_failure_of_another_group_read_directly_and_through_a_once_job(tmp_path: Path) -> None:
    """A group reading its records' `t` and a gather of every `t` names another group's failed `t`, via the gather."""
    reader = _task("j", LISTED, over="participant")
    document = _reads_records_and_a_gather(
        reader, _edge("t.value", "j.values"), _edge("g.value", "j.label"), output="j.value"
    )
    results = run_results(_plan(document, [{"name": n} for n in ("a", "fail", "c")], ["p1", "p2", "p1"]), tmp_path)
    [(_, failed)] = results.failures
    assert failed.type == "Untitled"
    assert results.outputs("read") == {"p1": NotRun("blocked", failed), "p2": NotRun("blocked", failed)}
