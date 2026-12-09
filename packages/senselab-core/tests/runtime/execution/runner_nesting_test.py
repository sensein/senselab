"""Pipeline nodes run as pydra nested workflows: inner nodes keyed as when planned alone, reused, mapped per element."""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import BOTH, FRAGILE, HEAR, SPLIT, TAG, TITLE, packaged_here
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import EventLog, read_events
from senselab_core.runtime.execution.executor import ResultRef
from senselab_core.runtime.execution.portable import read_outputs
from senselab_core.runtime.execution.run import bind_sources
from senselab_core.runtime.planner import NotRunYet, Plan, plan
from senselab_core.testing.pools import POOL_PROFILE, served

pytestmark = pytest.mark.contract

NAMES = ["x", "y", "x"]
"""Record names: the third repeats the first."""


def _task(node: str, task: Any) -> dict[str, Any]:  # noqa: ANN401 - a TaskSpec
    return {"id": node, "task": task.name, "task_version": "1"}


TITLED: dict[str, Any] = {
    "inputs": {"title": "json"},
    "nodes": [_task("t", TITLE)],
    "edges": [{"source": "input.title", "target": "t.title"}],
}
TITLED["outputs"] = {"value": "t.value"}
HEARD: dict[str, Any] = {
    "inputs": {"audio": "Audio"},
    "nodes": [_task("h", HEAR)],
    "edges": [{"source": "input.audio", "target": "h.audio"}],
}
HEARD["outputs"] = {"value": "h.value"}


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _plan(document: Mapping[str, Any], port: str, rows: Sequence[str]) -> Plan:
    records = [Record(id=f"r{i}", inputs={port: ValueInput(value=v)}) for i, v in enumerate(rows)]
    return plan(Graph.model_validate(document), RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)


def _run(placed: Plan, root: Path) -> tuple[runner.RunOutcome, dict[str, dict[tuple[int, ...], Any]], list[Any]]:
    """Run `placed` on a pool served under `root`; return its outcome, each node's `value` by element, its events."""
    with served(root / "pool") as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=bind_sources(placed), events=EventLog(root / "run", "a1", 1)
        )
        values = {
            node: {r.job.element: _value(session.store, r) for r in refs if r.failure is None}
            for node, refs in outcome.results.items()
        }
    return outcome, values, read_events(root / "run")


def _value(store: Any, ref: ResultRef) -> object:  # noqa: ANN401 - the session's store
    assert ref.entry is not None and ref.output_identity is not None
    outputs = read_outputs(store, ref.entry, ref.output_identity)
    assert outputs is not None
    return outputs.get("value")


def _keys(outcome: runner.RunOutcome, node: str) -> list[str]:
    return [r.key_digest for r in outcome.results[node]]


def test_nested_node_keys_equal_standalone(tmp_path: Path) -> None:
    """A pipeline's inner node has, per record, the key it has when the inner graph is planned alone on that input."""
    nested = {
        "inputs": {"name": "list[json]"},
        "nodes": [{"id": "p", "kind": "pipeline", "graph": TITLED}],
        "edges": [{"source": "input.name", "target": "p.title", "kind": "map"}],
    }
    alone = {**TITLED, "inputs": {"title": "list[json]"}, "edges": [{**TITLED["edges"][0], "kind": "map"}]}
    outcome, values, _ = _run(_plan(nested, "name", NAMES), tmp_path / "nested")
    standalone, _, _ = _run(_plan(alone, "title", NAMES), tmp_path / "alone")
    assert outcome.done and set(outcome.results) == {"p/t"}
    assert _keys(outcome, "p/t") == _keys(standalone, "t")
    assert values["p/t"] == {(i,): f"t:{name}" for i, name in enumerate(NAMES)}


def test_nested_pipeline_reused_across_uses(tmp_path: Path) -> None:
    """Two uses of one pipeline on equal inputs execute its node once per content; every other job is a reuse."""
    twice = {
        "inputs": {"name": "list[json]"},
        "nodes": [{"id": "p", "kind": "pipeline", "graph": TITLED}, {"id": "q", "kind": "pipeline", "graph": TITLED}],
        "edges": [
            {"source": "input.name", "target": "p.title", "kind": "map"},
            {"source": "input.name", "target": "q.title", "kind": "map"},
        ],
    }
    outcome, values, events = _run(_plan(twice, "name", NAMES), tmp_path)
    assert outcome.done and _keys(outcome, "p/t") == _keys(outcome, "q/t")
    ended = [(e.kind, e.reuse) for e in events if e.node in ("p/t", "q/t") and e.kind in ("finished", "cache_hit")]
    assert sorted(ended, key=str) == sorted([("finished", None)] * 2 + [("cache_hit", "exact")] * 4, key=str)
    assert values["p/t"] == values["q/t"]


def test_mapped_nested_pipeline_elements_have_distinct_checksums(tmp_path: Path) -> None:
    """A pipeline mapped over a list runs per element, each inner job under its element with a key of its own."""
    mapped = {
        "inputs": {"spans": "list[json]"},
        "nodes": [_task("split", SPLIT), {"id": "p", "kind": "pipeline", "graph": HEARD}],
        "edges": [
            {"source": "input.spans", "target": "split.spans", "kind": "map"},
            {"source": "split.segments", "target": "p.audio", "kind": "map"},
        ],
    }
    outcome, values, _ = _run(_plan(mapped, "spans", ["b,c", "d,e,f"]), tmp_path)
    elements = [r.job.element for r in outcome.results["p/h"]]
    assert outcome.done and elements == [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]
    assert len(set(_keys(outcome, "p/h"))) == len(elements)
    assert len(set(values["p/h"].values())) == len(elements)


def test_equal_inputs_in_one_item_execute_once(tmp_path: Path) -> None:
    """Two nodes of one record reading equal inputs execute once; pydra settles the other as its twin, reused exact."""
    both = {
        "inputs": {"name": "list[json]"},
        "nodes": [_task("a", TITLE), _task("b", TITLE)],
        "edges": [
            {"source": "input.name", "target": "a.title", "kind": "map"},
            {"source": "input.name", "target": "b.title", "kind": "map"},
        ],
    }
    outcome, _, events = _run(_plan(both, "name", ["x"]), tmp_path)
    ended = sorted((e.node, e.kind, e.reuse) for e in events if e.kind in ("finished", "cache_hit"))
    assert outcome.done and [k for _, k, _ in ended].count("finished") == 1
    assert {(k, r) for _, k, r in ended} == {("finished", None), ("cache_hit", "exact")}


SEGMENTED: dict[str, Any] = {
    "inputs": {"title": "json", "audio": "Audio"},
    "nodes": [_task("t", TITLE), _task("h", TAG)],
    "edges": [
        {"source": "input.title", "target": "t.title"},
        {"source": "input.audio", "target": "h.segment"},
        {"source": "t.value", "target": "h.label"},
    ],
    "outputs": {"hint": "t.value", "value": "h.value"},
}
"""A pipeline whose `t` reads a per-record port and whose `h` reads a per-segment one and `t`'s result."""
SPANS = ["b,c", "", "d,e,f", "b,c"]
"""Rows ragged, one empty, the fourth repeating the first."""


@pytest.mark.parametrize("hinted", [False, True], ids=["both_outputs", "hint_output_only"])
@pytest.mark.parametrize("reader", [False, True], ids=["alone", "outer_reader"])
def test_pipeline_split_further_than_inner_node_keeps_its_elements(tmp_path: Path, reader: bool, hinted: bool) -> None:
    """A pipeline mapped per segment runs a node reading a per-record port once per record, read per segment."""
    pipeline = {**SEGMENTED, "outputs": {"hint": "t.value"}} if hinted else SEGMENTED
    nested: dict[str, Any] = {
        "inputs": {"spans": "list[json]"},
        "nodes": [_task("split", SPLIT), {"id": "p", "kind": "pipeline", "graph": pipeline}],
        "edges": [
            {"source": "input.spans", "target": "split.spans", "kind": "map"},
            {"source": "input.spans", "target": "p.title", "kind": "map"},
            {"source": "split.segments", "target": "p.audio", "kind": "map"},
        ],
    }
    flat: dict[str, Any] = {
        "inputs": {"spans": "list[json]"},
        "nodes": [_task("split", SPLIT), _task("t", TITLE), _task("h", TAG)],
        "edges": [
            {"source": "input.spans", "target": "split.spans", "kind": "map"},
            {"source": "input.spans", "target": "t.title", "kind": "map"},
            {"source": "split.segments", "target": "h.segment", "kind": "map"},
            {"source": "t.value", "target": "h.label"},
        ],
    }
    pairs = {"p/t": "t", "p/h": "h", "split": "split"}
    if reader:
        nested["nodes"].append(_task("d", TITLE))
        nested["edges"].append({"source": "p.hint", "target": "d.title"})
        flat["nodes"].append(_task("d", TITLE))
        flat["edges"].append({"source": "t.value", "target": "d.title"})
        pairs["d"] = "d"
    outcome, values, _ = _run(_plan(nested, "spans", SPANS), tmp_path / "nested")
    leaves, expected, _ = _run(_plan(flat, "spans", SPANS), tmp_path / "flat")
    assert outcome.done and leaves.done
    for inner, leaf in pairs.items():
        assert [r.job.element for r in outcome.results[inner]] == [r.job.element for r in leaves.results[leaf]]
        assert _keys(outcome, inner) == _keys(leaves, leaf)
        assert values[inner] == expected[leaf]


FRAGILE_TITLED: dict[str, Any] = {
    "inputs": {"fragile": "Audio"},
    "nodes": [_task("f", FRAGILE), _task("t", TITLE)],
    "edges": [{"source": "input.fragile", "target": "f.fragile"}, {"source": "f.value", "target": "t.title"}],
    "outputs": {"value": "t.value"},
}


def test_failed_element_of_twin_pipeline_element_ends_as_flat(tmp_path: Path) -> None:
    """A segment refused inside a pipeline element whose row repeats fails both copies; the rest finish, as flat."""
    nested = {
        "inputs": {"spans": "list[json]"},
        "nodes": [_task("split", SPLIT), {"id": "p", "kind": "pipeline", "graph": FRAGILE_TITLED}, _task("d", TITLE)],
        "edges": [
            {"source": "input.spans", "target": "split.spans", "kind": "map"},
            {"source": "split.segments", "target": "p.fragile", "kind": "map"},
            {"source": "p.value", "target": "d.title"},
        ],
    }
    flat = {
        "inputs": {"spans": "list[json]"},
        "nodes": [_task("split", SPLIT), _task("f", FRAGILE), _task("t", TITLE), _task("d", TITLE)],
        "edges": [
            {"source": "input.spans", "target": "split.spans", "kind": "map"},
            {"source": "split.segments", "target": "f.fragile", "kind": "map"},
            {"source": "f.value", "target": "t.title"},
            {"source": "t.value", "target": "d.title"},
        ],
    }
    pairs = {"split": "split", "p/f": "f", "p/t": "t", "d": "d"}
    _ends_as_flat(nested, flat, ["a,b", "c", "a,b"], pairs, tmp_path)


def test_blocked_pipeline_element_leaves_its_hoisted_node(tmp_path: Path) -> None:
    """A pipeline element blocked by a failed segment blocks its own nodes, not the per-record node it reads."""
    beside = {
        "inputs": {"title": "json", "v": "json"},
        "nodes": [_task("t", TITLE), _task("k", BOTH)],
        "edges": [
            {"source": "input.title", "target": "t.title"},
            {"source": "input.v", "target": "k.left"},
            {"source": "t.value", "target": "k.right"},
        ],
        "outputs": {"value": "k.value"},
    }
    nested = {
        "inputs": {"spans": "list[json]"},
        "nodes": [_task("split", SPLIT), _task("x", FRAGILE), {"id": "p", "kind": "pipeline", "graph": beside}],
        "edges": [
            {"source": "input.spans", "target": "split.spans", "kind": "map"},
            {"source": "split.segments", "target": "x.fragile", "kind": "map"},
            {"source": "input.spans", "target": "p.title", "kind": "map"},
            {"source": "x.value", "target": "p.v"},
        ],
    }
    flat = {
        "inputs": {"spans": "list[json]"},
        "nodes": [_task("split", SPLIT), _task("x", FRAGILE), _task("t", TITLE), _task("k", BOTH)],
        "edges": [
            {"source": "input.spans", "target": "split.spans", "kind": "map"},
            {"source": "split.segments", "target": "x.fragile", "kind": "map"},
            {"source": "input.spans", "target": "t.title", "kind": "map"},
            {"source": "x.value", "target": "k.left"},
            {"source": "t.value", "target": "k.right"},
        ],
    }
    pairs = {"split": "split", "x": "x", "p/t": "t", "p/k": "k"}
    _ends_as_flat(nested, flat, ["a,b", "c", "a,b"], pairs, tmp_path)


def _ends_as_flat(
    nested: Mapping[str, Any], flat: Mapping[str, Any], rows: Sequence[str], pairs: Mapping[str, str], root: Path
) -> None:
    """Run `nested` and `flat` over `rows`; each node of `pairs` ends as its flat leaf: failed, blocked and values."""
    outcome, values, events = _run(_plan(nested, "spans", rows), root / "nested")
    leaves, expected, flat_events = _run(_plan(flat, "spans", rows), root / "flat")
    assert not outcome.done and not leaves.done
    for inner, leaf in pairs.items():
        assert sorted(outcome.blocked.get(inner, ())) == sorted(leaves.blocked.get(leaf, ()))
        failed = [r.job.element for r in outcome.results.get(inner, ()) if r.failure is not None]
        assert failed == [r.job.element for r in leaves.results.get(leaf, ()) if r.failure is not None]
        assert values.get(inner, {}) == expected.get(leaf, {})
    ended = sorted((pairs[e.node], e.kind, e.job.element) for e in events if e.node in pairs and e.kind != "queued")
    flat_ended = [
        (e.node, e.kind, e.job.element) for e in flat_events if e.node in pairs.values() and e.kind != "queued"
    ]
    assert ended == sorted(flat_ended)


def test_record_input_beside_a_hoisted_read_refused_at_plan() -> None:
    """A pipeline split further than a node it reads, whose nodes also read a per-record input, is refused at plan."""
    both = {
        **SEGMENTED,
        "nodes": [*SEGMENTED["nodes"], _task("k", BOTH)],
        "edges": [
            *SEGMENTED["edges"],
            {"source": "input.title", "target": "k.left"},
            {"source": "h.value", "target": "k.right"},
        ],
    }
    nested = {
        "inputs": {"spans": "list[json]"},
        "nodes": [_task("split", SPLIT), {"id": "p", "kind": "pipeline", "graph": both}],
        "edges": [
            {"source": "input.spans", "target": "split.spans", "kind": "map"},
            {"source": "input.spans", "target": "p.title", "kind": "map"},
            {"source": "split.segments", "target": "p.audio", "kind": "map"},
        ],
    }
    with pytest.raises(NotRunYet, match="per-record input") as refused:
        _plan(nested, "spans", SPANS)
    assert refused.value.node == "p"
