"""Element splits per segment, groups of records (`over`) and `collect` ports, run through the plan runner."""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import FRAGILE, HEAR, JOIN, SPLIT, TITLE, packaged_here
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.events import EventLog
from senselab_core.runtime.execution.executor import ResultRef
from senselab_core.runtime.execution.portable import read_outputs
from senselab_core.runtime.execution.run import bind_sources
from senselab_core.runtime.planner import InvalidGraph, NotRunYet, Plan, plan
from senselab_core.testing.pools import POOL_PROFILE, served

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


def _plan(document: Mapping[str, Any], rows: Sequence[Mapping[str, str]], entities: Sequence[str] = ()) -> Plan:
    records = [
        Record(
            id=f"r{i}",
            entities={"participant": entities[i]} if entities else {},
            inputs={k: ValueInput(value=v) for k, v in row.items()},
        )
        for i, row in enumerate(rows)
    ]
    return plan(Graph.model_validate(document), RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)


def _run(placed: Plan, root: Path) -> tuple[runner.RunOutcome, dict[str, dict[tuple[int, ...], Any]]]:
    """Run `placed` on a pool served under `root`; return its outcome and each node's `value` by element."""
    with served(root / "pool") as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=root / "pydra").run_plan(
            placed, session, values=bind_sources(placed), events=EventLog(root / "run", "a1", 1)
        )
        values = {
            node: {r.job.element: _value(session.store, r) for r in refs if r.failure is None}
            for node, refs in outcome.results.items()
        }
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


@pytest.mark.xfail(
    raises=NotRunYet,
    strict=True,
    reason="pydra cannot gather a record axis per group: a combiner removes split fields and never groups by a value",
)
def test_over_participant_gathers_each_group_in_record_order(tmp_path: Path) -> None:
    """A node over `participant` runs once per participant, reading its records' results in record order."""
    document = {
        "inputs": {"name": "list[json]"},
        "nodes": [_task("t", TITLE), _task("j", JOIN, over="participant")],
        "edges": [_edge("input.name", "t.title", "map"), _edge("t.value", "j.values")],
    }
    rows = [{"name": n} for n in ("a", "b", "c", "d")]
    outcome, values = _run(_plan(document, rows, entities=["p2", "p1", "p2", "p1"]), tmp_path)
    assert outcome.done and values["j"] == {(0,): "t:b+t:d", (1,): "t:a+t:c"}


@pytest.mark.xfail(
    raises=NotRunYet,
    strict=True,
    reason="pydra resolves an input only when it is a lazy field itself, never lazy fields held in a list",
)
def test_collect_runs_once_all_sources_done(tmp_path: Path) -> None:
    """A port fed by two `collect` edges runs once per record, after both sources, reading them in position order."""
    document = {
        "inputs": {"name": "list[json]"},
        "nodes": [_task("a", TITLE), _task("b", TITLE), _task("j", JOIN)],
        "edges": [
            _edge("input.name", "a.title", "map"),
            _edge("a.value", "b.title"),
            _edge("b.value", "j.values", "collect", position=0),
            _edge("a.value", "j.values", "collect", position=1),
        ],
    }
    outcome, values = _run(_plan(document, [{"name": "x"}, {"name": "y"}]), tmp_path)
    assert outcome.done and values["j"] == {(0,): "t:t:x+t:x", (1,): "t:t:y+t:y"}
