"""Plans of the element tasks over the records' names, and `EQUAL`, whose two producers give equal bytes."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from content_keys_fixture import ran
from elements_fixture import BOTH, JOIN, TITLE
from routes_fixture import edge, task
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.run import bind_sources
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE

EQUAL = (
    [task("t", TITLE), task("j", JOIN), task("b", BOTH)],
    [
        edge("input.name", "t.title", "map"),
        {**edge("t.value", "j.values", "collect"), "position": 0},
        edge("t.value", "b.left"),
        edge("j.value", "b.right"),
    ],
)
"""`t` titles a record, `j` joins that one title, so `t` and `j` give equal bytes, and `b` reads both."""


def lineage_plan(  # noqa: PLR0913 - a graph and its records
    nodes: Sequence[dict[str, Any]],
    edges: Sequence[dict[str, Any]],
    names: Sequence[str],
    profile: DatasetProfile | None = None,
    outputs: Mapping[str, str] | None = None,
    groups: Sequence[str] = (),
) -> Plan:
    """Return `nodes` and `edges` planned over one record per name, read as `input.name`, with graph `outputs`.

    `groups` gives each record's `site`, when any is given.
    """
    document = {
        "inputs": {"name": "list[json]"},
        "nodes": list(nodes),
        "edges": list(edges),
        "outputs": dict(outputs or {}),
    }
    records = [
        Record(id=f"r{i}", inputs={"name": ValueInput(value=n)}, entities={"site": groups[i]} if groups else {})
        for i, n in enumerate(names)
    ]
    return plan(
        Graph.model_validate(document),
        RecordSet(records),
        config=RunConfig(),
        dataset_profile=profile,
        execution=POOL_PROFILE,
    )


def run_plan(placed: Plan, root: Path, results: Path | None = None) -> tuple[Any, Any]:
    """Run `placed` on a pool served here, its results in the store at `results`; return its outcome and store."""
    outcome, store, _ = ran(placed, bind_sources(placed), root, results)
    assert outcome.done, [r.failure for refs in outcome.results.values() for r in refs if r.failure is not None]
    return outcome, store
