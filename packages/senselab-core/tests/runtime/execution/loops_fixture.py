"""Loop graphs over the element tasks: loop `l` steps each record's start with `STEP` until `done`, `k` reads it."""

from collections.abc import Sequence
from typing import Any

from elements_fixture import STEP, TITLE
from routes_fixture import edge, task
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE

BODY = {
    "inputs": {"step": "json"},
    "nodes": [task("s", STEP)],
    "edges": [edge("input.step", "s.step")],
    "outputs": {"value": "s.value", "done": "s.done"},
}
"""One round: `s` steps the carried value."""


def looped(max_rounds: int | None = None) -> dict[str, Any]:
    """Return a graph of loop `l` over `BODY` mapped over the records' starts, carrying `step`, and `k` reading it."""
    loop = {"id": "l", "kind": "loop", "body": BODY, "until": "done", "carry": {"step": "value"}}
    return {
        "inputs": {"start": "list[json]"},
        "nodes": [{**loop, "max_rounds": max_rounds}, task("k", TITLE)],
        "edges": [edge("input.start", "l.step", "map"), edge("l.value", "k.title")],
        "outputs": {"value": "k.value"},
    }


def loop_plan(document: dict[str, Any], starts: Sequence[str]) -> Plan:
    """Return `document` planned over one record per start."""
    records = [Record(id=f"r{i}", inputs={"start": ValueInput(value=s)}) for i, s in enumerate(starts)]
    return plan(Graph.model_validate(document), RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)
