"""A stored result given to a later run, as a value or in its JSON form, is one input (#978)."""

import json
from pathlib import Path
from typing import Any

import pytest
from content_keys_fixture import (
    EMBEDDED,
    EMBEDDED_EDGES,
    USE,
    graph_of,
    keys_of,
    packaged,  # noqa: F401 - the autouse fixture of every test here
    planned,
    ran,
    terminal,
)
from senselab_core.kernel.graph import Graph
from senselab_core.kernel.wire import from_wire_form, json_form
from senselab_core.runtime.call import bind_input
from senselab_core.runtime.datasets import from_mapping
from senselab_core.runtime.execution.portable import read_outputs
from senselab_core.runtime.planner import plan
from senselab_core.testing.pools import POOL_PROFILE


def _use(source: str) -> Graph:
    return graph_of([("u", USE)], [("input.vector", "u.vector", "map")], vector=source)


@pytest.mark.contract
def test_a_stored_result_has_one_key_as_a_value_and_as_json(tmp_path: Path) -> None:
    """The next task's result is served, whether the vector comes from the pipeline, as a value or as JSON text."""
    placed, values = planned(graph_of(EMBEDDED, EMBEDDED_EDGES, number="list[json]"), [{"number": "0.25"}])
    first, store, _ = ran(placed, values, tmp_path / "first")
    [ref] = first.results["e"]
    outputs: Any = read_outputs(store, ref.entry, ref.output_identity)
    stored = outputs["vector"]
    given = {"value": from_wire_form(stored), "json": json.loads(json.dumps(json_form(stored), allow_nan=False))}
    for name, form in given.items():
        again = plan(_use("list[Embedding]"), from_mapping({"r0": {"vector": form}}), execution=POOL_PROFILE)
        identity, held, _ = bind_input("vector", "Embedding", form)
        outcome, _, events = ran(
            again, {identity: held}, tmp_path / name, results=tmp_path / "first" / "pool" / "store"
        )
        assert keys_of(outcome, "u") == keys_of(first, "u") and terminal(events, "u") == [("cache_hit", "exact")]
