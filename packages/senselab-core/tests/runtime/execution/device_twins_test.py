"""Nodes of one backend and inputs placed on two devices of one plan each get their own result."""

import dataclasses
from collections.abc import Iterator
from pathlib import Path

import pytest
from elements_fixture import TITLE, packaged_here
from runs_fixture import run_served
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE

pytestmark = pytest.mark.contract

DEVICES = {"on_cpu": "cpu", "on_mps": "mps"}
"""Each node and the device it is placed on; the device kinds differ, so do the contexts' numerics."""


@pytest.fixture(autouse=True)
def elements(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The runner reads the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _twins() -> Plan:
    """Return a plan of one `TITLE` node per entry of `DEVICES`, each reading the one graph input, on its device."""
    graph = Graph(
        inputs={"title": "list[json]"},
        nodes=tuple(TaskNode(id=n, task=TITLE.name, task_version="1") for n in DEVICES),
        edges=tuple(Edge(source="input.title", target=f"{n}.title", kind="map") for n in DEVICES),
    )
    placed = plan(
        graph,
        RecordSet([Record(id="r0", inputs={"title": ValueInput(value="x")})]),
        config=RunConfig(),
        execution=POOL_PROFILE,
    )
    nodes = {n: p.model_copy(update={"device": DEVICES[n]}) for n, p in placed.placement.nodes.items()}
    return dataclasses.replace(placed, placement=placed.placement.model_copy(update={"nodes": nodes}))


def test_twins_on_two_devices_each_run_and_keep_their_own_result(tmp_path: Path) -> None:
    """Both nodes have one checksum; each runs in its own device's context and is given its own entry."""
    outcome, values, _ = run_served(_twins(), tmp_path)
    refs = {n: outcome.results[n][0] for n in DEVICES}
    assert outcome.done and all(r.failure is None and r.served is None for r in refs.values())
    assert len({r.key_digest for r in refs.values()}) == 1
    assert len({r.entry.fingerprint for r in refs.values() if r.entry is not None}) == len(DEVICES)
    assert [list(values[n].values()) for n in DEVICES] == [["t:x"]] * len(DEVICES)
