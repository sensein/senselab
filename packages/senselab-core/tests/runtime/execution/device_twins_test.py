"""Nodes of one backend and inputs placed on two devices of one plan each get their own result."""

import dataclasses
import importlib.util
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

PLACEMENTS = (("cpu", "mps"), ("cpu", "mps", "mps"), ("mps", "cpu", "cpu"))
"""The device of each node `n<i>` of a plan, in node order; the device kinds differ, so do the contexts' numerics."""


@pytest.fixture(autouse=True)
def elements(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The runner reads the element tasks' registry; the cache is here; this host's torch, if any, has an mps device.

    The devices name two placements: no backend here computes on one.
    """
    if importlib.util.find_spec("torch") is not None:  # the worker's device check asks it
        monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _twins(devices: dict[str, str]) -> Plan:
    """Return a plan of one `TITLE` node per entry of `devices`, each reading the one graph input, on its device."""
    graph = Graph(
        inputs={"title": "list[json]"},
        nodes=tuple(TaskNode(id=n, task=TITLE.name, task_version="1") for n in devices),
        edges=tuple(Edge(source="input.title", target=f"{n}.title", kind="map") for n in devices),
    )
    placed = plan(
        graph,
        RecordSet([Record(id="r0", inputs={"title": ValueInput(value="x")})]),
        config=RunConfig(),
        execution=POOL_PROFILE,
    )
    nodes = {n: p.model_copy(update={"device": devices[n]}) for n, p in placed.placement.nodes.items()}
    return dataclasses.replace(placed, placement=placed.placement.model_copy(update={"nodes": nodes}))


@pytest.mark.parametrize("placed_on", PLACEMENTS, ids="-".join)
def test_twins_on_two_devices_each_run_and_keep_their_own_result(tmp_path: Path, placed_on: tuple[str, ...]) -> None:
    """All nodes have one checksum; each device's nodes get one entry, computed there, and no two devices share one."""
    devices = {f"n{i}": d for i, d in enumerate(placed_on)}
    outcome, values, _ = run_served(_twins(devices), tmp_path)
    refs = {n: outcome.results[n][0] for n in devices}
    assert outcome.done and all(r.failure is None and r.entry is not None for r in refs.values())
    assert len({r.key_digest for r in refs.values()}) == 1
    entries = {d: {r.entry.fingerprint for n, r in refs.items() if devices[n] == d and r.entry} for d in placed_on}
    assert all(len(e) == 1 for e in entries.values()) and len(set.union(*entries.values())) == len(entries)
    assert {devices[n] for n, r in refs.items() if r.served is None} == set(placed_on)
    assert [list(values[n].values()) for n in devices] == [["t:x"]] * len(devices)
