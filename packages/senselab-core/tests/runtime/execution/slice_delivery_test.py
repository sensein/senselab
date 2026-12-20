"""The values of a node's declared profile slices reach its worker through a pool run, and a loaded plan holds them."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pool_stack_fixture import packaged, registry
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.kernel.declare import TaskParams, TaskSpec
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.runtime.call import RunConfig, bind_input
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.results import Output
from senselab_core.runtime.execution.run import load_plan, prepare, start
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE, served

pytestmark = pytest.mark.contract

BACKEND = "backends.slices_backend_fixture"
SLICE = "dataset.fitted.onset"
TASK = TaskSpec(
    name="slice_delivery_test.read",
    version="1",
    kind="transform",
    inputs={"text": "json"},
    outputs={"value": "sha256"},
    params=TaskParams,
    profile_slices=(SLICE,),
)


def _planned(onset: float) -> tuple[Plan, dict[str, Any]]:
    graph = Graph(
        inputs={"text": "list[json]"},
        nodes=(TaskNode(id="a", task=TASK.name, task_version="1"),),
        edges=(Edge(source="input.text", target="a.text", kind="map"),),
        outputs={"value": "a.value"},
    )
    records = RecordSet([Record(id="r0", inputs={"text": ValueInput(value="t")})])
    placed = plan(
        graph,
        records,
        config=RunConfig(),
        execution=POOL_PROFILE,
        dataset_profile=DatasetProfile(name="toy", fitted={"onset": onset}),
    )
    return placed, {bind_input("x", "json", "t")[0]: "t"}


def _expected(onset: float) -> str:
    return hashlib.sha256(json.dumps({SLICE: onset}, sort_keys=True).encode()).hexdigest()


def test_the_worker_receives_the_value_of_each_declared_slice(tmp_path: Path) -> None:
    """The worker's request holds `slices`, the value the dataset profile gave the node, by resolved name."""
    with (
        packaged(
            registry(TASK, worker=BACKEND), tmp_path / "cache", Catalogue.load("format: catalogue@2.0\nentries: []\n")
        ),
        served(tmp_path, POOL_PROFILE) as (session, _),
    ):
        placed, values = _planned(0.25)
        run = start(placed, session, values=values)
        assert run.wait(timeout=180).done
        found = [given for _, given in run.results()]
        assert all(isinstance(given, Output) for given in found)
        assert [str(given.outputs["value"]) for given in found if isinstance(given, Output)] == [_expected(0.25)]


def test_a_plan_read_from_its_run_directory_holds_the_same_values(tmp_path: Path) -> None:
    """A plan rebuilt by `load_plan` holds the values its identities were taken from."""
    with packaged(
        registry(TASK, worker=BACKEND), tmp_path / "cache", Catalogue.load("format: catalogue@2.0\nentries: []\n")
    ):
        placed, _ = _planned(0.25)
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        prepare(placed, run_dir, tmp_path / "store", tmp_path / "pool")
        assert dict(load_plan(run_dir).slice_values["a"]) == {SLICE: 0.25}
