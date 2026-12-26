"""A job's formation and key are its own: its backend's fixed formation or its length's bucket."""

import importlib
import platform
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from pydantic import ValidationError
from senselab_core.kernel.absent import UNFITTED
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskSpec
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.identity import IdentityPolicy
from senselab_core.kernel.signals import Audio, PlainText
from senselab_core.runtime.call import Packaged, RunConfig, bind_input, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.batching import (
    BucketGrid,
    formation_class_of,
    job_length_ns,
    job_text_chars,
    keyed_formation,
    recording_span_ns,
)
from senselab_core.runtime.execution.executor import JobRef
from senselab_core.runtime.execution.fragments import fragment_jobs, node_fragment
from senselab_core.runtime.execution.job import Job
from senselab_core.runtime.execution.nodes import node_inputs
from senselab_core.runtime.fake_backend import EchoParams
from senselab_core.runtime.keys import (
    MIXED,
    SINGLE,
    Call,
    Placement,
    call_identity_of,
    fixed_formation,
    request_components,
)
from senselab_core.runtime.planner import Plan, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.workers import mit_lock_records
from senselab_worker.units import NS_PER_S

AUDIO_TASK = TaskSpec(
    name="batching_test.identify",
    version="1",
    kind="transform",
    inputs={"audio": "Audio"},
    outputs={"value": "sha256"},
    params=EchoParams,
)
TEXT_TASK = AUDIO_TASK.model_copy(update={"name": "batching_test.score", "inputs": {"text": "json"}})
PASS_TASK = AUDIO_TASK.model_copy(update={"name": "batching_test.pass", "outputs": {"audio": "Audio"}})
SIZES = "backends.sizes_backend_fixture"
RATE = 100
GRID = BucketGrid.load_default()


def _backend(name: str, task: TaskSpec = AUDIO_TASK, **fields: Any) -> BackendSpec:  # noqa: ANN401 - BackendSpec fields
    defaults = {"version": "1", "stack": name, "env": Env.host(), "devices": ("cpu",), "worker": SIZES}
    return BackendSpec(
        **{"task": task.name, "name": name, "batch_invariant": True, "load_stub": {}, **defaults, **fields}
    )


INVARIANT = _backend("invariant")
BUCKETED = _backend("bucketed", batch_invariant=False, output_affecting=("batch_formation",))
UNKEYED = _backend("unkeyed", batch_invariant=False)
PASS = _backend("pass", PASS_TASK, worker="backends.echo_inputs_backend_fixture")
TEXT_BUCKETED = _backend("text_bucketed", TEXT_TASK, batch_invariant=False, output_affecting=("batch_formation",))
REGISTRY = Registry()
for _task in (AUDIO_TASK, TEXT_TASK, PASS_TASK):
    REGISTRY.add_task(_task)
for _spec in (INVARIANT, BUCKETED, UNKEYED, TEXT_BUCKETED, PASS):
    REGISTRY.add_backend(_spec)


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)


@pytest.fixture(autouse=True)
def packaged() -> Iterator[None]:
    """The engine reads this module's registry, opens every env as this interpreter, locked to MIT code."""
    previous = use_packaged(Packaged(Catalogue(entries=()), _this_interpreter, REGISTRY, mit_lock_records))
    yield
    use_packaged(previous)


@pytest.fixture
def sizes() -> list[int]:
    """The sizes of the requests the fixture backend is sent in this test."""
    recorded: list[int] = importlib.import_module(SIZES).SIZES
    recorded.clear()
    return recorded


def _audio(length_ns: int, seed: int) -> Audio:
    frames = max(1, length_ns * RATE // NS_PER_S)
    return Audio.from_array(numpy.full(frames, seed / (seed + 1), dtype=numpy.float32), RATE)


def _jobs(lengths: list[int], node: str = "n", plan: str = "0" * 64, task: TaskSpec = AUDIO_TASK) -> list[Job]:
    jobs = []
    for i, length in enumerate(lengths):
        audio = _audio(length, i)
        ref = JobRef(plan_hash=plan, node=node, element=(i,))
        jobs.append(Job(ref, Call(task, EchoParams(), {"audio": audio.identity}), {"audio": audio}))
    return jobs


def _text_jobs(*texts: str) -> list[Job]:
    jobs = []
    for i, text in enumerate(texts):
        identity, value, _ = bind_input("text", "json", text)
        ref = JobRef(plan_hash="0" * 64, node="n", element=(i,))
        jobs.append(Job(ref, Call(TEXT_TASK, EchoParams(), {"text": identity}), {"text": value}))
    return jobs


SHORT, LONG = GRID.edges_ns[0] // 2, GRID.edges_ns[-1]


@pytest.mark.logic
def test_plan_keys_a_bucketed_node_on_graph_inputs_only(tmp_path: Path) -> None:
    """Before a run, a bucketed node on graph inputs is keyed by their content alone; one on upstream audio is not."""
    paths = []
    for i, length in enumerate((SHORT, LONG)):
        paths.append(tmp_path / f"r{i}.wav")
        soundfile.write(paths[-1], _audio(length, i).read()[0], RATE)
    graph = Graph(
        inputs={"audio": "list[Audio]"},
        nodes=(
            TaskNode(id="pass", task=PASS_TASK.name, task_version="1"),
            TaskNode(id="direct", task=AUDIO_TASK.name, task_version="1"),
            TaskNode(id="after", task=AUDIO_TASK.name, task_version="1"),
        ),
        edges=(
            Edge(source="input.audio", target="pass.audio", kind="map"),
            Edge(source="input.audio", target="direct.audio", kind="map"),
            Edge(source="pass.audio", target="after.audio"),
        ),
        outputs={"direct": "direct.value", "after": "after.value"},
    )
    rows = [Record(id=f"r{i}", inputs={"audio": ValueInput(value=str(p))}) for i, p in enumerate(paths)]
    profile = ExecutionProfile.load("laptop", {"stack_preferences": {AUDIO_TASK.name: ["bucketed"]}})
    placed = plan(graph, RecordSet(rows), config=RunConfig(), execution=profile)
    nodes = pytest.importorskip("senselab_core.runtime.execution.nodes")
    refs = nodes.input_refs(placed, pytest.importorskip("senselab_core.runtime.execution.run").bind_sources(placed))
    keys = nodes.plan_keys(placed, refs)
    assert {n for n, _ in keys} == {"pass", "direct"}
    assert keys[("direct", (0,))] != keys[("direct", (1,))]
    first, second = placed.manifest.rows
    held = (first, second.model_copy(update={"inputs": first.inputs}))
    same = replace(placed, manifest=placed.manifest.model_copy(update={"rows": held}))
    assert (
        nodes.plan_keys(same, refs)[("direct", (0,))]
        == nodes.plan_keys(same, refs)[("direct", (1,))]
        == keys[("direct", (0,))]
    )


def _planned_jobs(task: TaskSpec, backend: str, rows: list[str]) -> tuple[Plan, list[Job], Placement]:
    """Plan one node of `task` on `backend` over `rows` and form its jobs as the run does."""
    port, kind = next(iter(task.inputs.items()))
    graph = Graph(
        inputs={port: f"list[{kind}]"},
        nodes=(TaskNode(id="n", task=task.name, task_version="1"),),
        edges=(Edge(source=f"input.{port}", target=f"n.{port}", kind="map"),),
        outputs={"value": "n.value"},
    )
    records = [Record(id=f"r{i}", inputs={port: ValueInput(value=v)}) for i, v in enumerate(rows)]
    profile = ExecutionProfile.load("laptop", {"stack_preferences": {task.name: [backend]}})
    placed = plan(graph, RecordSet(records), config=RunConfig(), execution=profile)
    bound = {bind_input(port, kind, v)[0]: bind_input(port, kind, v)[1] for v in rows}
    jobs, placement = fragment_jobs(node_fragment(placed, "n"), placed, bound)
    return placed, jobs, placement


@pytest.mark.logic
def test_a_text_call_to_a_bucketed_backend_is_single_in_plan_and_run() -> None:
    """A call with no recording input is `single` in the plan's call identity and the run's key."""
    placed, jobs, placement = _planned_jobs(TEXT_TASK, "text_bucketed", ["a", "bb"])
    planned = node_inputs(placed, "n", IdentityPolicy(name="p")).call
    for job in jobs:
        picked, unrecorded = keyed_formation(job, placement.backend, GRID)
        keyed = replace(placement, **request_components(placement.backend, job.call.task, picked))
        assert (picked, unrecorded) == (SINGLE, None)
        assert call_identity_of(job.call, keyed) == planned
    assert planned.batch_formation == SINGLE


@pytest.mark.logic
def test_a_recording_call_to_a_bucketed_backend_keeps_its_buckets(tmp_path: Path) -> None:
    """Each recording job is sent in its length's bucket and keyed under the grid's class the plan names."""
    paths = []
    for i, length in enumerate((SHORT, LONG)):
        paths.append(str(tmp_path / f"r{i}.wav"))
        soundfile.write(paths[-1], _audio(length, i).read()[0], RATE)
    placed, jobs, placement = _planned_jobs(AUDIO_TASK, "bucketed", paths)
    planned = node_inputs(placed, "n", IdentityPolicy(name="p")).call
    picked = [keyed_formation(job, placement.backend, GRID)[0] for job in jobs]
    assert picked == [GRID.formation(SHORT), GRID.formation(LONG)] and planned.batch_formation == GRID.unindexed
    for job, formation in zip(jobs, picked, strict=True):
        keyed = replace(placement, **request_components(placement.backend, job.call.task, formation))
        assert call_identity_of(job.call, keyed) == planned


@pytest.mark.logic
def test_a_recording_job_whose_recording_is_absent_stays_in_its_calls_class() -> None:
    """A recording call's job with no length is sent in the grid's first bucket, never `single`."""
    [job] = _jobs([SHORT])
    gone = replace(job, values={"audio": UNFITTED})
    assert job_length_ns(gone) is None
    assert keyed_formation(gone, BUCKETED, GRID) == (GRID.formation(0), None)


SERIES_TASK = AUDIO_TASK.model_copy(update={"name": "batching_test.series", "inputs": {"series": "RegularSeries"}})
MULTI_TASK = AUDIO_TASK.model_copy(update={"name": "batching_test.multi", "inputs": {"audio": "Audio", "text": "json"}})
CLIPS_TASK = AUDIO_TASK.model_copy(update={"name": "batching_test.clips", "inputs": {"clips": "list[Audio]"}})
VIDEO_TASK = AUDIO_TASK.model_copy(update={"name": "batching_test.video", "inputs": {"video": "Video"}})


@pytest.mark.logic
@pytest.mark.parametrize(
    ("task", "input_types", "fixed"),
    [
        (AUDIO_TASK, {}, None),
        (SERIES_TASK, {"series": "Audio"}, None),
        (SERIES_TASK, {}, SINGLE),
        (MULTI_TASK, {}, None),
        (CLIPS_TASK, {}, SINGLE),
        (VIDEO_TASK, {}, SINGLE),
        (TEXT_TASK, {}, SINGLE),
    ],
)
def test_a_call_is_bucketed_only_when_a_port_as_read_is_a_recording(
    task: TaskSpec, input_types: dict[str, str], fixed: str | None
) -> None:
    """A bucket-keying backend's call is bucketed iff a port, as the backend reads it, is a recording; else `single`."""
    registry = Registry()
    registry.add_task(task)
    keyed = _backend(
        "keyed", task, batch_invariant=False, output_affecting=("batch_formation",), input_types=input_types
    )
    invariant = _backend("invariant", task, input_types=input_types)
    for backend in (keyed, invariant):
        registry.add_backend(backend)
    assert (fixed_formation(keyed, task), formation_class_of(keyed, task)) == (fixed, fixed or GRID.unindexed)
    assert fixed_formation(invariant, task) == formation_class_of(invariant, task) == MIXED


@pytest.mark.logic
def test_a_multi_input_jobs_length_is_its_recordings() -> None:
    """A job of a call with a recording and a text port is bucketed by the recording's length alone."""
    audio = Audio.from_array(numpy.zeros(1, dtype=numpy.float32), NS_PER_S)
    span = recording_span_ns(audio)
    assert span is not None
    text = PlainText(content="x" * (span + 1))
    ref = JobRef(plan_hash="0" * 64, node="n", element=(0,))
    job = Job(
        ref,
        Call(MULTI_TASK, EchoParams(), {"audio": audio.identity, "text": text.identity}),
        {"audio": audio, "text": text},
    )
    keyed = _backend("keyed", MULTI_TASK, batch_invariant=False, output_affecting=("batch_formation",))
    assert job_length_ns(job) == span
    assert keyed_formation(job, keyed, GRID) == (GRID.formation(span), None)


@pytest.mark.logic
def test_bucket_index_is_not_in_the_call_identity() -> None:
    """Two buckets of a grid are one identity, another grid or `single` another; an off-rule formation is refused."""
    job = _jobs([SHORT])[0]
    base = Placement(backend=BUCKETED, backend_params=BUCKETED.params(), device="cpu")

    def key(formation: str) -> str:
        return call_identity_of(job.call, replace(base, batch_formation=formation)).digest()

    other_grid = GRID.model_copy(update={"id": "other"})
    assert key(GRID.formation(SHORT)) == key(GRID.formation(LONG))
    assert len({key(GRID.formation(SHORT)), key(other_grid.formation(SHORT)), key(SINGLE)}) == 3
    assert request_components(BUCKETED, AUDIO_TASK, GRID.formation(SHORT))["batch_formation"] == GRID.formation(SHORT)
    refused = [
        (BUCKETED, AUDIO_TASK, MIXED),
        (BUCKETED, AUDIO_TASK, SINGLE),
        (UNKEYED, AUDIO_TASK, GRID.formation(SHORT)),
        (UNKEYED, AUDIO_TASK, None),
        (INVARIANT, AUDIO_TASK, SINGLE),
        (TEXT_BUCKETED, TEXT_TASK, GRID.formation(SHORT)),
        (TEXT_BUCKETED, TEXT_TASK, GRID.unindexed),
    ]
    for backend, task, formation in refused:
        with pytest.raises(ValueError, match=f"formation {formation!r}"):
            request_components(backend, task, formation)


@pytest.mark.logic
def test_grid_buckets_by_edges_and_refuses_bad_edges() -> None:
    """A length at an edge opens the next bucket; edges that are empty, not positive or not increasing are refused."""
    first, second = GRID.edges_ns[:2]
    assert [GRID.formation(n) for n in (first - 1, first, second - 1, second)] == [
        f"bucket:{GRID.id}:{i}" for i in (0, 1, 1, 2)
    ]
    for edges in ((), (0,), (-first,), (second, first), (first, first)):
        with pytest.raises(ValidationError):
            BucketGrid(id="bad", edges_ns=edges)
    with pytest.raises(ValidationError):
        BucketGrid(id="", edges_ns=(first,))


@pytest.mark.logic
def test_a_held_texts_characters_are_its_input_size() -> None:
    """A job holding text gives its code points and no recording length; a job holding audio gives no characters."""
    text = PlainText(content="na\u00efve caf\u00e9")
    job = Job(
        JobRef(plan_hash="0" * 64, node="n", element=(0,)),
        Call(TEXT_TASK, EchoParams(), {"text": text.identity}),
        {"text": text},
    )
    assert (job_text_chars(job), job_length_ns(job)) == (10, None)
    [audio] = _jobs([SHORT])
    assert job_text_chars(audio) is None
