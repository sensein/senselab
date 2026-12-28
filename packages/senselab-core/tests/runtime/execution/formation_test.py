"""A job is keyed by its backend's formation, whatever its length, which is a hint of its size alone."""

import importlib
import platform
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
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
from senselab_core.runtime.execution.executor import EntryAddress, JobRef, UpstreamRef
from senselab_core.runtime.execution.fragments import fragment_jobs, job_units, node_fragment
from senselab_core.runtime.execution.job import Job, Upstream, job_length_ns, job_text_chars
from senselab_core.runtime.execution.nodes import node_inputs
from senselab_core.runtime.fake_backend import EchoParams
from senselab_core.runtime.keys import MIXED, SINGLE, Call, Placement, call_identity_of
from senselab_core.runtime.planner import Plan, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.workers import mit_lock_records
from senselab_worker.units import NS_PER_S

AUDIO_TASK = TaskSpec(
    name="formation_test.identify",
    version="1",
    kind="transform",
    inputs={"audio": "Audio"},
    outputs={"value": "sha256"},
    params=EchoParams,
)
TEXT_TASK = AUDIO_TASK.model_copy(update={"name": "formation_test.score", "inputs": {"text": "json"}})
PASS_TASK = AUDIO_TASK.model_copy(update={"name": "formation_test.pass", "outputs": {"audio": "Audio"}})
SIZES = "backends.sizes_backend_fixture"
RATE = 100


def _backend(name: str, task: TaskSpec = AUDIO_TASK, **fields: Any) -> BackendSpec:  # noqa: ANN401 - BackendSpec fields
    defaults = {"version": "1", "stack": name, "env": Env.host(), "devices": ("cpu",), "worker": SIZES}
    return BackendSpec(
        **{"task": task.name, "name": name, "batch_invariant": True, "load_stub": {}, **defaults, **fields}
    )


INVARIANT = _backend("invariant")
ALONE = _backend("alone", batch_invariant=False, output_affecting=("batch_formation",))
PASS = _backend("pass", PASS_TASK, worker="backends.echo_inputs_backend_fixture")
REGISTRY = Registry()
for _task in (AUDIO_TASK, TEXT_TASK, PASS_TASK):
    REGISTRY.add_task(_task)
for _spec in (INVARIANT, ALONE, PASS):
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


SHORT, LONG = NS_PER_S // 2, 30 * NS_PER_S


@pytest.mark.logic
def test_plan_keys_a_node_on_graph_inputs_only(tmp_path: Path) -> None:
    """Before a run, a node on graph inputs is keyed by their content alone; one on upstream audio is not."""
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
    profile = ExecutionProfile.load("laptop", {"stack_preferences": {AUDIO_TASK.name: ["alone"]}})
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
@pytest.mark.parametrize(("backend", "formation", "keyed"), [("alone", SINGLE, SINGLE), ("invariant", MIXED, None)])
def test_a_recording_is_keyed_alike_at_any_length_in_plan_and_run(
    tmp_path: Path, backend: str, formation: str, keyed: str | None
) -> None:
    """A backend whose batches matter gets one item a request, and any other any; no key holds a length."""
    paths = []
    for i, length in enumerate((SHORT, LONG)):
        paths.append(str(tmp_path / f"r{i}.wav"))
        soundfile.write(paths[-1], _audio(length, i).read()[0], RATE)
    placed, jobs, placement = _planned_jobs(AUDIO_TASK, backend, paths)
    planned = node_inputs(placed, "n", IdentityPolicy(name="p")).call
    assert (placement.batch_formation, planned.batch_formation) == (formation, keyed)
    assert [call_identity_of(job.call, placement) for job in jobs] == [planned, planned]


MULTI_TASK = AUDIO_TASK.model_copy(
    update={"name": "formation_test.multi", "inputs": {"audio": "Audio", "text": "json"}}
)


@pytest.mark.logic
def test_a_multi_input_jobs_size_is_its_recordings() -> None:
    """A job of a call with a recording and a text port has the recording's length; an absent one has none."""
    audio, text = _audio(SHORT, 1), PlainText(content="xyz")
    ref = JobRef(plan_hash="0" * 64, node="n", element=(0,))
    call = Call(MULTI_TASK, EchoParams(), {"audio": audio.identity, "text": text.identity})
    job = Job(ref, call, {"audio": audio, "text": text})
    assert (job_length_ns(job), job_units(job, "audio_s"), job_units(job, "chars")) == (SHORT, SHORT / NS_PER_S, 3.0)
    assert job_length_ns(replace(job, values={"audio": UNFITTED, "text": text})) is None


@pytest.mark.logic
def test_a_stored_recording_without_a_recorded_length_has_no_size() -> None:
    """The length beside it does not stand for the job's: its size is unknown, which is no error."""
    held = _audio(SHORT, 1)
    entry = EntryAddress(checksum="python-" + "c" * 64, fingerprint="d" * 64)
    read = UpstreamRef(
        entry=entry,
        outputs="output:" + "a" * 64,
        lineage="b" * 64,
        port="audio",
        port_identity=held.identity,
        port_hasher="e" * 64,
    )
    call = Call(MULTI_TASK, EchoParams(), {"audio": held.identity, "other": held.identity})
    job = Job(
        JobRef(plan_hash="0" * 64, node="n", element=(0,)),
        call,
        {"other": held},
        upstream={"audio": Upstream((read,), PASS_TASK.name, "Audio")},
    )
    assert job_units(job, "audio_s") is None
    known = replace(job, upstream={"audio": Upstream((read.model_copy(update={"length_ns": LONG}),), "t", "Audio")})
    assert job_units(known, "audio_s") == LONG / NS_PER_S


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
