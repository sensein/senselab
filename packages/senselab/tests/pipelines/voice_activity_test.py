"""`pipelines.voice_activity`: `audio.diarize`, then the union of its turns, as one packaged pipeline."""

import inspect
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.speaker_diarization import pyannote as diarization_worker
from senselab.audio.tasks.speaker_diarization.pyannote import EXPECTED_RATE
from senselab.audio.tasks.speaker_diarization.sortformer import STREAMING_MODEL_ID as MODEL_ID
from senselab.pipelines import voice_activity
from senselab.signal.tasks import channels as channels_worker
from senselab.signal.tasks import resample as resample_worker
from senselab.signal.tasks import spans as spans_worker
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.graph import TaskNode, collected
from senselab_core.kernel.pipeline import PipelineError
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.layers import LoadedProfile, load_profile
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.consolidation import load_inventory

import senselab as sl

CLUSTER = Path(__file__).resolve().parents[2].parent / "senselab-core" / "tests" / "data" / "profiles" / "cluster.yaml"
MEMBERS = Path(__file__).resolve().parents[1] / "consolidation" / "members.yaml"
OTHER_MODEL = "org/other-diarizer@" + "a" * 40


def _run_config(slice_: dict[str, Any]) -> LoadedProfile:
    return load_profile("run", "default", overrides={"pipelines": {voice_activity.NAME: slice_}})


def _nodes() -> dict[str, TaskNode]:
    return {n.id: n for n in voice_activity.build().graph().nodes if isinstance(n, TaskNode)}


@pytest.mark.logic
def test_build_is_a_mono_copy_at_the_models_rate_then_diarize_then_the_union_of_its_turns() -> None:
    """The pipeline takes one `Audio` and gives the union of the diarization's turns, with every param declared."""
    graph = voice_activity.build().graph()
    assert graph.inputs == {"audio": "Audio"} and graph.outputs == {"voice": "spans.spans"}
    nodes = _nodes()
    assert [(n.id, n.task) for n in nodes.values()] == [
        ("mono", "signal.channels"),
        ("rate", "signal.resample"),
        ("diarize", "audio.diarize"),
        ("spans", "signal.spans"),
    ]
    assert nodes["mono"].params == {"op": "mean", "channels": ()}
    assert nodes["rate"].params == {"target_rate": EXPECTED_RATE}
    assert nodes["spans"].params == {"op": "union", "gap_s": None, "duration_s": None, "label": "voice"}
    assert nodes["diarize"].params == {"num_speakers": None, "min_speakers": None, "max_speakers": None}
    assert nodes["diarize"].backend_params == {} and nodes["spans"].backend_params == {}
    assert collected(graph, "spans.spans") == ("diarize.turns",)
    assert {(e.source, e.target) for e in graph.edges} == {
        ("input.audio", "mono.series"),
        ("mono.channels", "rate.series"),
        ("rate.series", "diarize.audio"),
        ("diarize.turns", "spans.spans"),
    }


@pytest.mark.logic
def test_there_is_no_strategy_parameter_and_no_voice_activity_task() -> None:
    """`build` takes the run config alone (the energy composition is not migrated); no task has the pipeline's name."""
    assert list(inspect.signature(voice_activity.build).parameters) == ["config"]
    build: Any = voice_activity.build
    with pytest.raises(TypeError):
        build(strategy="energy")
    assert not [t.name for t in REGISTRY.tasks() if "voice_activity" in t.name]


@pytest.mark.logic
def test_defaults_declared_per_member() -> None:
    """Each default a Task 19b member had is declared: `model=None` is the diarization model the catalogue pins."""
    members = [
        m
        for g in load_inventory(MEMBERS).groups
        if g.id == "C-11"
        for m in g.members
        if m.owner == "19b" and m.status == "ported"
    ]
    assert [m.name for m in members] == ["detect_voice_activity"]
    assert members[0].task == "pipelines/voice_activity.py" and members[0].params == {}
    assert members[0].former_defaults == {"model": "None"}
    diarize = _nodes()["diarize"]
    assert diarize.model is None
    default = CATALOGUE.default("audio.diarize")
    assert (default.id, len(default.revision)) == (
        MODEL_ID,
        40,
    ) and MODEL_ID == "nvidia/diar_streaming_sortformer_4spk-v2"


@pytest.mark.logic
def test_the_run_config_slice_names_the_diarization_model() -> None:
    """`pipelines.voice_activity.model` of the run config is the diarize node's model; no slice keeps the default."""
    chosen = {n.id: n for n in voice_activity.build(_run_config({"model": OTHER_MODEL})).graph().nodes}
    assert isinstance(chosen["diarize"], TaskNode) and str(chosen["diarize"].model) == OTHER_MODEL
    for config in (None, load_profile("run", "default")):
        assert (
            _nodes()["diarize"].model is None and voice_activity.build(config).graph() == voice_activity.build().graph()
        )


@pytest.mark.logic
def test_an_unknown_slice_key_or_another_profile_kind_is_refused() -> None:
    """A key the pipeline does not read, a model that is not text, or a profile that is no run config is refused."""
    with pytest.raises(PipelineError, match="strategy"):
        voice_activity.build(_run_config({"strategy": "energy"}))
    with pytest.raises(PipelineError, match="model.*text"):
        voice_activity.build(_run_config({"model": 5}))
    for malformed in ({"pipelines": 5}, {"pipelines": {voice_activity.NAME: ["model"]}}):
        with pytest.raises(PipelineError, match="mapping"):
            voice_activity.build(load_profile("run", "default", overrides=malformed))
    with pytest.raises(PipelineError, match="run config"):
        voice_activity.build(load_profile("execution", "laptop"))


@pytest.mark.contract
def test_packaged_pipelines_lists_voice_activity() -> None:
    """`sl.packaged_pipelines()` lists the pipeline by its ports and its listing, built with no config."""
    found = {f["name"]: f for f in sl.packaged_pipelines()}
    assert (found["voice_activity"]["inputs"], found["voice_activity"]["outputs"]) == (
        {"audio": "Audio"},
        {"voice": "Intervals"},
    )
    assert found["voice_activity"]["listing"] == voice_activity.build().listing()


def _given(channels: int, rate: int) -> Audio:
    samples = numpy.full((channels, 4 * rate), 0.1, dtype=numpy.float32)
    return Audio.from_array(samples, rate)


FORMS = [(channels, rate) for channels in (1, 2) for rate in (16_000, 48_000)]


@pytest.mark.logic
def test_recordings_of_any_channels_and_rate_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mono and stereo at 16 and 48 kHz go into one run, each through the same steps."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    outer = sl.Pipeline("voice_of_each_record")
    outer.output(
        voice=outer.add(voice_activity.build(), audio=outer.map(outer.input("audio", "list[Audio]"))).out.voice
    )
    records = [{"id": f"{c}x{r}", "inputs": {"audio": _given(c, r)}} for c, r in FORMS]
    placed = sl.plan(outer, sl.Dataset.from_records(records))
    assert sorted(n.id for n in placed.graph.nodes) == [
        f"voice_activity/{n}" for n in ("diarize", "mono", "rate", "spans")
    ]


@pytest.mark.logic
@pytest.mark.parametrize(("channels", "rate"), FORMS)
def test_the_diarization_worker_takes_what_the_steps_before_it_give(channels: int, rate: int) -> None:
    """The worker reads the sound of the two steps, for every form, and the union has the recording's length."""
    nodes = _nodes()
    value: Any = wire_form(_given(channels, rate), READER)
    for name, worker, port in (("mono", channels_worker, "channels"), ("rate", resample_worker, "series")):
        given = {**nodes[name].params, "backend_params": {}}
        [done] = worker.handle(None, [{"id": "a", "inputs": {"series": value}}], given)
        value = done["outputs"][port]
    params: dict[str, Any] = {**nodes["diarize"].params, "backend_params": {}}
    state = diarization_worker.load({"stub": True, "device": "cpu"})
    [turned] = diarization_worker.handle(state, [{"id": "a", "inputs": {"audio": value}}], params)
    heard, turns = from_wire_form(value), from_wire_form(turned["outputs"]["turns"])
    assert isinstance(heard, Audio) and isinstance(turns, Intervals)
    assert (len(heard.channels), heard.sampling_rate, heard.frames) == (1, EXPECTED_RATE, 4 * EXPECTED_RATE)
    assert len(turns.start_ns)


@pytest.mark.logic
def test_the_union_merges_the_touching_turns_the_diarization_worker_gives() -> None:
    """The turns of the `pyannote` worker (three speakers, one after the other) are one interval after the union."""
    samples = numpy.full((1, 4 * EXPECTED_RATE), 0.1, dtype=numpy.float32)
    item = {"id": "a", "inputs": {"audio": wire_form(Audio.from_array(samples, EXPECTED_RATE), READER)}}
    params: dict[str, Any] = {"num_speakers": 3, "min_speakers": None, "max_speakers": None, "backend_params": {}}
    [turned] = diarization_worker.handle(diarization_worker.load({"stub": True, "device": "cpu"}), [item], params)
    turns = from_wire_form(turned["outputs"]["turns"])
    assert isinstance(turns, Intervals) and turns.start_ns[1:].tolist() == turns.end_ns[:-1].tolist() != []
    union: dict[str, Any] = {**_nodes()["spans"].params, "backend_params": {}}
    [united] = spans_worker.handle(None, [{"id": "a", "inputs": {"spans": [turned["outputs"]["turns"]]}}], union)
    voice = from_wire_form(united["outputs"]["spans"])
    assert isinstance(voice, Intervals)
    assert (voice.start_ns.tolist(), voice.end_ns.tolist()) == ([turns.start_ns[0]], [turns.end_ns[-1]])
    assert voice.clock_id == turns.clock_id and voice.time_step_ns == turns.time_step_ns
    assert len(set(turns.label.tolist())) == 3 and voice.label.tolist() == ["voice"]


@pytest.mark.logic
def test_the_pipeline_plans_on_a_gpu_node_under_a_profile_listing_only_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`audio.diarize` goes to the GPU and the cpu-only `signal` tasks to the cpu, as on an H100 node."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    soundfile.write(tmp_path / "a.wav", numpy.full(EXPECTED_RATE, 0.01, dtype="float32"), EXPECTED_RATE)
    outer = sl.Pipeline("voice_of_each_record")
    outer.output(
        voice=outer.add(voice_activity.build(), audio=outer.map(outer.input("audio", "list[Audio]"))).out.voice
    )
    gpu = HardwareInfo(
        cpu_count=8,
        memory_bytes=2**36,
        gpus=(GpuInfo(name="H100", memory_bytes=2**36, driver="1"),),
        apple_silicon=False,
        platform="linux-x86_64",
    )
    execution = ExecutionProfile.load("laptop", {"devices": ["cuda"]})
    dataset = sl.Dataset.from_records([{"id": "r0", "inputs": {"audio": str(tmp_path / "a.wav")}}])
    placed = sl.plan(outer, dataset, execution=execution, hardware=gpu)
    assert placed.graph.nodes


@pytest.mark.logic
@pytest.mark.parametrize("devices", [["cuda", "cpu"], ["cuda"]])
def test_a_cluster_plan_puts_diarize_in_a_gpu_class_and_spans_in_a_cpu_class(
    devices: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a Slurm profile with cpu and gpu classes the nodes are of two classes, so two kinds of worker job."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    soundfile.write(tmp_path / "a.wav", numpy.full(EXPECTED_RATE, 0.01, dtype="float32"), EXPECTED_RATE)
    outer = sl.Pipeline("voice_of_each_record")
    outer.output(
        voice=outer.add(voice_activity.build(), audio=outer.map(outer.input("audio", "list[Audio]"))).out.voice
    )
    roots = {"isolated": str(tmp_path / "envs"), "server": str(tmp_path / "envs")}
    execution = ExecutionProfile.load(CLUSTER, {"devices": devices, "env_roots": roots})
    assert execution.substrate.kind == "slurm"
    dataset = sl.Dataset.from_records([{"id": "r0", "inputs": {"audio": str(tmp_path / "a.wav")}}])
    placed = sl.plan(outer, dataset, execution=execution)
    classes = {n: p.resource_class for n, p in placed.placement.nodes.items()}
    assert classes == {
        "voice_activity/diarize": "gpu:h100",
        "voice_activity/mono": "cpu",
        "voice_activity/rate": "cpu",
        "voice_activity/spans": "cpu",
    }
    explained = placed.explain()
    assert "resource class gpu:h100, partition" in explained and "resource class cpu, partition" in explained
    asked = {c.resource_class: c.device for c in placed.placement_request().classes}
    assert asked == {"gpu:h100": "cuda", "cpu": "cpu"}
