"""The `localize_events` pipeline: its graph, the run-config settings it reads, and its plan on a GPU node."""

from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import canned_events_fixture
import canned_unread_fixture
import pytest
from senselab.pipelines import localize_events, sweep_events
from senselab.signal.tasks import channels as channels_worker
from senselab.signal.tasks import resample as resample_worker
from senselab.video.tasks.localize_events import vllm as localize_worker
from senselab.video.tasks.localize_events.api import packaged_settings
from senselab.video.tasks.localize_events.vllm_backend import VllmParams
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.graph import TaskNode
from senselab_core.kernel.leaves import given_types, leaf_graph
from senselab_core.kernel.pipeline import PipelineError
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.audio_io import READER
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.layers import LoadedProfile, load_profile
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing import synth
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_worker.units import NS_PER_S
from silent_run_fixture import canned_steps, run_silent, silent_recording
from silent_video_fixture import demuxed_silent, reached

import senselab as sl

GIVEN = {"instruction": "List them.", "labels": {"red square": "a red square is on the screen"}}
GPU_HOST = HardwareInfo(
    cpu_count=8,
    memory_bytes=2**36,
    gpus=(GpuInfo(name="planning GPU", memory_bytes=2**37, driver="1"),),
    apple_silicon=False,
    platform="linux-x86_64",
)
"""A host with one GPU, so the cuda backend places; planning starts no worker."""
CANNED: dict[str, dict[str, Any]] = {
    **canned_events_fixture.STEPS,
    "video.standardize": {},
    "video.localize_events": {
        "models": (localize_worker.QWEN3_OMNI,),
        "params": VllmParams,
        "precision": {"cpu": "float32"},
        "name": "vllm",
        "stack": "vllm",
        "reads_clips": True,
    },
}
"""The steps a canned worker does, with what their backends declare."""
"""The stack preferences under which windows and crop cut a video."""


def _config(**settings: Any) -> LoadedProfile:  # noqa: ANN401
    return load_profile("run", "default", overrides={"pipelines": {localize_events.NAME: {**GIVEN, **settings}}})


def _nodes(config: LoadedProfile) -> dict[str, TaskNode]:
    return {n.id: n for n in localize_events.build(config).graph().nodes if isinstance(n, TaskNode)}


@pytest.mark.logic
def test_the_clips_are_localized_beside_the_recordings_whole_audio() -> None:
    """Standardize, demux, windows, crop, then each clip is localized with the demuxed audio of its record."""
    graph = localize_events.build(_config()).graph()
    edges = {(e.source, e.target, e.kind) for e in graph.edges}
    assert {
        ("input.video", "standardize.video", "plain"),
        ("standardize.video", "demux.video", "plain"),
        ("standardize.video", "windows.series", "plain"),
        ("windows.windows", "clips.spans", "plain"),
        ("clips.clips", "localize_events.video", "map"),
        ("demux.audio", "mono.series", "plain"),
        ("mono.channels", "rate.series", "plain"),
        ("rate.series", "localize_events.audio", "plain"),
        ("localize_events.segments", "segments.elements", "gather"),
        ("clips.extents", "segments.windows", "plain"),
        ("localize_events.points", "points.elements", "gather"),
        ("clips.extents", "points.windows", "plain"),
    } <= edges
    assert dict(graph.outputs)["failed"] == "segments.absent"
    assert not any(e.source == "demux.audio" and e.target.startswith("localize_events") for e in graph.edges)
    assert (dict(graph.inputs), set(graph.outputs)) == ({"video": "Video"}, {"segments", "points", "failed"})


def _back(edges: Mapping[str, tuple[str, str]], port: str, through: Mapping[str, str]) -> list[tuple[str, str]]:
    """Return the edges from `port` back to a graph input: each node is entered by its port of `through`."""
    path = []
    while port in edges:
        source, kind = edges[port]
        path.append((source, kind))
        node = source.split(".")[0]
        if node == "input":
            break
        port = f"{node}.{through[node]}"
    return path


@pytest.mark.logic
def test_every_mapped_job_reads_the_audio_demuxed_from_its_own_records_video() -> None:
    """Each job's clip and audio come from one record's standardized video.

    The audio arrives by plain edges through demux, mixing and resampling; the clip through the one map over that
    video's crops.
    """
    graph = localize_events.build(_config()).graph()
    edges = {e.target: (e.source, e.kind) for e in graph.edges}
    through = {"rate": "series", "mono": "series", "demux": "video", "standardize": "video", "clips": "series"}
    audio = _back(edges, "localize_events.audio", through)
    video = _back(edges, "localize_events.video", through)
    assert [s for s, _ in audio] == [
        "rate.series", "mono.channels", "demux.audio", "standardize.video", "input.video"
    ]  # fmt: skip
    assert [s for s, _ in video] == ["clips.clips", "standardize.video", "input.video"]
    assert {k for _, k in audio} == {"plain"} and [k for _, k in video] == ["map", "plain", "plain"]


@pytest.mark.logic
def test_the_settings_are_the_run_configs_over_the_packaged_window_and_gap() -> None:
    """The window, hop and gap default to the packaged settings; a run config's values take their place."""
    packaged = packaged_settings()
    nodes = _nodes(_config())
    assert (nodes["windows"].params["length_s"], nodes["windows"].params["hop_s"]) == (
        packaged.window.length_s,
        packaged.window.hop_s,
    )
    assert nodes["segments"].params["gap_s"] == packaged.gap_s
    assert nodes["standardize"].params["profile"] == "transient"
    given = _nodes(_config(length_s=10.0, hop_s=5.0, gap_s=0.5, fps="5/2", point_labels=["red square"]))
    assert (given["windows"].params["length_s"], given["segments"].params["gap_s"]) == (10.0, 0.5)
    assert given["localize_events"].params["fps"] == "5/2"


@pytest.mark.logic
@pytest.mark.parametrize("pipeline", [localize_events, sweep_events])
def test_the_score_of_the_joined_events_is_off_and_goes_to_both_merges(pipeline: ModuleType) -> None:
    """`score` changes the two merges alone; the model gives no scores that `max` or `mean` could join."""

    def nodes(**settings: Any) -> dict[str, Any]:  # noqa: ANN401
        given = {"pipelines": {pipeline.NAME: {**GIVEN, **settings}}}
        built = pipeline.build(load_profile("run", "default", overrides=given))
        return {n.id: n.model_dump(mode="json") for n in built.graph().nodes}

    off, on = nodes(), nodes(score="agreement")
    assert {name for name in off if off[name] != on[name]} == {"segments", "points"}
    for name in ("segments", "points"):
        assert (off[name]["params"]["score"], on[name]["params"].pop("score")) == (None, "agreement")
        off[name]["params"].pop("score")
        assert off[name] == on[name]
    for score in ("max", "mean", "min"):
        with pytest.raises(PipelineError, match=f"score='{score}'.*'agreement'"):
            nodes(score=score)


@pytest.mark.logic
def test_the_events_of_overlapping_windows_have_their_agreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked for, the segments have a column `score`; the stub finds its event at the start of every window."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    built = localize_events.build(_config(length_s=1.0, hop_s=0.5, gap_s=0.0, fps="5", score="agreement"))
    segments = run_silent(built, ("segments",), tmp_path, canned_events_fixture.__name__, CANNED)["segments"]
    assert isinstance(segments, Intervals) and segments.values is not None
    assert segments.value_names == ("score",) and set(segments.values[:, 0].tolist()) == {1.0}


@pytest.mark.logic
def test_the_audio_is_mixed_to_mono_and_resampled_to_the_models_rate() -> None:
    """The demuxed audio is averaged over its channels and resampled to the packaged model rate before the task."""
    nodes = _nodes(_config())
    assert (nodes["mono"].task, nodes["mono"].params["op"]) == ("signal.channels", "mean")
    assert (nodes["rate"].task, nodes["rate"].params["target_rate"]) == (
        "signal.resample",
        packaged_settings().audio_rate,
    )


@pytest.mark.logic
def test_a_48_khz_stereo_soundtrack_reaches_the_task_as_mono_at_the_models_rate() -> None:
    """A 48 kHz stereo recording, mixed and resampled as the pipeline does, is taken by the task's worker."""
    stereo = synth.tone(440.0, duration_s=2.0, sampling_rate=48_000, channels=2)
    nodes = _nodes(_config())
    [mixed] = channels_worker.handle(
        None,
        [{"id": "a", "inputs": {"series": wire_form(stereo, READER)}}],
        {**nodes["mono"].params, "backend_params": {}},
    )
    [rated] = resample_worker.handle(
        None,
        [{"id": "a", "inputs": {"series": mixed["outputs"]["channels"]}}],
        {**nodes["rate"].params, "backend_params": {}},
    )
    audio = rated["outputs"]["series"]
    video = synth_video(scratch_directory() / "stereo.avi", frames=50)
    state = localize_worker.load({"stub": True, "device": "cpu"})
    params = {
        **nodes["localize_events"].params,
        "fps": "5",
        "backend_params": {"settings": VllmParams().settings.model_dump(mode="json")},
    }
    [found] = localize_worker.handle(
        state, [{"id": "a", "inputs": {"video": wire_form(video), "audio": audio}}], params
    )
    assert "outputs" in found, found.get("error")


@pytest.mark.logic
@pytest.mark.parametrize(
    "section",
    [{}, {"instruction": "x"}, {**GIVEN, "window": 30}, "labels"],
    ids=["empty", "no-labels", "unknown-key", "not-a-mapping"],
)
def test_a_malformed_section_is_refused(section: Any) -> None:  # noqa: ANN401
    """The section is a mapping with `instruction` and `labels` and only the keys `build` reads."""
    config = load_profile("run", "default", overrides={"pipelines": {localize_events.NAME: section}})
    with pytest.raises(PipelineError, match=localize_events.NAME):
        localize_events.build(config)


@pytest.mark.logic
def test_no_config_and_another_profile_kind_are_refused() -> None:
    """The labels have no default, so a build without a run config is refused; `EXAMPLE` builds the listing."""
    for config in (None, load_profile("execution", "laptop")):
        with pytest.raises(PipelineError, match="run config"):
            localize_events.build(config)
    found = {f["name"]: f for f in sl.packaged_pipelines()}
    assert found[localize_events.NAME]["inputs"] == {"video": "Video"}


@pytest.mark.logic
@pytest.mark.parametrize("pipeline", [localize_events, sweep_events])
def test_the_pipeline_plans_on_a_gpu_node_with_windows_and_crop_on_pyav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline: ModuleType
) -> None:
    """With no preference in the profile, the localization is on cuda, and windows and crop on what reads a video."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    video = synth_video(scratch_directory() / "plan.avi", frames=50)
    asked = {"instruction": "List the events.", "labels": {"red": "a red square"}}
    built = pipeline.build(sl.RunConfig(settings={"pipelines": {pipeline.NAME: asked}}))
    outer = sl.Pipeline("localized_records")
    found = outer.add(built, video=outer.map(outer.input("video", "list[Video]")))
    outer.output(segments=found.out.segments)
    execution = ExecutionProfile.load("laptop", {"devices": ["cuda", "cpu"]})
    dataset = sl.Dataset.from_records([{"id": "r0", "inputs": {"video": str(video.source)}}])
    placed = sl.plan(outer, dataset, execution=execution, hardware=GPU_HOST)
    stacks = {n.rsplit("/", 1)[-1]: p for n, p in placed.placement.nodes.items()}
    assert stacks["clips"].backend.endswith("pyav") and stacks["windows"].backend.endswith("pyav")
    assert stacks["localize_events"].device == "cuda"


@pytest.mark.logic
def test_a_video_with_no_audio_stream_is_localized_from_its_frames_alone() -> None:
    """Demux gives `Absent` (`no-audio`), mixing and resampling pass it on, and the task sends the video alone.

    The stub workers of the pipeline's own nodes, in its order: the window the engine is asked has no audio and the
    request no `use_audio_in_video`; the item's validation note counts the absence. The synthetic video is 25 fps, which
    5 fps divides.
    """
    config = _config(fps="5")
    graph = localize_events.build(config).graph()
    nodes = _nodes(config)
    video = synth_video(scratch_directory() / "silent-30.avi", frames=30)
    audio = demuxed_silent(video, nodes["demux"].params)["audio"]
    assert audio["format"].startswith("absent@") and audio["cause"] == "no-audio"
    assert reached(graph) == {"mono.series": "propagate", "rate.series": "propagate", "localize_events.audio": "accept"}
    asked: list[localize_worker.Window] = []

    class Recording(localize_worker.StubEngine):
        def answer(self, window: localize_worker.Window) -> str:
            asked.append(window)
            return super().answer(window)

    state = localize_worker.load({"stub": True, "device": "cpu"})
    params = {**nodes["localize_events"].params, "backend_params": {"settings": VllmParams().settings.model_dump()}}
    state.engine, state.settings = Recording(), params["backend_params"]["settings"]
    [result] = localize_worker.handle(
        state, [{"id": "a", "inputs": {"video": wire_form(video), "audio": audio}}], params
    )
    assert "outputs" in result, result.get("error")
    assert asked and all(w.audio is None for w in asked)
    assert result["notes"][0]["counts"][localize_worker.AUDIO_ABSENT] == 1


@pytest.mark.logic
@pytest.mark.parametrize(("fps", "failed"), [("5", []), ("25", [(0, NS_PER_S), (NS_PER_S, 2 * NS_PER_S)])])
def test_a_silent_video_runs_through_the_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fps: str, failed: list[tuple[int, int]]
) -> None:
    """The model's step takes the missing sound in a pool worker's own process, and its answers come back joined.

    At 25 pictures a second the stub engine refuses every window as too long, and `failed` holds them.
    """
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    built = localize_events.build(_config(length_s=1.0, hop_s=1.0, fps=fps))
    found = run_silent(built, ("segments", "failed"), tmp_path, canned_events_fixture.__name__, CANNED)
    segments, missing = found["segments"], found["failed"]
    assert isinstance(missing, Intervals)
    assert list(zip(missing.start_ns.tolist(), missing.end_ns.tolist(), strict=True)) == failed
    assert missing.label.tolist() == ["content:too-long"] * len(failed)
    assert isinstance(segments, Absent) if failed else isinstance(segments, Intervals) and segments.start_ns.size > 0


def _windowed(pipeline: sl.Pipeline, video: Any) -> dict[str, Any]:  # noqa: ANN401 - a port of `pipeline`
    """Add to `pipeline` a task on each window of `video` beside its whole audio, and return the answers per video."""
    sound = pipeline.add(sl.multimodal.Demux(), video=video)
    windows = pipeline.add(sl.signal.Windows(length_s=1.0, hop_s=0.5), series=video)
    clips = pipeline.add(sl.signal.Crop(), series=video, spans=windows.out.windows)
    task = sl.video.LocalizeEvents(**cast("Any", GIVEN), fps="5")
    found = pipeline.add(task, video=pipeline.map(clips.out.clips), audio=sound.out.audio)
    placed = pipeline.add(sl.signal.Place(), elements=pipeline.gather(found.out.segments), spans=clips.out.extents)
    return {"placed": placed.out.placed}


@pytest.mark.logic
def test_the_windows_of_several_videos_are_gathered_in_one_graph_as_in_an_inner_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two videos of three and five windows; the second form takes every result of the first from the store."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    flat, inner, nested = sl.Pipeline("flat"), sl.Pipeline("one_video"), sl.Pipeline("nested")
    flat.output(**_windowed(flat, flat.map(flat.input("video", "list[Video]"))))
    inner.output(**_windowed(inner, inner.input("video", "Video")))
    added = nested.add(inner, video=nested.map(nested.input("video", "list[Video]")))
    nested.output(placed=added.out.placed)
    seconds = {"a": 2, "b": 3}
    records = sl.Dataset.from_records(
        [
            {"id": r, "inputs": {"video": str(synth_video(tmp_path / f"{r}.avi", frames=s * AVI_FPS).source)}}
            for r, s in seconds.items()
        ]
    )
    with canned_steps(inner, tmp_path, canned_events_fixture.__name__, CANNED):
        for form in (flat, nested):
            run = sl.plan(form, records).run()
            assert run.wait(60).done
            assert not run.results().failures
            placed = cast("dict[str, Intervals]", run.results().outputs("placed"))
            assert {r: found.start_ns.size for r, found in placed.items()} == {"a": 3, "b": 5}
    assert {e.kind for e in run.events() if e.output is not None} == {"cache_hit"}


@pytest.mark.logic
def test_a_window_whose_answer_could_not_be_read_is_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A run, and its resume from what is stored, warns once with the number of such windows and the call for them."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    built = localize_events.build(_config(length_s=1.0, hop_s=1.0, fps="5"))
    worker = canned_unread_fixture.__name__
    with silent_recording(built, ("segments", "failed"), tmp_path, worker, CANNED) as (pipeline, records):
        first = sl.run(pipeline, records)
        assert first.run is not None
        again = sl.resume(first.run)
    said = [r.getMessage() for r in caplog.records if "could not be read" in r.getMessage()]
    assert len(said) == 2 and all("1 window had" in s and "unread_windows(results)" in s for s in said)
    for results in (first, again):
        assert not results.failures
        [window] = localize_events.unread_windows(results)
        assert results.run is not None
        [step] = [n.id for n in results.run.plan.graph.nodes if n.task == "video.localize_events"]
        assert window == localize_events.UnreadWindow(step, "a", NS_PER_S, 2 * NS_PER_S, answers=1)
        [note] = results.reply_notes
        assert (note.record, note.step, note.task) == ("a", step, "video.localize_events")
        assert (note.changed, note.not_described) == ({"unparsed": 1}, 0)
        assert (
            "video.localize_events: part of a model's reply was left out or changed (unparsed 1) for 1 record"
            in repr(results)
        )
    assert again.run is not None
    events = again.run.events()
    latest = max(e.ordinal for e in events)
    assert {e.kind for e in events if e.ordinal == latest and e.output is not None} == {"cache_hit"}


@pytest.mark.logic
def test_a_run_whose_answers_were_all_read_says_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No warning, and no window."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    built = localize_events.build(_config(length_s=1.0, hop_s=1.0, fps="5"))
    worker = canned_events_fixture.__name__
    with silent_recording(built, ("segments", "failed"), tmp_path, worker, CANNED) as (pipeline, records):
        results = sl.run(pipeline, records)
    assert not results.failures and localize_events.unread_windows(results) == []
    assert results.reply_notes == []
    assert not any("could not be read" in r.getMessage() for r in caplog.records)


@pytest.mark.logic
def test_each_step_is_known_to_be_given_what_its_edges_carry() -> None:
    """A clip is a video, one at a time from a list of them, and the answers of all clips come as one list."""
    built = localize_events.build(_config())
    given = given_types(leaf_graph(built.graph()), built.registry)
    assert given["windows"] == {"series": "Video"} and given["clips"]["series"] == "Video"
    assert given["localize_events"]["video"] == "Video" and given["segments"]["elements"] == "list[Intervals]"
