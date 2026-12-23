"""The `localize_events` pipeline: its graph, the run-config settings it reads, and its plan on a GPU node."""

from pathlib import Path
from typing import Any

import pytest
from senselab.pipelines import localize_events
from senselab.video.tasks.localize_events.api import packaged_settings
from senselab_core.kernel.graph import TaskNode
from senselab_core.kernel.pipeline import PipelineError
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.layers import LoadedProfile, load_profile
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.synth_video import scratch_directory, synth_video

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
PYAV = {"signal.windows": ["pyav"], "signal.crop": ["pyav"]}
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
        ("demux.audio", "localize_events.audio", "plain"),
        ("localize_events.segments", "merge_windows.segments", "gather"),
        ("clips.extents", "merge_windows.windows", "plain"),
        ("localize_events.points", "place.elements", "gather"),
    } <= edges
    assert not any(e.target.endswith(".series") and e.source == "demux.audio" for e in graph.edges)
    assert (dict(graph.inputs), set(graph.outputs)) == ({"video": "Video"}, {"segments", "points"})


@pytest.mark.logic
def test_the_settings_are_the_run_configs_over_the_packaged_window_and_gap() -> None:
    """The window, hop and gap default to the packaged settings; a run config's values take their place."""
    packaged = packaged_settings()
    nodes = _nodes(_config())
    assert (nodes["windows"].params["length_s"], nodes["windows"].params["hop_s"]) == (
        packaged.window.length_s,
        packaged.window.hop_s,
    )
    assert nodes["merge_windows"].params["gap_s"] == packaged.gap_s
    assert nodes["standardize"].params["profile"] == "transient"
    given = _nodes(_config(length_s=10.0, hop_s=5.0, gap_s=0.5, fps="5/2", point_labels=["red square"]))
    assert (given["windows"].params["length_s"], given["merge_windows"].params["gap_s"]) == (10.0, 0.5)
    assert given["localize_events"].params["fps"] == "5/2"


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
def test_the_pipeline_plans_on_a_gpu_node_with_windows_and_crop_on_pyav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over records of videos, the pipeline places: the localization on cuda, windows and crop on `pyav`."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    video = synth_video(scratch_directory() / "plan.avi", frames=50)
    outer = sl.Pipeline("localized_records")
    found = outer.add(localize_events.build(_config()), video=outer.map(outer.input("video", "list[Video]")))
    outer.output(segments=found.out.segments)
    execution = ExecutionProfile.load("laptop", {"devices": ["cuda", "cpu"], "stack_preferences": PYAV})
    dataset = sl.Dataset.from_records([{"id": "r0", "inputs": {"video": str(video.source)}}])
    placed = sl.plan(outer, dataset, execution=execution, hardware=GPU_HOST)
    stacks = {n.rsplit("/", 1)[-1]: p for n, p in placed.placement.nodes.items()}
    assert stacks["clips"].backend.endswith("pyav") and stacks["windows"].backend.endswith("pyav")
    assert stacks["localize_events"].device == "cuda"
