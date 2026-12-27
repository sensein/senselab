"""The `sweep_events` pipeline: its graph and settings, and a run in which one window fails."""

from pathlib import Path
from typing import Any, cast

import canned_sweep_fixture
import pytest
from api_test import _this_interpreter
from senselab._api.packaged import CATALOGUE
from senselab.pipelines import sweep_events
from senselab.video.tasks.localize_events import glimmer
from senselab.video.tasks.localize_events.glimmer_backend import GlimmerParams
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Env, Registry
from senselab_core.kernel.graph import TaskNode
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.execution.results import Output
from senselab_core.runtime.layers import LoadedProfile, load_profile
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.synth_video import AVI_FPS, synth_video
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

NS = 1_000_000_000
GIVEN = {"instruction": "List them.", "labels": {"square": "a red square is on the screen"}}


def _config(**settings: Any) -> LoadedProfile:  # noqa: ANN401
    return load_profile("run", "default", overrides={"pipelines": {sweep_events.NAME: {**GIVEN, **settings}}})


def _nodes(config: LoadedProfile) -> dict[str, TaskNode]:
    return {n.id: n for n in sweep_events.build(config).graph().nodes if isinstance(n, TaskNode)}


@pytest.mark.logic
def test_the_defaults_are_the_trials_and_a_run_config_replaces_each() -> None:
    """14 s windows that tile, 4 pictures a second, nothing joined across a gap; Muse Glimmer at its pin."""
    nodes = _nodes(_config())
    windows, asked = nodes["windows"].params, nodes["localize_events"]
    assert (windows["length_s"], windows["hop_s"], windows["tail"]) == (14.0, None, "pin")
    assert (asked.params["fps"], nodes["segments"].params["gap_s"]) == ("4", 0.0)
    assert str(asked.model) == f"{glimmer.MUSE_GLIMMER}@{CATALOGUE.entry(glimmer.MUSE_GLIMMER).revision}"
    given = {"glimmer": {"request": {"long_side_px": 480}}}
    changed = _nodes(_config(length_s=7.0, hop_s=5.0, fps=2, gap_s=1.0, backend_params=given))
    assert (changed["windows"].params["length_s"], changed["windows"].params["hop_s"]) == (7.0, 5.0)
    asked = changed["localize_events"]
    assert (asked.params["fps"], changed["segments"].params["gap_s"]) == ("2", 1.0)
    assert asked.backend_params["glimmer"]["request"]["long_side_px"] == 480


@pytest.mark.logic
def test_a_failed_window_is_seen_beside_the_joined_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first of two windows fails: `failed` holds it with its cause, `segments` the other window's events."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    registry = Registry()
    cuts = {"input_types": {"series": "Video"}, "reads_clips": True}
    asks = {"models": (glimmer.MUSE_GLIMMER,), "params": GlimmerParams, "precision": {"cpu": "float32"}}
    canned: dict[str, dict[str, Any]] = {
        "multimodal.demux": {}, "signal.windows": cuts, "signal.crop": cuts,
        "video.localize_events": {**asks, "reads_clips": True},
    }  # fmt: skip
    for task, fields in canned.items():
        registry.add_task(REGISTRY.spec(task))
        registry.add_backend(
            BackendSpec(
                task=task,
                name="glimmer",
                version="1",
                stack="vllm",
                env=Env.host(),
                devices=("cpu",),
                batch_invariant=True,
                worker=canned_sweep_fixture.__name__,
                load_stub={},
                **fields,
            )  # fmt: skip
        )
    for task in ("signal.merge_windows", "signal.place"):
        registry.add_task(REGISTRY.spec(task))
        for backend in REGISTRY.backends(task):
            registry.add_backend(backend)
    video = synth_video(tmp_path / "recording.avi", frames=2 * AVI_FPS)
    pipeline = sl.Pipeline("swept")
    built = sweep_events.build(_config(length_s=1.0))
    found = pipeline.add(built, video=pipeline.map(pipeline.input("video", "list[Video]")))
    pipeline.output(**{port: getattr(found.out, port) for port in ("segments", "unjoined", "failed")})
    records = sl.Dataset.from_records([{"id": "a", "inputs": {"video": str(video.source)}}])
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    try:
        with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path / "store"):
            ran = sl.plan(pipeline, records).run()
            assert ran.wait(60).done
            results = ran.results()
    finally:
        use_packaged(previous)
    assert not results.failures, results.failures
    [(_, output)] = results
    assert isinstance(output, Output)
    joined, unjoined, failed = (
        from_wire_form(cast(dict[str, Any], output.outputs[p])) for p in ("segments", "unjoined", "failed")
    )
    assert isinstance(joined, Intervals) and isinstance(unjoined, Intervals) and isinstance(failed, Intervals)
    assert joined.start_ns.tolist() == unjoined.start_ns.tolist() == [NS]
    assert (failed.start_ns.tolist(), failed.end_ns.tolist()) == ([0], [NS])
    assert failed.label.tolist() == ["content:invalid-reply"]
