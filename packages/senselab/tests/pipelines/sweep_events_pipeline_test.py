"""The `sweep_events` pipeline: its graph and settings, and a run in which one window fails."""

from pathlib import Path
from typing import Any

import canned_sweep_fixture
import pytest
from canned_events_fixture import STEPS
from senselab._api.packaged import CATALOGUE
from senselab.pipelines import sweep_events
from senselab.video.tasks.localize_events import glimmer
from senselab.video.tasks.localize_events.glimmer_backend import GlimmerParams
from senselab_core.kernel.graph import TaskNode
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.layers import LoadedProfile, load_profile
from silent_run_fixture import run_silent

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
    asks = {"name": "glimmer", "stack": "vllm", "models": (glimmer.MUSE_GLIMMER,), "params": GlimmerParams}
    canned = {**STEPS, "video.localize_events": {**asks, "precision": {"cpu": "float32"}, "reads_clips": True}}
    built, ports = sweep_events.build(_config(length_s=1.0)), ("segments", "unjoined", "failed")
    found = run_silent(built, ports, tmp_path, canned_sweep_fixture.__name__, canned)
    joined, unjoined, failed = (found[port] for port in ports)
    assert isinstance(joined, Intervals) and isinstance(unjoined, Intervals) and isinstance(failed, Intervals)
    assert joined.start_ns.tolist() == unjoined.start_ns.tolist() == [NS]
    assert (failed.start_ns.tolist(), failed.end_ns.tolist()) == ([0], [NS])
    assert failed.label.tolist() == ["content:invalid-reply"]
