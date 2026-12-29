"""A setting of a packaged pipeline, given in the run config of the session or to `build`, is the one that runs."""

import re
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile
from senselab.pipelines import localize_events, speech_pii, sweep_events, voice_activity
from senselab.pipelines.draft.speech_pii import speech_pii as speech_pii_function
from senselab_core.kernel.graph import TaskNode
from senselab_core.kernel.graph_form import read_graph
from senselab_core.kernel.media import Video
from senselab_core.kernel.pipeline import Pipeline, PipelineError
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.layers import load_profile

import senselab as sl

EVENTS = {"instruction": "List the events.", "labels": {"red": "a red square"}}


def _run_config(name: str, **given: Any) -> sl.RunConfig:  # noqa: ANN401
    return sl.RunConfig(settings={"pipelines": {name: given}})


def _params(pipeline: Pipeline, node: str) -> Mapping[str, Any]:
    [found] = [n for n in pipeline.graph().nodes if n.id == node and isinstance(n, TaskNode)]
    return found.params


@pytest.mark.logic
@pytest.mark.parametrize(
    ("build", "name", "given", "node", "params"),
    [
        (speech_pii.build, "speech_pii", {"pad_s": 1.0}, "redact", {"pad_s": 1.0, "expand_to_neighbors": True}),
        (localize_events.build, "localize_events", {**EVENTS, "gap_s": 3.0}, "segments", {"gap_s": 3.0}),
        (sweep_events.build, "sweep_events", {**EVENTS, "gap_s": 3.0}, "segments", {"gap_s": 3.0}),
    ],
    ids=["speech_pii", "localize_events", "sweep_events"],
)
def test_build_takes_the_settings_of_the_session_or_of_the_config_it_is_given(
    build: Callable[..., Pipeline], name: str, given: dict[str, Any], node: str, params: dict[str, Any]
) -> None:
    """The step has the value from `sl.use` and from `build(config)`; the config given to `build` goes first."""
    config = _run_config(name, **given)
    assert params.items() <= dict(_params(build(config), node)).items()
    with sl.use(config=config):
        assert params.items() <= dict(_params(build(), node)).items()
    with sl.use(config=_run_config(name, **{**given, next(reversed(given)): 9.0})):
        assert params.items() <= dict(_params(build(config), node)).items()


@pytest.mark.logic
def test_voice_activity_takes_its_model_from_the_session() -> None:
    """The pipeline with one setting reads it as the others do."""
    other = f"pyannote/speaker-diarization-community-1@{'a' * 40}"
    with sl.use(config=_run_config("voice_activity", model=other)):
        [turns] = [n for n in voice_activity.build().graph().nodes if isinstance(n, TaskNode) and n.model]
    assert str(turns.model) == other


@pytest.mark.logic
def test_a_wrong_setting_of_the_session_is_refused() -> None:
    """An unknown key in the session's run config is refused by `build`, as in a config given to it."""
    with sl.use(config=_run_config("speech_pii", pad=1.0)), pytest.raises(PipelineError, match="unknown.*pad"):
        speech_pii.build()
    profile: Any = load_profile("run", "default")
    with pytest.raises(TypeError, match="RunConfig"):
        sl.use(config=profile)


@pytest.mark.logic
@pytest.mark.parametrize("pipelines", [{}, {"pipelines": {"speech_pii": {"pad_s": 1.0}}}], ids=["alone", "beside"])
def test_settings_outside_pipelines_are_refused(tmp_path: Path, pipelines: dict[str, Any]) -> None:
    """The name of a packaged pipeline at the top level would change nothing: `build` and the run name the form."""
    config = sl.RunConfig(settings={**pipelines, "speech_pii": {"pad_s": 1.0}})
    form = re.escape('{"pipelines": {"speech_pii": {...}}}')
    built = speech_pii.build()
    with pytest.raises(PipelineError, match=form):
        speech_pii.build(config)
    with pytest.raises(PipelineError, match=form):
        _planned(built, tmp_path, config=config)
    with sl.use(config=config), pytest.raises(PipelineError, match=form):
        _planned(built, tmp_path)


GPU = GpuInfo(name="a100", memory_bytes=80 * 10**9, driver="570.0", compute_capability="8.0")
HOST = HardwareInfo(cpu_count=64, memory_bytes=10**12, gpus=(GPU,), apple_silicon=False, platform="linux-x86_64")


@sl.pipeline
def around(video: Video, *, given: Any = None) -> Any:  # noqa: ANN401
    """The function `speech_pii`, with the settings `given`, inside another."""
    return {"audio": speech_pii_function(video, **(given or {})).audio}


def _planned(target: Any, folder: Path, **given: Any) -> list[TaskNode]:  # noqa: ANN401
    """Plan `target` over one video and return the task nodes of the plan."""
    video = folder / "a.mp4"
    video.write_bytes(b"")
    dataset = sl.Dataset.from_records([{"id": "a", "inputs": {"video": str(video)}}])
    made = sl.plan(target, dataset, store=folder / "store", hardware=HOST, **given)
    return [leaf.node for leaf in made.graph.nodes]


def _nested(built: Pipeline, node: str) -> Pipeline:
    outer = sl.Pipeline("over_files")
    found = outer.add(built, id=node, video=outer.map(outer.input("video", "list[Video]")))
    outer.output(audio=found.out.audio)
    return outer


SET = {"pad_s": 1.0}


@pytest.mark.logic
@pytest.mark.parametrize(
    "form", ["pipeline", "nested", "nested-graph", "function", "function-graph", "function-inside"]
)
@pytest.mark.parametrize(
    ("built", "ran", "accepted"),
    [
        (SET, SET, True),
        (SET, {**SET, "expand_to_neighbors": True}, True),
        ({}, SET, False),
        ({"pad_s": 1.2}, {"pad_s": 1.3}, False),
        (SET, {}, False),
        ({}, None, True),
        (SET, None, True),
    ],
    ids=["same", "same-with-a-default", "built-without", "other-value", "run-with-the-defaults", "none", "only-built"],
)
def test_a_run_takes_a_pipeline_only_with_the_settings_of_its_run_config(
    tmp_path: Path, form: str, built: dict[str, Any], ran: dict[str, Any] | None, accepted: bool
) -> None:
    """Every form of the pipeline is compared by what it was built with, whatever else was built before."""
    speech_pii.build(_run_config("speech_pii", **(ran or {})))
    pipeline = speech_pii.build(_run_config("speech_pii", **built))
    target: Any = _nested(pipeline, "mask") if form.startswith("nested") else pipeline
    given = {} if ran is None else {"config": _run_config("speech_pii", **ran)}
    if form.startswith("function"):
        changed = speech_pii_function.with_params(**built)
        target = around.with_params(given=built) if form == "function-inside" else changed
        target = changed.write().graph if form == "function-graph" else target
    if form == "nested-graph":
        assert isinstance(target, Pipeline)
        target = target.graph()
    if accepted:
        [pad_s] = [n.params["pad_s"] for n in _planned(target, tmp_path, **given) if n.task == "audio.redact"]
        assert pad_s == built.get("pad_s", 0.3)
    else:
        with pytest.raises(PipelineError, match=r"speech_pii was built with other settings"):
            _planned(target, tmp_path, **given)


@pytest.mark.logic
def test_two_pipelines_that_disagree_are_refused_and_so_is_a_graph_of_unknown_settings(tmp_path: Path) -> None:
    """One of two agrees with the run config: refused. A graph read from JSON says nothing of its settings: refused."""
    outer = sl.Pipeline("twice")
    video = outer.map(outer.input("video", "list[Video]"))
    first = outer.add(speech_pii.build(_run_config("speech_pii", **SET)), id="a", video=video)
    outer.add(speech_pii.build(), id="b", video=video)
    outer.output(audio=first.out.audio)
    with pytest.raises(PipelineError, match="other settings"):
        _planned(outer, tmp_path, config=_run_config("speech_pii", **SET))
    read = read_graph(speech_pii.build().graph().model_dump_json())
    for target in (read, Pipeline.from_graph("read", read)):
        with pytest.raises(PipelineError, match="give the pipeline itself"):
            _planned(target, tmp_path, config=_run_config("speech_pii", **SET))


@pytest.mark.logic
def test_only_a_name_no_pipeline_has_gives_a_warning(tmp_path: Path) -> None:
    """Settings of another packaged pipeline may stay in the session; a wrong name is named."""
    with sl.use(config=_run_config("speech_pi", **SET)), pytest.warns(UserWarning, match="speech_pi of .*no pipeline"):
        _planned(speech_pii.build(), tmp_path)
    with sl.use(config=_run_config("voice_activity", model="a/b")), warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        _planned(speech_pii.build(), tmp_path)
    assert not [w for w in heard if "pipelines." in str(w.message)]


@pytest.mark.logic
def test_a_pipeline_of_ones_own_that_reads_no_settings_is_refused_them(tmp_path: Path) -> None:
    """Settings under the name of a pipeline that reads none would change nothing."""
    own = sl.Pipeline("own")
    sound = own.add(sl.multimodal.Demux(), video=own.input("video", "Video"))
    own.output(audio=sound.out.audio)
    with pytest.raises(PipelineError, match="own was built with other settings .* or reads none"):
        _planned(own, tmp_path, config=_run_config("own", **SET))


@pytest.mark.logic
def test_a_setting_of_none_is_the_default(tmp_path: Path) -> None:
    """A pipeline is accepted with the run config it was built with, also when that sets nothing."""
    empty = sl.RunConfig(settings={"pipelines": {"speech_pii": None}})
    assert _planned(speech_pii.build(empty), tmp_path, config=empty)
    config = _run_config("voice_activity", model=None)
    soundfile.write(tmp_path / "a.flac", np.zeros((16_000, 1), np.float32), 16_000)
    dataset = sl.Dataset.from_records([{"id": "a", "inputs": {"audio": str(tmp_path / "a.flac")}}])
    assert sl.plan(voice_activity.build(config), dataset, store=tmp_path / "store", hardware=HOST, config=config)


@pytest.mark.logic
def test_a_setting_that_is_no_data_is_refused() -> None:
    """A value that no run config file could hold is named."""
    with pytest.raises(PipelineError, match=r"localize_events.*instruction"):
        localize_events.build(_run_config("localize_events", **{**EVENTS, "instruction": Path("list.txt")}))
