"""A setting of a packaged pipeline, given in the run config of the session or to `build`, is the one that runs."""

import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from senselab._api import facade
from senselab.pipelines import localize_events, speech_pii, sweep_events, voice_activity
from senselab_core.kernel.graph import TaskNode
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


@pytest.fixture(autouse=True)
def nothing_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start with no settings read by a pipeline."""
    monkeypatch.setattr(facade, "_READ", set())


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
    with pytest.raises(TypeError, match="RunConfig"):
        sl.use(config=load_profile("run", "default"))  # type: ignore[arg-type]


GPU = GpuInfo(name="a100", memory_bytes=80 * 10**9, driver="570.0", compute_capability="8.0")
HOST = HardwareInfo(cpu_count=64, memory_bytes=10**12, gpus=(GPU,), apple_silicon=False, platform="linux-x86_64")


def _planned(target: Pipeline, folder: Path, **given: Any) -> None:  # noqa: ANN401
    (folder / "a.mp4").write_bytes(b"")
    dataset = sl.Dataset.from_records([{"id": "a", "inputs": {"video": str(folder / "a.mp4")}}])
    sl.plan(target, dataset, store=folder / "store", hardware=HOST, **given)


@pytest.mark.logic
def test_settings_that_no_build_took_are_refused_or_named(tmp_path: Path) -> None:
    """Settings that come after `build` are refused, also in an outer pipeline; a wrong name gets a warning."""
    built = speech_pii.build()
    late = _run_config("speech_pii", pad_s=1.0)
    outer = sl.Pipeline("over_files")
    found = outer.add(built, video=outer.map(outer.input("video", "list[Video]")))
    outer.output(audio=found.out.audio)
    for target in (built, outer):
        with pytest.raises(PipelineError, match=r"pipelines\.speech_pii .*build\(\) after sl.use"):
            _planned(target, tmp_path, config=late)
    with sl.use(config=_run_config("speech_pi", pad_s=1.0)), pytest.warns(UserWarning, match=r"pipelines\.speech_pi "):
        _planned(speech_pii.build(), tmp_path)
    with sl.use(config=late), warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        _planned(speech_pii.build(), tmp_path)
    assert not [w for w in heard if "pipelines." in str(w.message)]
