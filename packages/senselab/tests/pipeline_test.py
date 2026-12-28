"""Function pipelines: `@sl.pipeline`, `each`, `gather`, `route`, and `sl.run` and `sl.plan` over them."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from api_test import _this_interpreter
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY, Env, Registry
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.execution import warm
from senselab_core.runtime.execution.results import Output, ResultSet
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

HOST = {"env": Env.host(), "worker": "canned_diarize_fixture", "worker_sources": {}, "devices": ("cpu",)}
HOST |= {"precision": {"cpu": "float32"}}
LAPTOP = {"devices": ["cpu"]}

pytestmark = pytest.mark.logic


@pytest.fixture
def stand_in(tmp_path: Path) -> Iterator[None]:
    """Run `audio.diarize` on the stub of its default model, with a store of its own."""
    registry = Registry()
    for task in REGISTRY.tasks():
        registry.add_task(task)
        for backend in REGISTRY.backends(task.name):
            stood = task.name == "audio.diarize"
            registry.add_backend(type(backend)(**{**dict(backend), **HOST}) if stood else backend)
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    try:
        with sl.use(execution=ExecutionProfile.load("laptop", LAPTOP), store=tmp_path / "store"):
            yield
    finally:
        warm.close_default_sessions()
        use_packaged(previous)


def _write(path: Path, channels: int, rate: int, seconds: int = 2) -> Path:
    times = numpy.arange(rate * seconds) / rate
    data = numpy.stack([0.3 * numpy.sin(2 * numpy.pi * (200 + 70 * c) * times) for c in range(channels)], axis=1)
    path.parent.mkdir(exist_ok=True)
    soundfile.write(path, data.astype(numpy.float32), rate, subtype="FLOAT")
    return path


@sl.pipeline
def spoken(audio: Audio, *, model: str | None = None) -> Any:  # noqa: ANN401
    """Where a recording holds a voice."""
    mono = sl.signal.Channels(op="mean").named("mono")(series=audio)
    rate = sl.signal.Resample(target_rate=16000).named("rate")(series=mono.channels)
    turns = sl.audio.Diarize(model).named("diarize")(audio=rate.series)
    return {"turns": turns.turns}


@pytest.mark.usefixtures("stand_in")
def test_a_pipeline_runs_on_one_file_like_a_tool(tmp_path: Path) -> None:
    """A call on a file gives a `Result`, its named output opened by name."""
    path = _write(tmp_path / "talk.wav", 2, 44_100)
    result = spoken(path)
    assert result.turns == result.outputs["turns"]
    assert result.turns


def test_a_missing_input_is_refused() -> None:
    """Calling a pipeline without its input names the inputs it takes."""
    from senselab._api.call import ApiError

    with pytest.raises(ApiError, match="give the inputs \\['audio'\\]"):
        spoken()


@pytest.mark.usefixtures("stand_in")
def test_set_gives_the_same_pipeline_with_other_settings() -> None:
    """`set` changes a setting without changing the pipeline it was called on."""
    from senselab._api.call import ApiError

    assert spoken.defaults == {"model": None}
    assert spoken.set(model="org/name").defaults == {"model": "org/name"}
    assert spoken.defaults == {"model": None}
    with pytest.raises(ApiError, match="has no setting"):
        spoken.set(unknown="x")


@pytest.mark.usefixtures("stand_in")
def test_a_pipeline_plans_and_runs_over_a_dataset(tmp_path: Path) -> None:
    """`sl.plan` and `sl.run` take a pipeline; the second run computes nothing."""
    _write(tmp_path / "r" / "a.wav", 1, 16_000)
    _write(tmp_path / "r" / "b.wav", 2, 44_100, 3)
    data = sl.Dataset.files(tmp_path / "r")
    planned = sl.plan(spoken, data)
    assert planned.hash
    first = sl.run(spoken, data)
    assert not first.failures
    assert [r.id for r, _ in first] == ["a.wav", "b.wav"]
    second = sl.run(spoken, data)
    assert second.run is not None
    assert not [e for e in second.run.events(own=True) if e.kind == "finished"]


@pytest.mark.usefixtures("stand_in")
def test_equal_checksums_called_alone_nested_and_over_a_dataset(tmp_path: Path) -> None:
    """A pipeline's step has the checksum it has alone, nested, and over a dataset."""
    _write(tmp_path / "r" / "a.wav", 2, 44_100)
    data = sl.Dataset.files(tmp_path / "r")

    @sl.pipeline
    def outer(audio: Audio) -> Any:  # noqa: ANN401
        found = spoken(audio=audio)
        return {"turns": found.turns}

    alone = spoken(tmp_path / "r" / "a.wav")
    over = sl.run(spoken, data)
    nested = sl.run(outer, data)
    assert over.run is not None and nested.run is not None

    def keys(results: ResultSet) -> dict[str, str]:
        assert results.run is not None
        return {e.job.node: str(e.key) for e in results.run.events(own=True) if e.job and e.key}

    assert (
        alone.checksum
        == [
            e.key
            for e in over.run.events()
            if e.job and e.job.node == "diarize" and e.kind in ("finished", "cache_hit")
        ][-1]
    )
    assert keys(nested)["spoken__diarize"] == keys(over)["diarize"]


@sl.pipeline
def prepared(audio: Audio) -> Any:  # noqa: ANN401
    """One channel at the rate a model takes."""
    mono = sl.signal.Channels(op="mean").named("mono")(series=audio)
    return {"series": sl.signal.Resample(target_rate=16000).named("rate")(series=mono.channels).series}


@sl.pipeline
def who(audio: Audio) -> Any:  # noqa: ANN401
    """Who speaks when, from sound of any form: a pipeline that holds one."""
    return {"turns": sl.audio.Diarize().named("turns")(audio=prepared(audio=audio).series).turns}


@sl.pipeline
def held(audio: Audio) -> Any:  # noqa: ANN401
    """Where a voice is: a pipeline that holds one that holds one."""
    return {"voice": sl.signal.Spans(op="union", label="voice").named("union")(spans=[who(audio=audio).turns]).spans}


@pytest.mark.usefixtures("stand_in")
def test_pipelines_nest_three_levels_and_reuse_what_the_inner_ones_gave(tmp_path: Path) -> None:
    """The innermost called alone, then the middle, then the outer: each computes only the steps it adds."""
    _write(tmp_path / "r" / "a.wav", 2, 44_100)
    data = sl.Dataset.files(tmp_path / "r")

    def finished(results: ResultSet) -> dict[str, str]:
        assert results.run is not None and not results.failures
        return {
            e.job.node: e.kind for e in results.run.events(own=True) if e.job and e.kind in ("finished", "cache_hit")
        }

    alone, middle, outer = (finished(sl.run(p, data)) for p in (prepared, who, held))
    assert alone == {"mono": "finished", "rate": "finished"}
    assert middle == {"prepared__mono": "cache_hit", "prepared__rate": "cache_hit", "turns": "finished"}
    assert outer == {
        "who__prepared__mono": "cache_hit",
        "who__prepared__rate": "cache_hit",
        "who__turns": "cache_hit",
        "union": "finished",
    }


@sl.pipeline
def pieces(audio: Audio) -> Any:  # noqa: ANN401
    """Cut out each turn, scale it, and put the pieces' envelopes back on the recording's clock."""
    turns = sl.audio.Diarize().named("turns")(audio=audio)
    cut = sl.signal.Crop().named("cut")(series=audio, spans=turns.turns)
    heard = sl.audio.Diarize().named("heard")(audio=sl.each(cut.clips))
    return {"placed": sl.signal.Place().named("place")(elements=sl.gather(heard.turns), spans=turns.turns).placed}


@pytest.mark.usefixtures("stand_in")
def test_each_and_gather_run_over_a_dataset(tmp_path: Path) -> None:
    """One job per piece of each recording, gathered in order."""
    _write(tmp_path / "r" / "a.wav", 1, 16_000, 2)
    _write(tmp_path / "r" / "b.wav", 1, 16_000, 3)
    results = sl.run(pieces, sl.Dataset.files(tmp_path / "r"))
    assert not results.failures
    assert all(isinstance(o, Output) for _, o in results)


@sl.pipeline
def each_clip(audio: Audio) -> Any:  # noqa: ANN401
    """Who speaks in each clip of a turn: a pipeline that holds one, run on each item of a list."""
    rate = prepared(audio=audio)
    turns = sl.audio.Diarize().named("turns")(audio=rate.series)
    cut = sl.signal.Crop().named("cut")(series=rate.series, spans=turns.turns)
    heard = who(audio=sl.each(cut.clips))
    return {"placed": sl.signal.Place().named("place")(elements=sl.gather(heard.turns), spans=turns.turns).placed}


@pytest.mark.xfail(
    strict=True,
    reason="a multi-step pipeline on each item of a list, gathered over many records, is fixed in another branch",
)
@pytest.mark.usefixtures("stand_in")
def test_a_pipeline_runs_on_each_item_of_a_list(tmp_path: Path) -> None:
    """Each step of the inner pipeline runs once for each clip."""
    _write(tmp_path / "r" / "a.wav", 2, 44_100)
    results = sl.run(each_clip, sl.Dataset.files(tmp_path / "r"))
    assert not results.failures
    assert results.run is not None
    clips = {e.job.element for e in results.run.events() if e.job and e.job.node == "who__turns"}
    assert len(clips) > 1
    assert {e.job.element for e in results.run.events() if e.job and e.job.node == "who__prepared__mono"} == clips


@sl.pipeline
def fragile(audio: Audio) -> Any:  # noqa: ANN401
    """Diarize with no step before it, so a recording in another form fails."""
    return {"turns": sl.audio.Diarize().named("diarize")(audio=audio).turns}


@pytest.mark.usefixtures("stand_in")
def test_a_recording_that_fails_fails_alone(tmp_path: Path) -> None:
    """A failing single call names the step before the tool's error."""
    from senselab._api.call import ApiError

    with pytest.raises(ApiError, match=r"^diarize: .*Before it, use signal\.channels"):
        fragile(_write(tmp_path / "b.wav", 2, 16_000))


@pytest.mark.usefixtures("stand_in")
def test_an_absent_recording_is_refused_before_the_run(tmp_path: Path) -> None:
    """An input that takes no absent value refuses one by name."""
    from senselab_core.runtime.call import InputMismatch

    gone = Absent(cause_class="content", cause="not-applicable")
    data = sl.Dataset.from_mapping({"a": {"audio": _write(tmp_path / "a.wav", 1, 16_000)}, "b": {"audio": gone}})
    with pytest.raises(InputMismatch, match="record 'b': input 'audio' got an absent value"):
        sl.run(spoken, data)


@pytest.mark.usefixtures("stand_in")
def test_a_tool_on_a_plain_value_inside_is_a_step_not_a_run() -> None:
    """A tool call inside a pipeline adds a step even when given a plain value; the same line outside runs."""
    from senselab._api.call import ApiError
    from senselab_core.runtime.execution.pipelines import Pipeline as CorePipeline

    def constant(audio: Audio) -> Any:  # noqa: ANN401
        return {"turns": sl.audio.Diarize()(audio="missing.wav").turns}

    constructed = CorePipeline(constant).construct()
    assert len(constructed.workflow.nodes) == 2  # the records node and the step
    with pytest.raises(ApiError):
        sl.audio.Diarize()(audio="missing.wav")


@pytest.mark.usefixtures("stand_in")
def test_python_on_a_step_output_is_refused_while_the_pipeline_is_written() -> None:
    """`bool` on a step's output says to use `route` or `each`."""

    @sl.pipeline
    def wrong(audio: Audio) -> Any:  # noqa: ANN401
        turns = sl.audio.Diarize()(audio=audio)
        if turns.turns:
            return {"turns": turns.turns}
        return {"turns": turns.turns}

    from senselab._api.call import ApiError

    with pytest.raises(ApiError, match="has no value while a pipeline is written; use route"):
        sl.plan(wrong, sl.Dataset.from_mapping({"a": {"audio": Path("a.wav")}}))


@pytest.mark.usefixtures("stand_in")
def test_a_pipeline_returning_no_mapping_is_refused() -> None:
    """A pipeline always returns `{...}`."""

    @sl.pipeline
    def wrong(audio: Audio) -> Any:  # noqa: ANN401
        return sl.audio.Diarize()(audio=audio).turns

    from senselab._api.call import ApiError

    with pytest.raises(ApiError, match="must return a mapping of outputs"):
        sl.plan(wrong, sl.Dataset.from_mapping({"a": {"audio": Path("a.wav")}}))


@pytest.mark.usefixtures("stand_in")
def test_an_output_named_for_a_result_field_is_refused() -> None:
    """An output name that `Result` already uses is refused."""

    @sl.pipeline
    def wrong(audio: Audio) -> Any:  # noqa: ANN401
        return {"outputs": sl.audio.Diarize()(audio=audio).turns}

    from senselab._api.call import ApiError

    with pytest.raises(ApiError, match="an output 'outputs', which `Result` already uses"):
        sl.plan(wrong, sl.Dataset.from_mapping({"a": {"audio": Path("a.wav")}}))
