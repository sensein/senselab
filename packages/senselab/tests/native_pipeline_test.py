"""TRIAL: tools as pydra task classes and pipelines as functions, against today's builder, planner and compiler."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import native_stand_in_fixture as stand_in_backend
import numpy
import pytest
import soundfile
from api_test import _this_interpreter
from pydantic import create_model
from senselab._api.packaged import CATALOGUE
from senselab.pipelines import speech_pii, voice_activity
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY, Env, Registry
from senselab_core.kernel.media import Video
from senselab_core.kernel.pipeline import Pipeline as TodayPipeline
from senselab_core.kernel.pipeline import PipelineError
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.call import InputMismatch, Packaged, RunConfig, bind_input, use_packaged
from senselab_core.runtime.execution import native, warm
from senselab_core.runtime.execution.native import each, gather
from senselab_core.runtime.execution.nodes import checksum_of
from senselab_core.runtime.execution.results import Output, ResultSet
from senselab_core.runtime.keys import graph_input_identity
from senselab_core.runtime.layers import load_profile
from senselab_core.runtime.planner import Plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.pools import served
from senselab_core.testing.synth_video import synth_video
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

HOST = {"env": Env.host(), "worker": "canned_diarize_fixture", "worker_sources": {}, "devices": ("cpu",)}
HOST |= {"precision": {"cpu": "float32"}}
LAPTOP = {"devices": ["cpu"]}

pytestmark = pytest.mark.contract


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


# --- the pipelines, written the new way ------------------------------------------------------------------------------


@native.Pipeline
def voices(audio: Audio, *, model: str | None = None) -> Any:  # noqa: ANN401
    """Where a recording holds a voice."""
    mono = native.add(sl.signal.Channels(op="mean"), id="mono", series=audio)
    rate = native.add(sl.signal.Resample(target_rate=16000), id="rate", series=mono.channels)
    turns = native.add(sl.audio.Diarize(model), audio=rate.series)
    return {"voice": native.add(sl.signal.Spans(op="union", label="voice"), spans=[turns.turns]).spans}


@native.Pipeline
def pii(video: Video, *, pad_s: float = 0.0, fill: str = "silence") -> Any:  # noqa: ANN401
    """The personally identifying speech of a video, masked."""
    given = speech_pii.settings(CONFIG)
    asr, asr_id = speech_pii._model(None, "asr_model")
    align, align_id = speech_pii._model(given["align_model"], "align_model")
    sound = native.add(sl.multimodal.Demux(), id="demux", video=video)
    mono = native.add(sl.signal.Channels(op="mean"), id="mono", series=sound.audio)
    rate = native.add(
        sl.signal.Resample(target_rate=speech_pii._rate(asr_id, align_id)), id="rate", series=mono.channels
    )
    heard = native.add(sl.audio.SpeechToText(asr, timestamps="segment"), id="asr", audio=rate.series)
    placed = native.add(sl.audio.Align(align), id="align", audio=rate.series, transcript=heard.transcript)
    found = native.add(sl.text.PiiSpans(), id="pii", text=placed.transcript)
    masked = native.add(
        sl.audio.Redact(pad_s=pad_s, fill=fill), id="redact",
        audio=sound.audio, spans=found.spans, transcript=placed.transcript,
    )  # fmt: skip
    return {
        "audio": masked.audio, "masked": masked.masked, "spans": found.spans, "transcript": placed.transcript,
    }  # fmt: skip


CONFIG = load_profile("run", "default", overrides={"pipelines": {"speech_pii": {"pad_s": 0.0, "fill": "silence"}}})


def _said(leaf: Any) -> tuple[Any, ...]:  # noqa: ANN401 - a LeafGraph
    nodes = sorted((n.id, n.node.model_copy(update={"id": "x"}).model_dump_json(), n.gates) for n in leaf.nodes)
    edges = sorted((e.source, e.target, e.kind, e.position or 0, e.route or "") for e in leaf.edges)
    return dict(leaf.inputs), nodes, edges, dict(leaf.outputs)


# --- the same graph, record and checksum -----------------------------------------------------------------------------


@pytest.mark.usefixtures("stand_in")
def test_the_workflow_holds_the_graph_todays_builder_makes(tmp_path: Path) -> None:
    """Every node, param, edge and output of both packaged pipelines is read off the workflow pydra constructed."""
    data = sl.Dataset.from_mapping({"a": {"audio": _write(tmp_path / "a.wav", 2, 44_100)}})
    today = sl.plan(voice_activity.build(), data).graph
    assert _said(voices.construct().leaf()) == _said(today)
    from senselab._api.facade import _over_records
    from senselab_core.kernel.graph import leaf_graph

    assert _said(pii.construct().leaf()) == _said(leaf_graph(_over_records(speech_pii.build(CONFIG))))


@pytest.mark.usefixtures("stand_in")
def test_a_tool_has_one_checksum_called_nested_and_over_a_dataset(tmp_path: Path) -> None:
    """Configured and given a value, a tool's pydra task has the checksum of today's call and of every run."""
    paths = {n: _write(tmp_path / "r" / f"{n}.wav", 1, 16_000, s) for n, s in (("a", 2), ("b", 3))}
    tool, execution = sl.audio.Diarize(), ExecutionProfile.load("laptop", LAPTOP)
    call = native.settled(tool, RunConfig(), execution)
    identity, value, _ = bind_input("audio", "Audio", paths["a"])
    by_value = checksum_of(native.tool_task(tool, call, audio=value))
    ref = graph_input_identity(identity, value, RunConfig().identity_policy)
    by_reference = checksum_of(native.tool_task(tool, call, audio=ref))
    called = tool(audio=paths["a"]).checksum
    mapped = tool.map(sl.Dataset.files(tmp_path / "r"))
    [over] = [o.entries["turns"].checksum for r, o in mapped if isinstance(o, Output) and r.id == "a.wav"]
    nested, _ = _native(voices, sl.Dataset.files(tmp_path / "r"))
    today = sl.run(voice_activity.build(), sl.Dataset.files(tmp_path / "r"))
    assert by_value == by_reference == called == over
    assert _keys(nested) == _keys(today)


def _keys(results: ResultSet) -> dict[Any, str]:
    assert results.run is not None
    return {(e.job.node, e.job.element): str(e.key) for e in results.run.events() if e.job and e.key}


def _native(pipeline: native.Pipeline, data: Any, **kwargs: Any) -> tuple[ResultSet, Plan]:  # noqa: ANN401
    placed = sl.plan(pipeline.construct().graph(), data, **kwargs)
    with native.driven_by(pipeline) as driven:
        run = placed.run(store=placed.store)
        run.wait()
    assert len(driven) == 1, "the run drove the workflow of the function"
    return run.results(), placed


def _outcomes(results: ResultSet) -> dict[str, Any]:
    def one(given: Any) -> Any:  # noqa: ANN401
        if not isinstance(given, Output):
            return type(given).__name__, getattr(given, "message", None), getattr(given, "kind", None)
        return {n: (e.checksum, given.identities[n]) for n, e in given.entries.items()}

    return {getattr(r, "id", str(r)): one(o) for r, o in results}


# --- running ----------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("stand_in")
def test_a_run_gives_what_todays_gives_and_reuses_it(tmp_path: Path) -> None:
    """Results, order, failures and their messages are equal, and the second run computes nothing."""
    _write(tmp_path / "r" / "a.wav", 1, 16_000)
    _write(tmp_path / "r" / "b.wav", 2, 44_100, 3)
    data = sl.Dataset.files(tmp_path / "r")
    first, _ = _native(voices, data)
    assert first.run is not None and not first.failures
    today = sl.run(voice_activity.build(), data)
    assert _outcomes(first) == _outcomes(today) and [r.id for r, _ in first] == [r.id for r, _ in today]
    assert today.run is not None and not [e for e in today.run.events(own=True) if e.kind == "finished"]
    assert first.table("voice") == today.table("voice")


@native.Pipeline
def fragile(audio: Audio) -> Any:  # noqa: ANN401
    """Diarize with no step before it, so a recording in another form fails."""
    return native.add(sl.audio.Diarize(), audio=audio).turns


def _fragile_today() -> TodayPipeline:
    built: TodayPipeline = sl.Pipeline("fragile")
    built.output(turns=built.add(sl.audio.Diarize(), audio=built.input("audio", "Audio")).out.turns)
    return built


@pytest.mark.usefixtures("stand_in")
def test_a_recording_that_fails_fails_alone_with_todays_words(tmp_path: Path) -> None:
    """The stereo file is refused by the tool, and the others have their results."""
    for n, c in (("a", 1), ("b", 2), ("c", 1)):
        _write(tmp_path / "r" / f"{n}.wav", c, 16_000, 2 + (n == "c"))
    data = sl.Dataset.files(tmp_path / "r")
    given, _ = _native(fragile, data)
    today = sl.run(_fragile_today(), data)
    assert _outcomes(given) == _outcomes(today)
    [(record, fault)] = given.failures
    assert getattr(record, "id", None) == "b.wav" and "Before it, use signal.channels" in fault.message


@pytest.fixture
def every_step(tmp_path: Path) -> Iterator[None]:
    """Run each step of `speech_pii` on a stand-in that gives a sample of each output, in a pool of this process."""
    registry = Registry()
    for task in REGISTRY.tasks():
        registry.add_task(task)
        for backend in REGISTRY.backends(task.name):
            params = create_model("Params", __base__=stand_in_backend.StandIn, task=(str, task.name))
            stood = {**HOST, "worker": stand_in_backend.__name__, "params": params, "server": None, "supports": {}}
            registry.add_backend(type(backend)(**{**dict(backend), **stood, "offers": None, "load_stub": {}}))
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    try:
        with served(tmp_path / "pool") as (session, _):
            with sl.use(execution=session.profile, pool=session):
                yield
    finally:
        use_packaged(previous)


@pytest.mark.usefixtures("every_step")
def test_speech_pii_runs_as_todays(tmp_path: Path) -> None:
    """All seven steps, four outputs, on two videos."""
    videos = {n: {"video": synth_video(tmp_path / f"{n}.avi", frames=4 + i, seed=i)} for i, n in enumerate("ab")}
    data = sl.Dataset.from_mapping(videos)
    given, _ = _native(pii, data)
    today = sl.run(speech_pii.build(CONFIG), data)
    assert not given.failures and not today.failures
    assert _outcomes(given) == _outcomes(today) and _keys(given) == _keys(today)
    assert {node for node, _ in _keys(given)} == {n.id for n in speech_pii.build(CONFIG).graph().nodes}


# --- each, gather, group and route -----------------------------------------------------------------------------------


@native.Pipeline
def pieces(audio: Audio) -> Any:  # noqa: ANN401
    """Cut out each turn, scale it, and put the pieces' envelopes back on the recording's clock."""
    turns = native.add(sl.audio.Diarize(), id="turns", audio=audio)
    cut = native.add(sl.signal.Crop(), id="cut", series=audio, spans=turns.turns)
    heard = native.add(sl.audio.Diarize(), id="heard", audio=each(cut.clips))
    return native.add(sl.signal.Place(), id="place", elements=gather(heard.turns), spans=turns.turns).placed


def _pieces_today() -> TodayPipeline:
    built: TodayPipeline = sl.Pipeline("pieces")
    audio = built.map(built.input("audio", "list[Audio]"))
    turns = built.add(sl.audio.Diarize(), id="turns", audio=audio)
    cut = built.add(sl.signal.Crop(), id="cut", series=audio, spans=turns.out.turns)
    heard = built.add(sl.audio.Diarize(), id="heard", audio=built.map(cut.out.clips))
    placed = built.add(sl.signal.Place(), id="place", elements=built.gather(heard.out.turns), spans=turns.out.turns)
    built.output(placed=placed.out.placed)
    return built


@pytest.mark.usefixtures("stand_in")
def test_each_and_gather_run_as_map_and_gather_do(tmp_path: Path) -> None:
    """One job per piece of each recording, gathered in order."""
    for n, s in (("a", 2), ("b", 3)):
        _write(tmp_path / "r" / f"{n}.wav", 1, 16_000, s)
    data = sl.Dataset.files(tmp_path / "r")
    given, placed = _native(pieces, data)
    today = sl.run(_pieces_today(), data)
    assert _said(pieces.construct().leaf()) == _said(sl.plan(_pieces_today(), data).graph)
    assert _outcomes(given) == _outcomes(today) and not given.failures
    assert _keys(given) == _keys(today)


# --- a connection that does not fit ----------------------------------------------------------------------------------


@pytest.mark.usefixtures("stand_in")
def test_a_wrong_connection_is_refused_while_the_pipeline_is_written() -> None:
    """At the line that makes it, by type; a list for one item says how to run the tool for each."""

    @native.Pipeline
    def wrong(audio: Audio) -> Any:  # noqa: ANN401
        turns = native.add(sl.audio.Diarize(), audio=audio)
        return native.add(sl.audio.Diarize(), audio=turns.turns).turns

    @native.Pipeline
    def listed(audio: Audio) -> Any:  # noqa: ANN401
        turns = native.add(sl.audio.Diarize(), audio=audio)
        cut = native.add(sl.signal.Crop(), series=audio, spans=turns.turns)
        return native.add(sl.audio.Diarize(), audio=cut.clips).turns

    @native.Pipeline
    def named(audio: Audio) -> Any:  # noqa: ANN401
        return native.add(sl.audio.Diarize(), audio=audio).turn

    with pytest.raises(PipelineError, match="'audio' of audio.diarize takes Audio, not Intervals"):
        wrong.construct()
    with pytest.raises(PipelineError, match=r"takes Audio, not list\[Audio\]; use each"):
        listed.construct()
    with pytest.raises(AttributeError, match="has no output 'turn'"):
        named.construct()


@native.Pipeline
def prepared(audio: Audio) -> Any:  # noqa: ANN401
    """One channel at the rate a model takes."""
    mono = native.add(sl.signal.Channels(op="mean"), id="mono", series=audio)
    return native.add(sl.signal.Resample(target_rate=16000), id="rate", series=mono.channels).series


@native.Pipeline
def who(audio: Audio) -> Any:  # noqa: ANN401
    """Who speaks when, from sound of any form: a pipeline that holds one."""
    return native.add(sl.audio.Diarize(), id="turns", audio=prepared(audio=audio).series).turns


@native.Pipeline
def held(audio: Audio) -> Any:  # noqa: ANN401
    """Where a voice is: a pipeline that holds one that holds one."""
    return native.add(sl.signal.Spans(op="union", label="voice"), id="union", spans=[who(audio=audio).turns]).spans


def _finished(results: ResultSet) -> dict[str, str]:
    assert results.run is not None and not results.failures
    return {e.job.node: e.kind for e in results.run.events(own=True) if e.job and e.kind in ("finished", "cache_hit")}


@pytest.mark.usefixtures("stand_in")
def test_pipelines_nest_three_levels_and_reuse_what_the_inner_ones_gave(tmp_path: Path) -> None:
    """The innermost called alone, then the middle, then the outer: each computes only the steps it adds."""
    _write(tmp_path / "r" / "a.wav", 2, 44_100)
    data = sl.Dataset.files(tmp_path / "r")
    alone, middle, outer = (_finished(_native(p, data)[0]) for p in (prepared, who, held))
    assert alone == {"mono": "finished", "rate": "finished"}
    assert middle == {"prepared__mono": "cache_hit", "prepared__rate": "cache_hit", "turns": "finished"}
    assert outer == {
        "who__prepared__mono": "cache_hit", "who__prepared__rate": "cache_hit", "who__turns": "cache_hit",
        "union": "finished",
    }  # fmt: skip


@pytest.mark.usefixtures("stand_in")
def test_an_absent_recording_is_refused_before_the_run(tmp_path: Path) -> None:
    """An input that takes no absent value refuses one by the same message as today."""
    gone = Absent(cause_class="content", cause="not-applicable")
    data = sl.Dataset.from_mapping({"a": {"audio": _write(tmp_path / "a.wav", 1, 16_000)}, "b": {"audio": gone}})
    said = []
    for run in (lambda: _native(voices, data), lambda: sl.run(voice_activity.build(), data)):
        with pytest.raises(InputMismatch, match="record 'b': input 'audio' got an absent value") as refused:
            run()
        said.append(str(refused.value))
    assert said[0] == said[1]


@pytest.mark.usefixtures("stand_in")
def test_a_pipeline_is_used_in_another_as_a_tool_is(tmp_path: Path) -> None:
    """Its steps are the outer pipeline's, with the checksums they have alone."""

    @native.Pipeline
    def outer(audio: Audio) -> Any:  # noqa: ANN401
        found = voices(audio=audio)
        return native.add(sl.signal.Spans(op="merge_gaps", gap_s=0.5), id="gaps", spans=[found.voice]).spans

    _write(tmp_path / "r" / "a.wav", 2, 44_100)
    data = sl.Dataset.files(tmp_path / "r")
    alone, _ = _native(voices, data)
    given, _ = _native(outer, data)
    inner = {n.removeprefix("voices__"): k for (n, _), k in _keys(given).items() if n.startswith("voices__")}
    assert inner == {n: k for (n, _), k in _keys(alone).items()}


@native.Pipeline
def each_clip(audio: Audio) -> Any:  # noqa: ANN401
    """Who speaks in each clip of a turn: a pipeline that holds one, run on each item of a list."""
    rate = prepared(audio=audio)
    turns = native.add(sl.audio.Diarize(), id="turns", audio=rate.series)
    cut = native.add(sl.signal.Crop(), id="cut", series=rate.series, spans=turns.turns)
    heard = who(audio=native.each(cut.clips))
    return native.add(sl.signal.Place(), id="place", elements=native.gather(heard.turns), spans=turns.turns).placed


@pytest.mark.xfail(strict=True, reason="pydra combines no list split of two steps under a split over records")
@pytest.mark.usefixtures("stand_in")
def test_a_pipeline_runs_on_each_item_of_a_list(tmp_path: Path) -> None:
    """Each step of the inner pipeline runs once for each clip."""
    _write(tmp_path / "r" / "a.wav", 2, 44_100)
    given, _ = _native(each_clip, sl.Dataset.files(tmp_path / "r"))
    assert not given.failures, given.failures[0][1].message
    clips = {element for node, element in _keys(given) if node == "who__turns"}
    assert len(clips) > 1
    assert {element for node, element in _keys(given) if node == "who__prepared__mono"} == clips


def test_a_recorded_pin_is_used_in_place_of_the_catalogues() -> None:
    """A step runs the revision its run recorded, whatever the catalogue names now."""
    other = "pyannote/speaker-diarization-community-1@" + "0" * 40
    [step] = [n for n in replace(voices, pins={"diarize": other}).construct().graph().nodes if n.id == "diarize"]
    assert str(getattr(step, "model", None)) == other
