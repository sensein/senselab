"""Function pipelines (draft) against the same pipelines made with today's builder: graph, checksums, and results."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import clocked_stand_in_fixture
import pytest
from api_test import _this_interpreter
from pipeline_fixture import HOST, keys, recording, stand_in
from pydantic import create_model
from senselab._api.facade import _over_records
from senselab._api.packaged import CATALOGUE
from senselab.pipelines import speech_pii, voice_activity
from senselab_core.kernel.declare import REGISTRY, Registry
from senselab_core.kernel.graph import Graph, leaf_graph
from senselab_core.kernel.media import Video
from senselab_core.kernel.pipeline import Pipeline as TodayPipeline
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.execution.results import Output, ResultSet
from senselab_core.runtime.layers import load_profile
from senselab_core.testing.pools import served
from senselab_core.testing.synth_video import synth_video
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

__all__ = ["stand_in"]
pytestmark = pytest.mark.contract
CONFIG = load_profile("run", "default", overrides={"pipelines": {"speech_pii": {"pad_s": 0.0, "fill": "silence"}}})


@sl.pipeline
def voices(audio: Audio) -> Any:  # noqa: ANN401
    """`voice_activity`."""
    mono = sl.signal.Channels(op="mean").named("mono")(series=audio)
    rate = sl.signal.Resample(target_rate=16_000).named("rate")(series=mono.channels)
    turns = sl.audio.Diarize()(audio=rate.series)
    return {"voice": sl.signal.Spans(op="union", label="voice")(spans=[turns.turns]).spans}


@sl.pipeline
def pii(video: Video, *, pad_s: float = 0.0, fill: Literal["silence", "bleep"] = "silence") -> Any:  # noqa: ANN401
    """`speech_pii`."""
    given = speech_pii.settings(CONFIG)
    asr, asr_id = speech_pii._model(None, "asr_model")
    align, align_id = speech_pii._model(given["align_model"], "align_model")
    sound = sl.multimodal.Demux()(video=video)
    mono = sl.signal.Channels(op="mean").named("mono")(series=sound.audio)
    rate = sl.signal.Resample(target_rate=speech_pii._rate(asr_id, align_id)).named("rate")(series=mono.channels)
    heard = sl.audio.SpeechToText(asr, timestamps="segment").named("asr")(audio=rate.series)
    placed = sl.audio.Align(align)(audio=rate.series, transcript=heard.transcript)
    found = sl.text.PiiSpans().named("pii")(text=placed.transcript)
    redact = sl.audio.Redact(pad_s=pad_s, fill=fill)
    masked = redact(audio=sound.audio, spans=found.spans, transcript=placed.transcript)
    return {
        "audio": masked.audio,
        "masked": masked.masked,
        "spans": found.spans,
        "transcript": placed.transcript,
    }


@sl.pipeline
def pieces(audio: Audio) -> Any:  # noqa: ANN401
    """Cut out each turn, diarize it, and put the turns of the pieces back on the clock of the recording."""
    turns = sl.audio.Diarize().named("turns")(audio=audio)
    cut = sl.signal.Crop().named("cut")(series=audio, spans=turns.turns)
    heard = sl.audio.Diarize().named("heard")(audio=sl.each(cut.clips))
    return {"placed": sl.signal.Place()(elements=sl.gather(heard.turns), spans=turns.turns).placed}


def _pieces_today() -> TodayPipeline:
    built: TodayPipeline = sl.Pipeline("pieces")
    audio = built.map(built.input("audio", "list[Audio]"))
    turns = built.add(sl.audio.Diarize(), id="turns", audio=audio)
    cut = built.add(sl.signal.Crop(), id="cut", series=audio, spans=turns.out.turns)
    heard = built.add(sl.audio.Diarize(), id="heard", audio=built.map(cut.out.clips))
    placed = built.add(sl.signal.Place(), id="place", elements=built.gather(heard.out.turns), spans=turns.out.turns)
    built.output(placed=placed.out.placed)
    return built


@sl.pipeline
def fragile(audio: Audio) -> Any:  # noqa: ANN401
    """Diarize with no step before it, so a recording in another form fails."""
    return {"turns": sl.audio.Diarize()(audio=audio).turns}


def _fragile_today() -> TodayPipeline:
    built: TodayPipeline = sl.Pipeline("fragile")
    built.output(turns=built.add(sl.audio.Diarize(), audio=built.input("audio", "Audio")).out.turns)
    return built


def _said(graph: Graph) -> tuple[Any, ...]:
    """Return what `graph` says, its nodes and edges in no order."""
    leaf = leaf_graph(graph)
    nodes = sorted((n.id, n.node.model_copy(update={"id": "x"}).model_dump_json(), n.gates) for n in leaf.nodes)
    edges = sorted((e.source, e.target, e.kind, e.position or 0, e.route or "") for e in leaf.edges)
    return dict(leaf.inputs), nodes, edges, dict(leaf.outputs)


def _outcomes(results: ResultSet) -> list[tuple[str, Any]]:
    """Return what each record gave: each output's checksum and identity, or how it failed."""

    def one(given: Any) -> Any:  # noqa: ANN401
        if not isinstance(given, Output):
            return type(given).__name__, getattr(given, "message", None), getattr(given, "kind", None)
        return {n: (e.checksum, given.identities[n]) for n, e in given.entries.items()}

    return [(record.id, one(given)) for record, given in results]


@pytest.fixture
def every_step(tmp_path: Path) -> Iterator[None]:
    """Run each step of `speech_pii` on a stand-in that gives a sample of each output, in a pool of this process."""
    registry = Registry()
    for task in REGISTRY.tasks():
        registry.add_task(task)
        for backend in REGISTRY.backends(task.name):
            params = create_model("Params", __base__=clocked_stand_in_fixture.StandIn, task=(str, task.name))
            stood = {**HOST, "worker": "clocked_stand_in_fixture", "params": params, "server": None, "supports": {}}
            registry.add_backend(type(backend)(**{**dict(backend), **stood, "offers": None, "load_stub": {}}))
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    try:
        with served(tmp_path / "pool") as (session, _), sl.use(execution=session.profile, pool=session):
            yield
    finally:
        use_packaged(previous)


@pytest.mark.usefixtures("stand_in")
@pytest.mark.parametrize(
    ("pipeline", "today"),
    [(voices, voice_activity.build), (pieces, _pieces_today), (fragile, _fragile_today)],
    ids=["voice_activity", "pieces", "fragile"],
)
def test_the_graph_checksums_and_results_are_todays(pipeline: Any, today: Any, tmp_path: Path) -> None:  # noqa: ANN401
    """In one order; a recording that fails fails alone, in the same words; and the second run computes nothing."""
    for name, channels, seconds in (("a", 1, 2), ("b", 2, 3), ("c", 1, 4)):
        recording(tmp_path / "r" / f"{name}.wav", channels, seconds=seconds)
    data = sl.Dataset.files(tmp_path / "r")
    assert _said(pipeline.write().graph) == _said(_over_records(today()))
    given, before = sl.run(pipeline, data), sl.run(today(), data)
    assert _outcomes(given) == _outcomes(before) and keys(given) == keys(before)
    assert before.run is not None and not [e for e in before.run.events(own=True) if e.kind == "finished"]
    assert [getattr(r, "id", None) for r, _ in given.failures] == ([] if pipeline is voices else ["b.wav"])


@pytest.mark.usefixtures("every_step")
def test_speech_pii_is_todays(tmp_path: Path) -> None:
    """All seven steps and four outputs, on two videos and on the session's pool; then called on one of them."""
    videos = {n: {"video": synth_video(tmp_path / f"{n}.avi", frames=4 + i, seed=i)} for i, n in enumerate("ab")}
    data = sl.Dataset.from_mapping(videos)
    assert _said(pii.write().graph) == _said(_over_records(speech_pii.build(CONFIG)))
    given, today = sl.run(pii, data), sl.run(speech_pii.build(CONFIG), data)
    assert not given.failures and _outcomes(given) == _outcomes(today) and keys(given) == keys(today)
    called = pii(videos["a"]["video"])
    checksums = {name: origin.entry.checksum for name, origin in called.origins.items()}
    assert checksums == {name: checksum for name, (checksum, _) in dict(_outcomes(given))["a"].items()}
