"""Function pipelines (draft) against the same pipelines made with today's builder: graph, checksums, and results."""

from pathlib import Path
from typing import Any

import pytest
from pipeline_fixture import every_step, keys, recording, stand_in
from senselab._api.facade import _over_records
from senselab.pipelines import speech_pii as packaged_speech_pii
from senselab.pipelines import voice_activity as packaged_voice_activity
from senselab.pipelines.draft.clips import clips
from senselab.pipelines.draft.speech_pii import speech_pii
from senselab.pipelines.draft.voice_activity import voice_activity
from senselab_core.kernel.graph import Graph
from senselab_core.kernel.leaves import leaf_graph
from senselab_core.kernel.pipeline import Pipeline as TodayPipeline
from senselab_core.kernel.pipeline import PipelineError
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.execution.results import Output, ResultSet
from senselab_core.runtime.layers import load_profile
from senselab_core.testing.synth_video import synth_video

import senselab as sl

__all__ = ["every_step", "stand_in"]
pytestmark = pytest.mark.contract
GIVEN: dict[str, Any] = {"pad_s": 0.1, "fill": "silence"}
CONFIG = load_profile("run", "default", overrides={"pipelines": {"speech_pii": GIVEN}})


def _clips_today() -> TodayPipeline:
    built: TodayPipeline = sl.Pipeline("clips")
    audio = built.map(built.input("audio", "list[Audio]"))
    turns = built.add(sl.audio.Diarize(), id="diarize", audio=audio)
    cut = built.add(sl.signal.Crop(), series=audio, spans=turns.out.turns)
    heard = built.add(sl.audio.Diarize(), id="diarize_2", audio=built.map(cut.out.clips))
    placed = built.add(sl.signal.Place(), elements=built.gather(heard.out.turns), spans=cut.out.extents)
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


@pytest.mark.usefixtures("stand_in")
@pytest.mark.parametrize(
    ("pipeline", "today"),
    [(voice_activity, packaged_voice_activity.build), (clips, _clips_today), (fragile, _fragile_today)],
    ids=["voice_activity", "clips", "fragile"],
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
    assert [getattr(r, "id", None) for r, _ in given.failures] == ([] if pipeline is voice_activity else ["b.wav"])


@pytest.mark.usefixtures("every_step")
@pytest.mark.parametrize("unwritten", ["both", "gaps", "overlaps", "none"])
def test_speech_pii_is_todays(unwritten: str, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The same steps, outputs, and printed line, on two videos and on the session's pool; then called on one."""
    videos = {n: {"video": synth_video(tmp_path / f"{n}.avi", frames=4 + i, seed=i)} for i, n in enumerate("ab")}
    data = sl.Dataset.from_mapping(videos)
    given_to = {**GIVEN, "mask_unwritten": unwritten}
    config = load_profile("run", "default", overrides={"pipelines": {"speech_pii": given_to}})
    function = speech_pii.with_params(**given_to)
    assert _said(function.write().graph) == _said(_over_records(packaged_speech_pii.build(config)))
    default = speech_pii.with_params(mask_unwritten=unwritten).write().graph
    alone = load_profile("run", "default", overrides={"pipelines": {"speech_pii": {"mask_unwritten": unwritten}}})
    assert _said(default) == _said(_over_records(packaged_speech_pii.build(alone)))
    given, today = sl.run(function, data), sl.run(packaged_speech_pii.build(config), data)
    assert not given.failures, [(f.fault, f.message) for _, f in given.failures]
    assert _outcomes(given) == _outcomes(today) and keys(given) == keys(today)
    line = repr(given).splitlines()[1]
    assert line == repr(today).splitlines()[1] and line.startswith("silenced: ")
    assert ("was not looked for and stays audible" in line) == (unwritten == "none")
    assert ("Part of the speech that was not written" in line) == (unwritten != "none")
    caplog.clear()
    called = speech_pii(videos["a"]["video"], **given_to)
    checksums = {name: origin.entry.checksum for name, origin in called.origins.items()}
    assert checksums == {name: checksum for name, (checksum, _) in dict(_outcomes(given))["a"].items()}
    [said] = [r.getMessage() for r in caplog.records if r.getMessage().startswith("silenced: ")]
    assert "in 1 of 1 recording. " in said or "in 0 of 1 recording. " in said
    assert ("was not looked for" in said) == (unwritten == "none")


def test_a_wrong_mask_unwritten_is_named() -> None:
    """As by the packaged pipeline: nothing is silenced on a guess."""
    with pytest.raises(PipelineError, match=r"pipelines\.speech_pii\.mask_unwritten .*'all', not one of"):
        speech_pii.with_params(mask_unwritten="all").write()
