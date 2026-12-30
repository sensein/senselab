"""Function pipelines (draft): `sl.pipeline`, `each`, `gather`, `route`; called, nested, over a dataset, resumed."""

import functools
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
from long_enough_fixture import LongEnough
from pipeline_fixture import ended, keys, recording, stand_in
from senselab._api.call import ApiError
from senselab._api.pipeline import Pipeline as FunctionPipeline
from senselab.evaluation import check_robustness
from senselab.pipelines.draft.voice_activity import voice_activity
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.pipeline import PipelineError
from senselab_core.kernel.results import Intervals, Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio
from senselab_core.runtime.call import InputMismatch, Result
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.lineage import InputRead
from senselab_core.runtime.execution.results import NotRun, Output

import senselab as sl

__all__ = ["stand_in"]
pytestmark = [pytest.mark.logic, pytest.mark.usefixtures("stand_in")]
RAN: list[str] = []
"""The name of each pipeline whose function ran, once for each time."""


@sl.pipeline
def prepared(audio: Audio, *, rate: int = 16_000) -> Any:  # noqa: ANN401
    """One channel at the rate a model takes."""
    RAN.append("prepared")
    mono = sl.signal.Channels(op="mean").named("mono")(series=audio)
    return {"series": sl.signal.Resample(target_rate=rate).named("rate")(series=mono.channels).series}


@sl.pipeline
def who(audio: Audio) -> Any:  # noqa: ANN401
    """Who speaks when, in sound of any form: a pipeline with one inside."""
    return {"turns": sl.audio.Diarize().named("turns")(audio=prepared(audio).series).turns}


@sl.pipeline
def voice(audio: Audio) -> Any:  # noqa: ANN401
    """Where a voice is: a pipeline with one inside that has one inside."""
    return {"voice": sl.signal.Spans(op="union", label="voice").named("union")(spans=[who(audio).turns]).spans}


def _planned(function: Callable[..., Any]) -> Any:  # noqa: ANN401
    """Plan `function` as a pipeline over one recording that is not read."""
    return sl.plan(sl.pipeline(function), sl.Dataset.from_mapping({"a": {"audio": Path("a.wav")}}))


def _read(result: Result) -> list[object]:
    """Return the identity of each value that `result` was given."""
    return [getattr(read, "port_identity") for read in result.given.given]  # noqa: B009 - one kind of record has none


# --- a call ------------------------------------------------------------------------------------------------------


def test_a_call_gives_what_the_tools_give(tmp_path: Path) -> None:
    """The outputs, checksums, and records of a pipeline's steps are those of its tools called one after the other."""
    path = recording(tmp_path / "talk.wav", 2, 44_100)
    mono = sl.signal.Channels(op="mean")(series=path)
    rate = sl.signal.Resample(target_rate=16_000)(series=mono.channels)
    turns = sl.audio.Diarize()(audio=rate.series)
    result = who(path)
    assert isinstance(result, Result)
    assert result.turns == result.outputs["turns"] == turns.turns == turns.outputs["turns"]
    same = ("checksum", "entry", "output_identity", "context", "placement", "language")
    assert [getattr(result, n) for n in same] == [getattr(turns, n) for n in same]
    assert result.reused is not None and turns.reused is None
    assert _read(result) == _read(mono)


def test_each_output_has_the_origin_of_its_own_step(tmp_path: Path) -> None:
    """Two outputs of different steps have their own entry, placement and lineage; the inputs given are recorded."""

    @sl.pipeline
    def both(audio: Audio) -> Any:  # noqa: ANN401
        rate = prepared(audio)
        return {"series": rate.series, "turns": sl.audio.Diarize()(audio=rate.series).turns}

    path = recording(tmp_path / "talk.wav", 2, 44_100)
    result = both(path)
    assert {name: o.step for name, o in result.origins.items()} == {"series": "prepared__rate", "turns": "diarize"}
    alone = sl.signal.Resample(target_rate=16_000)(series=sl.signal.Channels(op="mean")(series=path).channels)
    turns = sl.audio.Diarize()(audio=alone.series)
    for name, tool in (("series", alone), ("turns", turns)):
        origin = result.origins[name]
        assert (origin.entry, origin.output_identity) == (tool.entry, tool.output_identity)
        assert (origin.placement, origin.context) == (tool.placement, tool.context)
    with pytest.raises(LookupError, match=r"from the steps \['diarize', 'prepared__rate'\]; read origins"):
        _ = result.entry
    [given] = result.given.given
    assert isinstance(given, InputRead) and given.port == "audio"
    assert _read(result) == _read(sl.signal.Channels(op="mean")(series=path))
    said = str(result.lineage("turns"))
    assert said.startswith("1. audio.diarize") and "signal.channels" in said
    assert "series: a value given to the call; no earlier result is known for it (" in said
    assert str(result.lineage("series")).startswith("1. signal.resample")
    with pytest.raises(LookupError, match="name the output"):
        result.lineage()


def test_a_lineage_names_which_input_a_value_was(tmp_path: Path) -> None:
    """A pipeline that takes several says which, as its steps may name them otherwise."""

    @sl.pipeline
    def cut(sound: Audio, where: Intervals) -> Any:  # noqa: ANN401
        return {"clips": sl.signal.Crop()(series=sound, spans=where).extents}

    path = recording(tmp_path / "talk.wav")
    said = str(cut(path, sl.audio.Diarize()(audio=path).turns).lineage())
    assert "series: a value given to the call as 'sound'" in said
    assert "spans: a value given to the call as 'where'" in said


def test_describe_gives_the_settings_and_the_steps(tmp_path: Path) -> None:
    """A setting has its type and value, one of a type with no JSON Schema is described, and each step has its tool."""

    @sl.pipeline
    def heard(audio: Audio, *, model: str | None = None, seen: range = range(2), rate: int) -> Any:  # noqa: ANN401, ARG001
        """Who spoke when."""
        return {"turns": sl.audio.diarize(prepared(audio, rate=rate).series, model=model).turns}

    said = sl.describe(heard.with_params(rate=16_000))
    settings = said["params"]["properties"]
    assert (said["task"], said["kind"], said["description"]) == ("heard", "pipeline", "Who spoke when.")
    assert settings["rate"]["default"] == 16_000
    assert settings["model"]["anyOf"] == [{"type": "string"}, {"type": "null"}] and "description" in settings["seen"]
    assert {n: s["task"] for n, s in said["steps"].items()} == {
        "prepared__mono": "signal.channels",
        "prepared__rate": "signal.resample",
        "diarize": "audio.diarize",
    }
    with pytest.raises(ApiError, match=r"heard\(\): missing a required argument: 'rate'"):
        heard(tmp_path / "a.wav")


def test_an_absent_output_has_no_origin(tmp_path: Path) -> None:
    """An output the route switched off is `Absent`, and the rest of the result is there."""

    @sl.pipeline
    def long_only(audio: Audio) -> Any:  # noqa: ANN401
        found = sl.route(LongEnough()(audio).ok, then=sl.audio.Diarize(), audio=audio)
        cut = sl.signal.Crop()(series=audio, spans=found.turns)
        return {"voice": cut.extents, "all": sl.audio.Diarize()(audio=audio).turns}

    result = long_only(recording(tmp_path / "short.wav", seconds=2))
    assert isinstance(result.voice, Absent) and isinstance(result.all, Intervals)
    assert set(result.origins) == {"all"}
    assert not isinstance(long_only(recording(tmp_path / "long.wav", seconds=3)).voice, Absent)


def test_a_call_refuses_wrong_inputs_as_a_tool_does(tmp_path: Path) -> None:
    """A missing input, a result in place of its value, a list for one recording, and an unknown setting."""
    path = recording(tmp_path / "talk.wav")
    with pytest.raises(ApiError, match=r"who\(\): missing a required argument: 'audio'") as missing:
        who()
    assert "['audio']" in missing.value.envelope.fix
    for wrong, said in ((who(path), "Result"), ([path], "list")):
        with pytest.raises(ApiError, match=f"'audio'.*{said}"):
            who(wrong)
    with pytest.raises(ApiError, match="unexpected keyword argument 'speed'"):
        prepared.with_params(speed=2)
    with pytest.raises(ApiError, match="unexpected keyword argument 'speed'"):
        prepared(path, speed=2)


def test_a_pipeline_takes_a_stored_value_and_a_list(tmp_path: Path) -> None:
    """A value that a tool gave, and one list for the one record, are read as a tool reads them."""

    @sl.pipeline
    def joined(spans: list[Intervals]) -> Any:  # noqa: ANN401
        return {"spans": sl.signal.Spans(op="union", label="voice")(spans=spans).spans}

    path = recording(tmp_path / "talk.wav")
    turns = sl.audio.Diarize()(audio=path).turns
    alone = sl.signal.Spans(op="union", label="voice")(spans=[turns, turns])
    result = joined([turns, turns])
    assert result.spans == alone.spans and result.checksum == alone.checksum and _read(result) == _read(alone)
    data = sl.Dataset.from_mapping({"a": {"spans": [turns, turns]}, "b": {"spans": [turns]}})
    assert [r.id for r, o in sl.run(joined, data) if isinstance(o, Output)] == ["a", "b"]


def test_a_failed_call_names_the_step(tmp_path: Path) -> None:
    """The message is the tool's, with the step before it, also when a later step was not run because of it."""

    @sl.pipeline
    def fragile(audio: Audio) -> Any:  # noqa: ANN401
        turns = sl.audio.Diarize().named("heard")(audio=audio)
        return {"voice": sl.signal.Spans(op="union", label="voice")(spans=[turns.turns]).spans}

    path = recording(tmp_path / "stereo.wav", 2)
    with pytest.raises(ApiError) as alone:
        sl.audio.Diarize()(audio=path)
    with pytest.raises(ApiError, match=r"^heard: .*Before it, use signal\.channels") as inside:
        fragile(path)
    assert str(inside.value) == f"heard: {alone.value}" and inside.value.envelope.code == alone.value.envelope.code


def test_settings_are_changed_by_with_params_and_in_the_call(tmp_path: Path) -> None:
    """Both give the same result, and the pipeline they were set on is as before."""
    path = recording(tmp_path / "talk.wav")
    slower = prepared.with_params(rate=8_000)
    assert (dict(prepared.params), dict(slower.params)) == ({"rate": 16_000}, {"rate": 8_000})
    assert slower(path).checksum == prepared(path, rate=8_000).checksum != prepared(path).checksum


@sl.pipeline
def in_short(audio: Audio, *, label: str = "voice") -> Any:  # noqa: ANN401
    """Every way to give a step's output to the next, in the form `sl.audio.diarize(audio)`."""
    mono = sl.signal.channels(audio, op="mean")
    cut = sl.signal.crop(mono.channels, who(mono.channels).turns)
    heard = sl.audio.diarize(sl.each(cut.clips))
    placed = sl.signal.place(sl.gather(heard.turns), cut.extents)
    found = sl.route(LongEnough()(audio).ok, then=sl.audio.diarize, audio=mono.channels)
    routed = sl.signal.crop(mono.channels, found.turns)
    return {"voice": sl.signal.spans([placed.placed, routed.extents], op="union", label=label).spans}


@sl.pipeline
def in_long(audio: Audio, *, label: str = "voice") -> Any:  # noqa: ANN401
    """`in_short` in the form `sl.audio.Diarize()(audio=audio)`."""
    mono = sl.signal.Channels(op="mean")(series=audio)
    cut = sl.signal.Crop()(series=mono.channels, spans=who(audio=mono.channels).turns)
    heard = sl.audio.Diarize()(audio=sl.each(cut.clips))
    placed = sl.signal.Place()(elements=sl.gather(heard.turns), spans=cut.extents)
    found = sl.route(LongEnough()(audio).ok, then=sl.audio.Diarize(), audio=mono.channels)
    routed = sl.signal.Crop()(series=mono.channels, spans=found.turns)
    joined = sl.signal.Spans(op="union", label=label)(spans=[placed.placed, routed.extents])
    return {"voice": joined.spans}


def test_both_forms_of_a_call_are_one_pipeline(tmp_path: Path) -> None:
    """They give the same graph, step names, and keys, so the second run computes nothing."""
    assert in_short.write() == in_long.write()
    data = sl.Dataset.files(recording(tmp_path / "r" / "a.wav", seconds=3).parent)
    short, long = in_short.map(data), in_long.map(data)
    assert not short.failures and keys(short) == keys(long)
    assert set(ended(long).values()) == {"cache_hit"}


# --- a dataset ---------------------------------------------------------------------------------------------------


def test_a_pipeline_maps_as_a_tool_does(tmp_path: Path) -> None:
    """`map` gives what `sl.run` gives, reads the records' input that `bind` names, and refuses what is no dataset."""
    path = recording(tmp_path / "r" / "a.wav")
    mapped, run = prepared.map(sl.Dataset.files(path.parent)), sl.run(prepared, sl.Dataset.files(path.parent))
    assert keys(mapped) == keys(run)
    both = sl.Dataset.from_mapping({"a": {"left": path, "right": path}})
    for tool in (prepared, sl.audio.Diarize()):
        assert not tool.map(both, bind={"audio": "left"}).failures
        with pytest.raises(ApiError, match=r"\.map takes a Dataset, got PosixPath") as refused:
            tool.map(cast("Any", path))
        assert refused.value.envelope.code == "wrong_input_type"


def test_the_function_runs_once_for_a_plan_a_run_and_a_call(tmp_path: Path) -> None:
    """Planning, running a dataset, and calling on a file each run the author's function once; resuming, never."""
    data = sl.Dataset.files(recording(tmp_path / "r" / "a.wav", 2, 44_100).parent)
    RAN.clear()
    planned = sl.plan(prepared, data)
    assert RAN == ["prepared"]
    planned.run(store=planned.store).wait()
    assert RAN == ["prepared"]
    sl.run(prepared, data)
    prepared(tmp_path / "r" / "a.wav")
    assert len(RAN) == 3
    again = sl.resume(planned.hash)
    assert len(RAN) == 3 and ended(again) == {"mono": "cache_hit", "rate": "cache_hit"}


def test_a_pipeline_has_the_same_checksums_alone_nested_and_over_a_dataset(tmp_path: Path) -> None:
    """Each form computes only what the one before it did not."""
    path = recording(tmp_path / "r" / "a.wav", 2, 44_100)
    data = sl.Dataset.files(path.parent)
    called = prepared(path)
    over, middle, outer = (sl.run(p, data) for p in (prepared, who, voice))
    assert keys(over)["rate", (0,)] == called.checksum == keys(outer)["who__prepared__rate", (0,)]
    assert ended(over) == {"mono": "cache_hit", "rate": "cache_hit"}
    assert ended(middle) == {"prepared__mono": "cache_hit", "prepared__rate": "cache_hit", "turns": "finished"}
    assert ended(outer) == {
        "who__prepared__mono": "cache_hit",
        "who__prepared__rate": "cache_hit",
        "who__turns": "cache_hit",
        "union": "finished",
    }


def test_two_calls_of_one_pipeline_have_names_of_their_own(tmp_path: Path) -> None:
    """The second is numbered, and each keeps its own settings and results."""

    @sl.pipeline
    def twice(audio: Audio) -> Any:  # noqa: ANN401
        first, second = prepared(audio), prepared(audio, rate=8_000)
        return {"high": first.series, "low": second.series}

    result = twice(recording(tmp_path / "a.wav", 2, 44_100))
    steps = {name: origin.step for name, origin in result.origins.items()}
    assert steps == {"high": "prepared__rate", "low": "prepared_2__rate"}
    assert (result.high.sampling_rate, result.low.sampling_rate) == (16_000, 8_000)


def test_a_plain_value_given_to_a_step_is_planned_and_run(tmp_path: Path) -> None:
    """It is given once for all records, has the checksum of the tool's call on it, and is resumed."""
    noise = recording(tmp_path / "noise.wav", seconds=3)

    @sl.pipeline
    def beside(audio: Audio) -> Any:  # noqa: ANN401
        fixed = sl.audio.Diarize().named("fixed")(audio=noise)
        return {"fixed": fixed.turns, "own": sl.audio.Diarize().named("turns")(audio=audio).turns}

    for name in ("a", "b"):
        recording(tmp_path / "r" / f"{name}.wav", seconds=2 if name == "a" else 4)
    planned = sl.plan(beside, sl.Dataset.files(tmp_path / "r"))
    started = planned.run(store=planned.store)
    started.wait()
    tool = sl.audio.Diarize()(audio=noise)
    assert keys(started.results())["fixed", ()] == tool.checksum
    assert not sl.resume(planned.hash).failures
    called = beside(tmp_path / "r" / "a.wav")
    assert called.fixed == tool.turns and called.origins["fixed"].entry == tool.entry
    assert [read.port for read in called.given.given] == ["audio"]
    assert "beside" not in str(called.lineage("fixed")) and str(called.lineage("fixed")).startswith("1. audio.diarize")


def test_a_wrong_plain_value_is_refused_as_outside() -> None:
    """A tool inside a pipeline refuses a value of the wrong type as it does outside, and never runs."""

    def wrong(audio: Audio) -> Any:  # noqa: ANN401, ARG001
        return {"turns": sl.audio.Diarize()(audio=cast("Audio", 3)).turns}

    with pytest.raises(ApiError, match="input 'audio' of 'audio.diarize' is of type Audio, got int"):
        _planned(wrong)


def test_an_absent_recording_is_refused_before_the_run(tmp_path: Path) -> None:
    """An input that takes no absent value refuses one, and names the record and the input."""
    gone = Absent(cause_class="content", cause="not-applicable")
    data = sl.Dataset.from_mapping({"a": {"audio": recording(tmp_path / "a.wav")}, "b": {"audio": gone}})
    with pytest.raises(InputMismatch, match="record 'b': input 'audio' got an absent value"):
        sl.run(who, data)


# --- each, gather, and route -------------------------------------------------------------------------------------


def test_a_pipeline_runs_on_each_item_of_a_list(tmp_path: Path) -> None:
    """Each step of the inner pipeline runs once for each clip of each recording, and the clips are gathered."""

    @sl.pipeline
    def each_clip(audio: Audio) -> Any:  # noqa: ANN401
        rate = prepared(audio)
        turns = sl.audio.Diarize().named("turns")(audio=rate.series)
        cut = sl.signal.Crop()(series=rate.series, spans=turns.turns)
        heard = who(audio=sl.each(cut.clips))
        return {"placed": sl.signal.Place()(elements=sl.gather(heard.turns), spans=cut.extents).placed}

    for name, seconds in (("a", 2), ("b", 3)):
        recording(tmp_path / "r" / f"{name}.wav", 2, 44_100, seconds)
    results = sl.run(each_clip, sl.Dataset.files(tmp_path / "r"))
    assert not results.failures and all(isinstance(o, Output) for _, o in results)
    clips = {element for node, element in keys(results) if node == "who__turns"}
    assert {row for row, _ in clips} == {0, 1} and len(clips) > 2
    assert {element for node, element in keys(results) if node == "who__prepared__mono"} == clips


def _crop(audio: Any) -> Any:  # noqa: ANN401
    return sl.signal.Crop()(series=audio, spans=_a_step(audio))


def _joined_twice(audio: Any) -> dict[str, Any]:  # noqa: ANN401
    cut = _crop(audio)
    heard = _a_step(sl.each(cut.clips))
    return {"elements": sl.gather(heard), "spans": sl.gather(cut.extents, by="participant")}


def _paired(audio: Any) -> Any:  # noqa: ANN401
    clips = sl.each(_crop(audio).clips)
    return sl.signal.Crop()(series=sl.signal.Channels(op="mean")(series=clips).channels, spans=_a_step(clips))


def _routed(audio: Any) -> Any:  # noqa: ANN401
    return sl.route(LongEnough()(audio).ok, then=sl.audio.Diarize(), audio=audio).turns


def _at(audio: Any, spans: Any) -> Any:  # noqa: ANN401
    return sl.signal.Crop()(series=audio, spans=spans)


def _placed(cut: Any, spans: Any) -> Any:  # noqa: ANN401
    """Run a step on each of the clips `cut`, and put what it gives on `spans`."""
    return sl.signal.Place()(elements=sl.gather(_a_step(sl.each(cut.clips))), spans=spans).placed


def _union(*spans: Any) -> Any:  # noqa: ANN401
    return sl.signal.Spans(op="union")(spans=list(spans)).spans


def _around(audio: Any) -> Any:  # noqa: ANN401
    """Each clip placed on its turn, where the turns were first joined of two lists."""
    cut = _at(audio, _union(_a_step(audio), _a_step(audio)))
    return _placed(cut, cut.extents)


def _twice(audio: Any) -> Any:  # noqa: ANN401
    first = _crop(audio)
    second = _at(audio, _placed(first, first.extents))
    return _placed(second, second.extents)


JOINS: dict[str, Callable[[Any], Any]] = {
    "rounds beside each other": lambda a: _union(_around(a), _around(a), _a_step(a)),
    "a list in a list": lambda a: _union(_union(_around(a), _a_step(a)), _around(a)),
    "a list of one": lambda a: _union(_union(_around(a)), _a_step(a)),
    "a list after a route": lambda a: _union(_at(a, _routed(a)).extents, _a_step(a)),
    "a list after a list": lambda a: _union(_at(a, _union(_a_step(a), _a_step(a))).extents, _a_step(a)),
    "a gather beside a route": lambda a: _placed(_crop(a), _routed(a)),
    "a gather beside its list": _around,
    "a second round": _twice,
    "a step after a round": lambda a: _at(a, _placed(_crop(a), _crop(a).extents)).extents,
}
"""Steps that read lists, routes, and rounds of `each` and `gather` beside each other."""


@pytest.mark.parametrize("failed", [(), (0,), (1,), (2,), (0, 2)], ids=["none", "first", "middle", "last", "two"])
def test_every_join_gives_each_good_recording_its_output(failed: tuple[int, ...], tmp_path: Path) -> None:
    """The recordings give lists of other lengths, and one whose turns are not found ends no other's steps."""

    @sl.pipeline
    def joined(audio: Audio) -> Any:  # noqa: ANN401
        return {name.replace(" ", "_"): join(audio) for name, join in JOINS.items()}

    for i, seconds in enumerate((3, 4, 6)):
        recording(tmp_path / "r" / f"{i}.wav", channels=2 if i in failed else 1, seconds=seconds)
    results = sl.run(joined, sl.Dataset.files(tmp_path / "r"))
    assert {getattr(record, "id", None) for record, _ in results.failures} == {f"{i}.wav" for i in failed}
    for name in joined.write().graph.outputs:
        found = results.outputs(name)
        assert {r for r, v in found.items() if not isinstance(v, FaultRecord | NotRun | Absent)} == {
            f"{i}.wav" for i in {0, 1, 2} - set(failed)
        }, name


def test_a_clip_that_fails_ends_only_its_own_recording(tmp_path: Path) -> None:
    """A step that fails on a clip (`each`) is what the recording's failure says; the others give their output."""

    @sl.pipeline
    def twice(audio: Audio) -> Any:  # noqa: ANN401
        first = _at(audio, _a_step(sl.signal.Channels(op="mean")(series=audio).channels))
        second = _at(audio, _placed(first, first.extents))
        return {"placed": _placed(second, second.extents)}

    for name, channels in (("a", 1), ("b", 2), ("c", 1)):
        recording(tmp_path / "r" / f"{name}.wav", channels=channels)
    results = sl.run(twice, sl.Dataset.files(tmp_path / "r"))
    [(record, failure)] = results.failures
    assert getattr(record, "id", None) == "b.wav" and "empty" not in str(failure) and "channel" in str(failure)


def test_a_step_that_reads_a_list_of_one_runs_on_each_item(tmp_path: Path) -> None:
    """A draft whose last step takes a list runs on each clip, and what it gives is gathered."""

    @sl.pipeline
    def voices(audio: Audio) -> Any:  # noqa: ANN401
        cut = _crop(audio)
        heard = voice_activity(sl.each(cut.clips))
        return {"placed": sl.signal.Place()(elements=sl.gather(heard.voice), spans=cut.extents).placed}

    result = voices(recording(tmp_path / "a.wav"))
    clips = [sl.signal.Crop()(series=tmp_path / "a.wav", spans=sl.audio.Diarize()(audio=tmp_path / "a.wav").turns)]
    alone = [voice_activity(clip).voice for clip in clips[0].clips]
    assert result.placed == sl.signal.Place()(elements=alone, spans=clips[0].extents).placed


def test_two_steps_on_each_item_of_an_empty_list_gather_the_empty_list(tmp_path: Path) -> None:
    """The step after the gather of the recording with no items runs on the empty list, and refuses it."""

    @sl.pipeline
    def twice(audio: Audio) -> Any:  # noqa: ANN401
        long = sl.signal.Spans(op="min_duration", duration_s=1.2)(spans=[sl.audio.Diarize()(audio=audio).turns])
        cut = sl.signal.Crop()(series=audio, spans=long.spans)
        mono = sl.signal.Channels(op="mean")(series=sl.each(cut.clips))
        heard = sl.audio.Diarize()(audio=mono.channels)
        return {"placed": sl.signal.Place()(elements=sl.gather(heard.turns), spans=cut.extents).placed}

    for name, seconds in (("some", 3), ("none", 2)):
        recording(tmp_path / "r" / f"{name}.wav", seconds=seconds)
    results = sl.run(twice, sl.Dataset.files(tmp_path / "r"))
    [(record, failure)] = results.failures
    assert getattr(record, "id", None) == "none.wav" and failure.message == "no element to place"
    assert {n: v == failure for n, v in results.outputs("placed").items()} == {"none.wav": True, "some.wav": False}


def test_a_participant_with_no_item_for_a_second_step_fails_and_says_so(tmp_path: Path) -> None:
    """`gather(by=)` of what a second step gave for each item fails, with its reason, where there is no item."""

    @sl.pipeline
    def joined(audio: Audio) -> Any:  # noqa: ANN401
        long = sl.signal.Spans(op="min_duration", duration_s=1.2)(spans=[sl.audio.Diarize()(audio=audio).turns])
        cut = sl.signal.Crop()(series=audio, spans=long.spans)
        mono = sl.signal.Channels(op="mean")(series=sl.each(cut.clips))
        again = sl.signal.Channels(op="mean")(series=mono.channels)
        return {"joined": sl.signal.Concatenate()(series=sl.gather(again.channels, by="participant")).joined}

    rows = [
        {"id": p, "entities": {"participant": p}, "inputs": {"audio": recording(tmp_path / f"{p}.wav", seconds=s)}}
        for p, s in (("some", 3), ("none", 2))
    ]
    [(group, failure)] = sl.run(joined, sl.Dataset.from_records(rows)).failures
    assert getattr(group, "value", None) == "none" and failure.type == "EmptyList"


def test_gather_joins_the_recordings_of_a_participant(tmp_path: Path) -> None:
    """`gather(by=)` gives one output for each participant, of all their recordings in order."""

    @sl.pipeline
    def joined(audio: Audio) -> Any:  # noqa: ANN401
        turns = sl.audio.Diarize()(audio=audio).turns
        spans = sl.signal.Spans(op="union", label="voice")(spans=sl.gather(turns, by="participant"))
        return {"spans": spans.spans}

    rows = [
        {"id": f"r{i}", "entities": {"participant": p}, "inputs": {"audio": recording(tmp_path / f"{i}.wav")}}
        for i, p in enumerate(["p1", "p2", "p1"])
    ]
    results = sl.run(joined, sl.Dataset.from_records(rows))
    [first, second] = results.groups["participant"]
    assert [first[0].records, second[0].records] == [("r0", "r2"), ("r1",)]
    assert set(results.outputs("spans")) == {"p1", "p2"}


def _with_config(name: str, **given: Any) -> sl.RunConfig:  # noqa: ANN401
    return sl.RunConfig(settings={"pipelines": {name: given}})


def test_a_run_config_with_other_settings_is_refused_however_a_pipeline_is_run(tmp_path: Path) -> None:
    """A plan, a run, a call, and `.map` compare a function, the pipelines in it, and the cases of its routes."""
    audio = recording(tmp_path / "a.wav")
    data = sl.Dataset.from_mapping({"a": {"audio": audio}})

    @sl.pipeline
    def named(audio: Audio, *, label: str = "voice") -> Any:  # noqa: ANN401, ARG001
        return {"voice": sl.audio.diarize(audio).turns}

    @sl.pipeline
    def chosen(audio: Audio) -> Any:  # noqa: ANN401
        found = sl.route(LongEnough()(audio).ok, then=named.with_params(label="other"), audio=audio)
        return {"extents": sl.signal.crop(audio, found.voice).extents}

    assert sl.plan(in_short, data, config=_with_config("in_short", label="voice"))
    assert sl.plan(chosen, data, config=_with_config("named", label="other"))
    for target in (named, chosen):
        with sl.use(config=_with_config("named", label="set")):
            for run in (
                lambda t: sl.plan(t, data),
                lambda t: sl.run(t, data),
                lambda t: t(audio),
                lambda t: t.map(data),
            ):
                with pytest.raises((PipelineError, ApiError), match="named was built with other settings"):
                    run(target)


def test_a_tool_runs_beside_the_settings_of_a_pipeline(tmp_path: Path) -> None:
    """A tool is no pipeline: `.map`, a run, a call, and an evaluation of it take a run config with any settings."""
    audio, tool = recording(tmp_path / "a.wav"), sl.audio.Diarize()
    data = sl.Dataset.from_mapping({"a": {"audio": audio}})
    with sl.use(config=_with_config("speech_pii", pad_s=1.0)):
        assert not tool.map(data).failures and not sl.run(tool, data).failures
        assert tool(audio).turns
        checked = check_robustness({"diarize": tool}, data)
    assert {row.status for row in checked.items if row.recording == "a"} == {"ran"}


def test_a_setting_that_no_run_config_can_hold_is_refused_only_beside_one(tmp_path: Path) -> None:
    """A `range` as a setting plans; a run config with settings of that pipeline is refused, since it cannot agree."""

    @sl.pipeline
    def ranged(audio: Audio, *, seen: Any = range(3)) -> Any:  # noqa: ANN401, ARG001
        return {"turns": sl.audio.diarize(audio).turns}

    data = sl.Dataset.from_mapping({"a": {"audio": recording(tmp_path / "a.wav")}})
    assert sl.plan(ranged, data) and sl.plan(ranged, data, config=_with_config("voice_activity", model="a/b"))
    with pytest.raises(PipelineError, match="ranged was built with other settings .* or reads none"):
        sl.plan(ranged, data, config=_with_config("ranged", seen=[0, 1, 2]))


def test_routes_choose_by_recording(tmp_path: Path) -> None:
    """Two routes in one pipeline, one with a pipeline and one with no other case, each decided for each recording."""

    @sl.pipeline
    def chosen(audio: Audio) -> Any:  # noqa: ANN401
        ok = LongEnough()(audio).ok
        found = sl.route(
            ok, then=who, otherwise=lambda audio: {"turns": sl.audio.Diarize()(audio=audio).turns}, audio=audio
        )
        only = sl.route(ok, then=sl.audio.Diarize().named("only"), audio=audio)
        return {
            "all": sl.signal.Crop()(series=audio, spans=found.turns).extents,
            "long": sl.signal.Crop()(series=audio, spans=only.turns).extents,
        }

    for name, seconds in (("long", 3), ("short", 2)):
        recording(tmp_path / "r" / f"{name}.wav", seconds=seconds)
    results = sl.run(chosen, sl.Dataset.files(tmp_path / "r"))
    assert not results.failures
    ran = {(node, element[0]) for node, element in keys(results)}
    assert {("route/then/who__turns", 0), ("route/otherwise/diarize", 1), ("route_2/then/only", 0)} <= ran
    assert not {("route/then/who__turns", 1), ("route/otherwise/diarize", 0), ("route_2/then/only", 1)} & ran
    assert {n: isinstance(v, Absent) for n, v in results.outputs("long").items()} == {
        "long.wav": False,
        "short.wav": True,
    }


# --- what is refused while a pipeline is written -----------------------------------------------------------------


def _a_step(audio: Any) -> Any:  # noqa: ANN401
    return sl.audio.Diarize()(audio=audio).turns


VALUES: list[Callable[[Any], object]] = [
    bool,
    len,
    list,
    lambda v: v == 1,
    lambda v: v != 1,
    lambda v: v < 1,
    lambda v: v + 1,
    lambda v: 1 - v,
    lambda v: v[0],
    lambda v: 1 in v,
    float,
    lambda v: f"{v}",
]


@pytest.mark.parametrize("python", VALUES)
@pytest.mark.parametrize(
    "of",
    [_a_step, lambda audio: audio, sl.each, LongEnough()],
    ids=["output", "input", "each", "all outputs"],
)
def test_python_that_needs_a_value_is_refused(python: Callable[[Any], object], of: Callable[[Any], Any]) -> None:
    """On a step's output, on an input, and on what `each` marks; the message says what to use."""

    def wrong(audio: Audio) -> Any:  # noqa: ANN401
        python(of(audio))
        return {"turns": _a_step(audio)}

    with pytest.raises(ApiError, match="has no value while a pipeline is written; use route") as refused:
        _planned(wrong)
    assert "function_pipeline_test.py, line " in str(refused.value)


def test_a_value_is_printed_as_what_it_is(capsys: pytest.CaptureFixture[str]) -> None:
    """`print` on an input, a step's output, and all its outputs shows the name, and no value."""

    def shown(audio: Audio) -> Any:  # noqa: ANN401
        found = sl.audio.diarize(audio)
        print(audio, found.turns, found, sep="\n")
        return {"turns": found.turns}

    sl.pipeline(shown).write()
    said = capsys.readouterr().out.splitlines()
    assert said == ["the input 'audio'", "a step's output (diarize.turns)", "all that diarize gave (.turns)"]


def test_a_property_of_a_value_is_refused_with_what_to_use() -> None:
    """It is known only when the pipeline runs."""

    def wrong(audio: Audio) -> Any:  # noqa: ANN401
        return {"x": sl.signal.Resample(target_rate=int(audio.sampling_rate))(series=audio).series}

    with pytest.raises(ApiError, match="'sampling_rate' is not known while .*; give the value to a tool") as refused:
        _planned(wrong)
    assert refused.value.envelope.code == "step_value"


def _of_two_lists(audio: Any) -> Any:  # noqa: ANN401
    first, second = _crop(audio), _crop(audio)
    return _at(sl.each(first.clips), _a_step(sl.each(second.clips))).extents


def _united(audio: Any) -> Any:  # noqa: ANN401
    return {"spans": sl.signal.Spans(op="union")(spans=[_a_step(audio)]).spans}


MISTAKES: dict[str, tuple[Callable[[Any], Any], str]] = {
    "type": (lambda a: {"x": _a_step(_a_step(a))}, "'audio' of audio.diarize takes Audio, not Intervals"),
    "list": (lambda a: {"x": _a_step(_crop(a).clips)}, r"takes Audio, not list\[Audio\]; use each"),
    "member": (
        lambda a: {"x": sl.signal.Spans(op="union")(spans=[a]).spans},
        r"'spans' of signal.spans takes Intervals, not Audio",
    ),
    "mixed": (
        lambda a: {"x": sl.signal.Spans(op="union")(spans=[_a_step(a), "b"]).spans},
        "mixes steps' outputs and others",
    ),
    "no output": (lambda a: {"x": sl.audio.Diarize()(audio=a).turn}, "diarize has no output 'turn'; .*mean 'turns'"),
    "each of an item": (lambda a: {"x": _a_step(sl.each(_a_step(a)))}, "takes a list, and .* is a Intervals"),
    "each of an input": (lambda a: {"x": _a_step(sl.each(a))}, "of the input 'audio' is not run yet"),
    "items of two lists": (lambda a: {"x": _of_two_lists(a)}, "reads the items of two lists"),
    "each of an item's list": (
        lambda a: {"x": _a_step(sl.each(_at(sl.each(_crop(a).clips), _a_step(a)).clips))},
        "a list for each item of another, is not run yet",
    ),
    "two steps an item": (lambda a: {"x": _paired(a).extents}, "reads several steps' outputs for each item"),
    "each of a value": (lambda a: {"x": _a_step(sl.each([1]))}, "takes what a step gave, not a plain list"),
    "gather of one": (
        lambda a: {"x": sl.signal.Spans(op="union")(spans=sl.gather(_a_step(a))).spans},
        "is one value of a recording",
    ),
    "two ways to gather": (
        lambda a: {"x": sl.signal.Place()(**_joined_twice(a)).placed},
        r"joined in different ways, by \['None', 'participant'\]",
    ),
    "map": (lambda a: {"x": sl.audio.Diarize().map(a)}, "map runs over a dataset"),
    "map of a pipeline": (lambda a: {"x": prepared.map(a)}, "prepared: .map runs over a dataset"),
    "nothing": (_a_step, "return its outputs by name"),
    "empty": (lambda a: {}, "return its outputs by name"),
    "outputs": (lambda a: sl.audio.Diarize()(audio=a), "return its outputs by name"),
    "taken name": (lambda a: {"given": _a_step(a)}, "a result already has 'given'"),
    "taken method": (lambda a: {"lineage": _a_step(a)}, "a result already has 'lineage'"),
    "bad name": (lambda a: {"a b": _a_step(a)}, "cannot be named 'a b'"),
    "plain output": (lambda a: {"x": 3}, "output 'x' is not what a step gave, but 3"),
    "input output": (lambda a: {"x": a}, "output 'x' is the input 'audio'"),
    "item output": (lambda a: {"x": _a_step(sl.each(_crop(a).clips))}, "output 'x' is one for each item"),
    "route output": (
        lambda a: {"x": _routed(a)},
        r"output 'x' is a step's output \(route.turns\).* give it to a step",
    ),
    "route member": (
        lambda a: {"x": sl.signal.Spans(op="union")(spans=[_routed(a)]).spans},
        "a route's output in a list is not run yet",
    ),
    "list in a case": (
        lambda a: {"x": sl.route(LongEnough()(a).ok, then=_united, audio=a).spans},
        "a list of steps' outputs are not run yet inside a route's case",
    ),
    "gate": (
        lambda a: {"x": sl.route(_a_step(a), then=sl.audio.Diarize(), audio=a).turns},
        "decided by a bool, and .* is a Intervals",
    ),
    "cases": (
        lambda a: {"x": sl.route(LongEnough()(a).ok, then=sl.audio.Diarize(), otherwise=prepared, audio=a).turns},
        "give the same outputs",
    ),
}


@pytest.mark.parametrize("mistake", MISTAKES)
def test_a_mistake_is_refused_with_what_to_do(mistake: str) -> None:
    """Before anything is planned or read."""
    body, said = MISTAKES[mistake]

    def wrong(audio: Audio) -> Any:  # noqa: ANN401
        return body(audio)

    with pytest.raises(ApiError, match=said) as refused:
        _planned(wrong)
    assert refused.value.envelope.code == "invalid_pipeline"


def test_a_mistake_names_the_line_of_the_inner_pipeline() -> None:
    """The line is that of the function that made it, wherever it is called from."""

    @sl.pipeline
    def inner(audio: Audio) -> Any:  # noqa: ANN401
        return {"turns": sl.audio.Diarize()(audio=sl.audio.Diarize()(audio=audio).turns).turns}

    def outer(audio: Audio) -> Any:  # noqa: ANN401
        return {"turns": inner(audio).turns}

    line = inner.function.__code__.co_firstlineno + 2
    with pytest.raises(ApiError, match=rf"^function_pipeline_test\.py, line {line}, in inner: input 'audio'"):
        _planned(outer)


def test_each_part_of_the_draft_says_so() -> None:
    """`help` of each name an author uses starts with it."""
    for part in (sl.pipeline, sl.each, sl.gather, sl.route):
        assert str(part.__doc__).startswith("DRAFT")


def test_an_error_of_the_function_itself_is_raised_as_it_is() -> None:
    """A mistake that is not about the pipeline keeps its type and its traceback."""

    def wrong(audio: Audio) -> Any:  # noqa: ANN401, ARG001
        raise ZeroDivisionError("mine")

    with pytest.raises(ZeroDivisionError, match="mine"):
        _planned(wrong)


def test_a_definition_is_checked_when_it_is_made() -> None:
    """Inputs have types and no defaults, and each input and setting is named."""

    def untyped(audio) -> Any:  # type: ignore[no-untyped-def]  # noqa: ANN001, ANN401
        return audio

    def unknown(audio: int) -> Any:  # noqa: ANN401
        return audio

    def optional(audio: Audio = None) -> Any:  # type: ignore[assignment]  # noqa: ANN401, RUF013
        return audio

    def many(*audio: Audio) -> Any:  # noqa: ANN401
        return audio

    said: dict[Callable[..., Any], str] = {
        untyped: "input 'audio' needs a type",
        unknown: "input 'audio': no input or output of a tool has the type",
        optional: "input 'audio' has a default",
        many: "name each input and setting",
    }
    for function, message in said.items():
        with pytest.raises(ApiError, match=message):
            sl.pipeline(function)


def test_a_mark_outside_a_pipeline_is_refused(tmp_path: Path) -> None:
    """`route`, `each` and `gather` say that they are used inside a pipeline, or are no value for a tool."""
    with pytest.raises(ValueError, match="inside a pipeline"):
        sl.route(True, then=who)
    with pytest.raises(ApiError, match="got Marked"):
        sl.audio.Diarize()(audio=sl.each([recording(tmp_path / "a.wav")]))


@pytest.mark.parametrize("name", ["asr-large", "a b", "", "a/b"])
def test_a_step_name_that_cannot_be_used_is_refused_at_once(name: str) -> None:
    """By `named`, not when the pipeline is planned."""
    with pytest.raises(ApiError, match="a step cannot be named"):
        sl.audio.Diarize().named(name)


def test_a_result_shows_its_outputs_and_compares(tmp_path: Path) -> None:
    """Its text names the step of each output, and two calls on one file are equal."""
    path = recording(tmp_path / "talk.wav")
    first, result = who(path), who(path)
    assert "origins={'turns': Origin(step='turns'" in repr(result)
    assert (first.entry, result) == (result.entry, who(path))


@pytest.mark.parametrize("none", [False, True], ids=["left-out", "none"])
def test_a_step_may_leave_out_an_input(none: bool, tmp_path: Path) -> None:
    """A step without an input that may be left out runs without it, as the call outside does."""

    @sl.pipeline
    def agreed(primary: Transcript, secondary: Transcript) -> Any:  # noqa: ANN401
        rest = (None,) if none else ()
        return {"recording": sl.metrics.asr_agreement(primary, secondary, *rest).recording}

    said = [Transcript(segments=(TranscriptNode(text=text),)) for text in ("a b", "a c")]
    result = agreed(said[0], said[1])
    assert result.recording == sl.metrics.asr_agreement(said[0], said[1]).recording
    assert result.lineage("recording").nodes


def test_a_pipeline_input_that_every_step_can_do_without_may_be_none(tmp_path: Path) -> None:
    """An input declared `T | None` may be given None, and a record may lack it."""

    @sl.pipeline
    def agreed(primary: Transcript, secondary: Transcript, spans: Intervals | None) -> Any:  # noqa: ANN401
        return {"recording": sl.metrics.asr_agreement(primary, secondary, spans).recording}

    said = [Transcript(segments=(TranscriptNode(text=text),)) for text in ("a b", "a c")]
    want = sl.metrics.asr_agreement(said[0], said[1]).recording
    assert agreed(said[0], said[1], None).recording == want
    records = [{"id": "r", "inputs": {"primary": said[0], "secondary": said[1]}}]
    assert set(sl.run(agreed, sl.Dataset.from_records(records)).outputs("recording")) == {"r"}


def _words(*texts: str) -> list[Transcript]:
    return [Transcript(segments=(TranscriptNode(text=text),)) for text in texts]


def test_an_input_declared_required_is_required_of_every_record() -> None:
    """A record without it is refused, though every step that reads it could do without."""

    @sl.pipeline
    def agreed(primary: Transcript, secondary: Transcript, spans: Intervals) -> Any:  # noqa: ANN401
        return {"recording": sl.metrics.asr_agreement(primary, secondary, spans).recording}

    said = _words("a b", "a c")
    records = [{"id": "r", "inputs": {"primary": said[0], "secondary": said[1]}}]
    with pytest.raises(ValueError, match="no input 'spans'"):
        sl.run(agreed, sl.Dataset.from_records(records))


def test_an_optional_input_that_a_step_needs_is_refused_when_planned() -> None:
    """Also where the step is in a pipeline inside, or reads it in a list; the message names input, step and port."""

    @sl.pipeline
    def needs(primary: Transcript | None, secondary: Transcript) -> Any:  # noqa: ANN401
        return {"recording": sl.metrics.asr_agreement(primary, secondary).recording}  # type: ignore[arg-type]

    @sl.pipeline
    def inner(primary: Transcript, secondary: Transcript) -> Any:  # noqa: ANN401
        return {"recording": sl.metrics.asr_agreement(primary, secondary).recording}

    @sl.pipeline
    def outer(primary: Transcript | None, secondary: Transcript) -> Any:  # noqa: ANN401
        return {"recording": inner(primary, secondary)["recording"]}

    @sl.pipeline
    def declares(primary: Transcript | None, secondary: Transcript) -> Any:  # noqa: ANN401
        return {"recording": sl.metrics.asr_agreement(primary, secondary).recording}  # type: ignore[arg-type]

    @sl.pipeline
    def given(primary: Transcript, secondary: Transcript) -> Any:  # noqa: ANN401
        return {"recording": declares(primary, secondary)["recording"]}

    records = sl.Dataset.from_records([{"id": "r", "inputs": {}}])
    said = "input 'primary' may be left out, and {} needs it at {} 'primary'"
    for pipeline, who, where in (
        (needs, "step 'asr_agreement'", "port"),
        (outer, "pipeline 'inner'", "input"),
        (given, "step '.*asr_agreement'", "port"),
    ):
        with pytest.raises(ApiError, match=said.format(who, where)):
            sl.plan(pipeline, records)


def _agreement(primary: Any, secondary: Any, spans: Any) -> dict[str, Any]:  # noqa: ANN401
    return {"recording": sl.metrics.asr_agreement(primary, secondary, spans).recording}


def _chosen_in_a_helper(primary: Any, secondary: Any, spans: Any) -> dict[str, Any]:  # noqa: ANN401
    return _agreement(primary, secondary if spans is not None else primary, spans)


def _chosen_by_alias(primary: Any, secondary: Any, spans: Any) -> dict[str, Any]:  # noqa: ANN401
    held = spans
    return _agreement(primary, primary if held is None else secondary, spans)


def _chosen_by_match(primary: Any, secondary: Any, spans: Any) -> dict[str, Any]:  # noqa: ANN401
    match spans:
        case None:
            secondary = primary
    return _agreement(primary, secondary, spans)


def _chosen_by_exec(primary: Any, secondary: Any, spans: Any) -> dict[str, Any]:  # noqa: ANN401
    held: dict[str, Any] = {"a": secondary, "b": primary, "spans": spans}
    exec("if spans is None: a = b", held)  # noqa: S102 - code with no source
    return _agreement(primary, held["a"], spans)


def _raising(primary: Any, secondary: Any, spans: Any) -> dict[str, Any]:  # noqa: ANN401
    if spans is None:
        raise KeyError("no spans")
    return _agreement(primary, secondary, spans)


@sl.pipeline
def _branching(primary: Transcript, secondary: Transcript, spans: Intervals | None) -> Any:  # noqa: ANN401
    return _chosen_by_alias(primary, secondary, spans)


def _chosen_inside(primary: Any, secondary: Any, spans: Any) -> dict[str, Any]:  # noqa: ANN401
    return {"recording": _branching(primary, secondary, spans).recording}


def _taking(body: Callable[..., Any]) -> FunctionPipeline:
    """Return `body` as a pipeline whose `spans` may be left out."""

    @sl.pipeline
    def agreed(primary: Transcript, secondary: Transcript, spans: Intervals | None) -> Any:  # noqa: ANN401
        return body(primary, secondary, spans)

    return agreed


@pytest.mark.parametrize(
    "body",
    [_chosen_in_a_helper, _chosen_by_alias, _chosen_by_match, _chosen_by_exec, _raising, _chosen_inside],
)
def test_steps_that_depend_on_whether_an_optional_input_is_given_are_refused(body: Callable[..., Any]) -> None:
    """However the function asks, since it is written once for all records."""
    with pytest.raises(ApiError, match="input 'spans' may be left out.*give 'spans' to the tool"):
        _taking(body).write()


def test_a_decorator_that_fills_in_an_optional_input_is_refused() -> None:
    """The function behind `functools.wraps` is traced as it is called."""

    def filled(function: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(function)
        def wrapped(primary: Any, secondary: Any, spans: Any) -> Any:  # noqa: ANN401
            return function(primary, primary if spans is None else secondary, spans)

        return wrapped

    with pytest.raises(ApiError, match="input 'spans' may be left out.*'secondary' of step"):
        _taking(filled(_agreement)).write()


@pytest.mark.parametrize(
    "written",
    ["spans == None", "None != spans", "spans", "not spans", "1 if spans else 2"],
)
def test_a_value_of_an_optional_input_is_not_there_to_test(written: str) -> None:
    """An input has no value while the function runs."""

    def body(primary: Any, secondary: Any, spans: Any) -> dict[str, Any]:  # noqa: ANN401
        eval(written, {"spans": spans}) and None  # noqa: S307 - the test under test
        return _agreement(primary, secondary, spans)

    with pytest.raises(ApiError, match="input 'spans'"):
        _taking(body).write()


def test_steps_that_depend_on_two_optional_inputs_together_are_refused() -> None:
    """Each alone changes nothing; both left out do."""

    @sl.pipeline
    def agreed(primary: Transcript, secondary: Transcript, first: Intervals | None, second: Intervals | None) -> Any:  # noqa: ANN401
        other = primary if first is None and second is None else secondary
        return {
            "a": sl.metrics.asr_agreement(primary, other, first).recording,
            "b": sl.metrics.asr_agreement(primary, secondary, second).recording,
        }

    with pytest.raises(ApiError, match="inputs 'first' and 'second' may be left out"):
        agreed.write()


def test_a_test_for_none_of_something_else_is_allowed() -> None:
    """A setting from outside, an inner function's own parameter of the input's name, and a value made anew."""
    held = None

    def body(primary: Any, secondary: Any, spans: Any) -> dict[str, Any]:  # noqa: ANN401
        def other(spans: Any) -> Any:  # noqa: ANN401
            return primary if spans is None else spans

        chosen = _words("a c")[0] if held is None else secondary
        return _agreement(primary, other(chosen), spans)

    assert _taking(body).write().graph.optional == ("spans",)


def test_a_pipeline_inside_may_be_given_an_optional_input() -> None:
    """One that only gives it to a step is written the same with and without it."""
    inner = _taking(_agreement)

    def body(primary: Any, secondary: Any, spans: Any) -> dict[str, Any]:  # noqa: ANN401
        return {"recording": inner(primary, secondary, spans).recording}

    assert _taking(body).write().graph.optional == ("spans",)


@pytest.mark.parametrize(("optional", "times"), [(0, 1), (1, 2), (2, 4)])
def test_a_pipeline_is_traced_once_more_for_each_way_of_leaving_inputs_out(optional: int, times: int) -> None:
    """Once where no input may be left out; else also without each, and without all."""
    traced: list[None] = []
    kinds = [Intervals | None] * optional + [Intervals] * (2 - optional)

    def agreed(primary: Transcript, first: Any, second: Any) -> Any:  # noqa: ANN401
        traced.append(None)
        return {
            "a": sl.metrics.asr_agreement(primary, primary, first).recording,
            "b": sl.metrics.asr_agreement(primary, primary, second).recording,
        }

    agreed.__annotations__.update(first=kinds[0], second=kinds[1])
    sl.pipeline(agreed).write()
    assert len(traced) == times


def test_a_pipeline_is_described_and_listed_with_what_may_be_left_out() -> None:
    """As a tool is: not in `required`, and said first in its description."""
    said = sl.describe(_taking(_agreement))["inputs"]
    assert said["required"] == ["primary", "secondary"]
    assert said["properties"]["spans"]["description"].startswith("May be left out. ")
    assert not said["properties"]["primary"]["description"].startswith("May be left out.")


def test_a_pipeline_may_default_an_optional_input_to_none() -> None:
    """It is then called as a tool is, without the input; another default is still refused."""

    @sl.pipeline
    def agreed(primary: Transcript, secondary: Transcript, spans: Intervals | None = None) -> Any:  # noqa: ANN401
        return {"recording": sl.metrics.asr_agreement(primary, secondary, spans).recording}

    said = _words("a b", "a c")
    want = sl.metrics.asr_agreement(said[0], said[1]).recording
    assert agreed(said[0], said[1]).recording == want
    with pytest.raises(ApiError, match="has a default"):

        @sl.pipeline
        def numbered(primary: Transcript, spans: Intervals | None = 3) -> Any:  # type: ignore[assignment]  # noqa: ANN401
            return {}


def test_a_list_holds_the_inputs_beside_what_steps_gave(tmp_path: Path) -> None:
    """A list of inputs and a step's output keeps its order, and holds each recording's own."""

    @sl.pipeline
    def compared(audio: Audio) -> Any:  # noqa: ANN401
        low = sl.signal.Filter(kind="lowpass", cutoff_hz=(1000.0,))(series=audio).filtered
        return {"joined": sl.signal.Concatenate()(series=[low, audio, low]).joined}

    for name, seconds in (("a", 2), ("b", 3)):
        recording(tmp_path / "r" / f"{name}.wav", seconds=seconds)
    found = sl.run(compared, sl.Dataset.files(tmp_path / "r")).outputs("joined")
    for name in ("a.wav", "b.wav"):
        path = tmp_path / "r" / name
        low = sl.signal.Filter(kind="lowpass", cutoff_hz=(1000.0,))(series=path).filtered
        want = sl.signal.Concatenate()(series=[low, path, low]).joined
        assert found[name] == want, name


def test_an_optional_input_reaches_a_route(tmp_path: Path) -> None:
    """A case of a route reads it where its step can do without it, and a record that lacks it runs."""

    def agree(primary: Any, spans: Any) -> dict[str, Any]:  # noqa: ANN401
        return {"recording": sl.metrics.asr_agreement(primary, primary, spans).recording}

    @sl.pipeline
    def chosen(audio: Audio, primary: Transcript, spans: Intervals | None) -> Any:  # noqa: ANN401
        sl.route(LongEnough()(audio).ok, then=agree, primary=primary, spans=spans)
        return {"turns": sl.audio.Diarize()(audio=audio).turns}

    [route] = [n for n in chosen.write().graph.nodes if n.id == "route"]
    [case] = getattr(route, "cases")  # noqa: B009 - a route node
    assert len(case.graph.optional) == 1
    record = {"audio": recording(tmp_path / "a.wav"), "primary": _words("a b")[0]}
    results = sl.run(chosen, sl.Dataset.from_records([{"id": "r", "inputs": record}]))
    assert set(results.outputs("turns")) == {"r"} and not results.failures
