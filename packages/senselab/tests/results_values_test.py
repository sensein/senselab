"""An output is of one type however it is read: from a call, a loop over a run, or `ResultSet.outputs`."""

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Record
from senselab_core.kernel.declare import UnknownTask
from senselab_core.kernel.embedding_groups import EmbeddingGroups
from senselab_core.kernel.results import Embedding, Intervals, Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import Span
from senselab_core.kernel.wire import from_wire_form, json_form, wire_form
from senselab_core.runtime.call import packaged
from senselab_core.runtime.execution.executor import EntryAddress, FaultRecord
from senselab_core.runtime.execution.outputs import OutputTypeMismatch
from senselab_core.runtime.execution.results import NotRun, Output, ResultSet, read_results
from senselab_core.runtime.execution.run import Run
from senselab_core.testing.undeclared import without_tasks

import senselab as sl

pytestmark = pytest.mark.logic

S = 1_000_000_000


def _spoken(record: str, text: str) -> dict[str, Any]:
    """Return the inputs of `text.turns` for a recording in which A says `text`."""
    span = Span(start_ns=0, end_ns=2 * S, clock_id=record)
    segment = TranscriptNode(text=text, span=span, children=(TranscriptNode(text=text, span=span),))
    speakers = Intervals(start_ns=[0], end_ns=[2 * S], label=["A"], clock_id=record, time_step_ns=1)
    return {"transcript": Transcript(segments=(segment,), extent=span, time_step_ns=1), "speakers": speakers}


def _tones(folder: Path) -> list[str]:
    """Write three short stereo recordings; return their paths."""
    paths = [str(folder / f"{n}.wav") for n in range(3)]
    for n, path in enumerate(paths):
        soundfile.write(path, numpy.random.default_rng(n).normal(0, 0.1, (400, 2)), 16_000, subtype="PCM_16")
    return paths


@pytest.fixture(autouse=True)
def store(tmp_path: Path) -> Any:  # noqa: ANN401 - a generator
    """The results of every test are here."""
    with sl.use(store=tmp_path / "store"):
        yield


def _again(results: ResultSet) -> ResultSet:
    """Return `results` as another process reads them, from the run's folder and the store."""
    assert isinstance(results.run, Run)
    return Run(results.run.run_dir).results()


def _check_alike(results: ResultSet, singles: Mapping[str, Mapping[str, object]], types: Mapping[str, type]) -> None:
    """Assert that each way to read a run gives what the single calls `singles` gave, of `types`."""
    for given in (results, _again(results)):
        looped = {record.id: output for record, output in given}
        for port, kind in types.items():
            read = given.outputs(port)
            assert list(read) == list(singles) and len(read) == len(singles)
            for record, single in singles.items():
                output = looped[record]
                assert isinstance(output, Output)
                assert type(single[port]) is type(read[record]) is type(output.outputs[port]) is kind
                assert json_form(read[record]) == json_form(single[port])
                assert output.outputs[port] is given.outputs(port)[record]


def test_a_transcript_and_a_table_are_read_as_a_call_gives_them() -> None:
    """`text.turns` gives both."""
    inputs = {name: _spoken(name, text) for name, text in {"a": "hello", "b": "you"}.items()}
    results = sl.text.Turns().map(sl.Dataset.from_records([{"id": n, "inputs": i} for n, i in inputs.items()]))
    singles = {name: sl.text.Turns()(**given).outputs for name, given in inputs.items()}
    _check_alike(results, singles, {"transcript": Transcript, "turns": Intervals})
    assert [row["record"] for row in results.table("turns")] == ["a", "b"]


def test_sound_is_read_as_a_call_gives_it(tmp_path: Path) -> None:
    """Its samples and its clock are the same."""
    paths = {str(n): path for n, path in enumerate(_tones(tmp_path))}
    mean = sl.signal.Channels(op="mean")
    results = mean.map(sl.Dataset.from_records([{"id": n, "inputs": {"series": p}} for n, p in paths.items()]))
    singles = {name: mean(path).outputs for name, path in paths.items()}
    _check_alike(results, singles, {"channels": Audio})
    for name, sound in _again(results).outputs("channels").items():
        single = singles[name]["channels"]
        assert isinstance(sound, Audio) and isinstance(single, Audio)
        assert (sound.identity, sound.anchor) == (single.identity, single.anchor)
        numpy.testing.assert_array_equal(sound.read(), single.read())


def test_a_group_and_all_records_give_values_too() -> None:
    """An output made for a group or once is of its type, and so is it in `groups` and `shared`."""
    pipeline = sl.Pipeline("voices")
    given: dict[str, Any] = {
        port: pipeline.map(pipeline.input(port, "list[Embedding]")) for port in ("embedding", "centre")
    }
    centred = pipeline.add(sl.audio.EmbeddingCentre(), **given).out.centred
    grouped = pipeline.add(sl.signal.GroupEmbeddings(band=(0.4, 0.6)), embeddings=centred, over="family")
    mean = pipeline.add(sl.audio.EmbeddingMean(), embeddings=pipeline.gather(centred))
    pipeline.output(groups=grouped.out.groups, mean=mean.out.mean)
    zero = Embedding(vector=[0.1, 0.1], space="s")
    held = {"a": Embedding(vector=[1.0, 0.0], space="s"), "b": Embedding(vector=[0.0, 1.0], space="s")}
    rows = [{"id": n, "entities": {"family": "f"}, "inputs": {"embedding": v, "centre": zero}} for n, v in held.items()]
    results = sl.run(pipeline, sl.Dataset.from_records(rows))
    for read in (results, _again(results)):
        [(_, group)], once = read.groups["family"], read.shared["mean"]
        assert isinstance(group, Output) and isinstance(once, Output)
        assert isinstance(read.outputs("groups")["f"], EmbeddingGroups)
        assert group.outputs["groups"] is read.outputs("groups")["f"]
        assert isinstance(read.outputs("mean")["all records"], Embedding)
        assert once.outputs["mean"] is read.outputs("mean")["all records"]


@pytest.fixture
def run(tmp_path: Path) -> Run:
    """A run that gave a sound for each of three recordings."""
    made = sl.signal.Channels(op="mean").map(
        sl.Dataset.from_records([{"id": n, "inputs": {"series": p}} for n, p in zip("abc", _tones(tmp_path))])
    )
    assert isinstance(made.run, Run)
    return made.run


@pytest.mark.parametrize("renamed", [None, "signal.pad"])
def test_results_are_read_where_a_task_is_not_declared(tmp_path: Path, renamed: str | None) -> None:
    """A task of a colleague's, or one a later release renamed, keeps nothing of its run from being read."""
    pipeline = sl.Pipeline("cut")
    mono = pipeline.add(sl.signal.Channels(op="mean"), series=pipeline.map(pipeline.input("series", "list[Audio]"))).out
    pipeline.output(
        channels=mono.channels, windows=pipeline.add(sl.signal.Windows(length_s=0.01), series=mono.channels).out.windows
    )
    results = sl.run(
        pipeline, sl.Dataset.from_records([{"id": p[-5], "inputs": {"series": p}} for p in _tones(tmp_path)])
    )

    def read() -> tuple[object, ...]:
        given = _again(results)
        forms = {port: dict(given.json_forms(port)) for port in ("channels", "windows")}
        looped = [(r.id, isinstance(o, Output) and {k: type(v) for k, v in o.outputs.items()}) for r, o in given]
        return forms, looped, given.table("windows"), given.failures, given.left_out

    known = read()
    with without_tasks("signal.channels", "signal.windows", renamed=renamed):
        with pytest.raises(UnknownTask):
            packaged().registry.spec("signal.windows")
        assert read() == known


def _reads(form: Callable[[], object]) -> tuple[list[EntryAddress], Callable[[EntryAddress, str], Any]]:
    """Return the entries read so far and a reader of the store that gives `form` as each output."""
    reads: list[EntryAddress] = []

    def read(entry: EntryAddress, _: str) -> Mapping[str, object]:
        reads.append(entry)
        return {"channels": form()}

    return reads, read


@pytest.mark.parametrize(("form", "says"), [("audio@5.0", "groups"), ("mine@1.0", "no wire format reads 'mine@1.0'")])
def test_a_value_is_read_and_decoded_when_it_is_asked_for(run: Run, form: str, says: str) -> None:
    """Asking for the output of a run reads nothing, and a form that cannot be read is refused only where it is read."""
    sound = wire_form(Audio.from_array(numpy.zeros((1, 4), numpy.float32), 16_000))
    forms = iter([sound, {"format": form}, sound])
    reads, read = _reads(lambda: next(forms))
    results = read_results(run.plan, run.events(), read)
    sounds = results.outputs("channels")
    assert list(sounds) == ["a", "b", "c"] and repr(sounds) == "<output 'channels' of 3: 'a', 'b', 'c'>" and not reads
    assert sounds["a"] is sounds["a"] and len(reads) == 1
    assert all(isinstance(given, Output) for _, given in results) and len(reads) == len(sounds)
    with pytest.raises(OutputTypeMismatch, match=f"(?s)'channels' of 'signal.channels' for record 'b' .*{says}"):
        sounds["b"]
    assert isinstance(sounds["c"], Audio)
    with pytest.raises(KeyError, match="'d'"):
        sounds["d"]


def test_an_absence_and_a_fault_are_what_they_are(run: Run) -> None:
    """A stored `Absent` is one in each way to read it, and a record that failed has its fault."""
    silent = Absent(cause_class="content", cause="no-speech")
    results = read_results(run.plan, run.events(), _reads(lambda: wire_form(silent))[1])
    [(_, first), *_] = results
    assert isinstance(first, Output) and first.outputs["channels"] == silent
    assert results.outputs("channels") == dict.fromkeys("abc", silent)
    lost = read_results(run.plan, run.events(), lambda *_: None).outputs("channels")
    assert all(isinstance(fault, FaultRecord) and fault.type == "MissingOutput" for fault in lost.values())


def test_the_json_forms_are_json_that_reads_back(run: Run) -> None:
    """Each is keyed as `outputs` keys it; a fault, or a record that did not run, stands in there too."""
    forms = run.results().json_forms("channels")
    for name, form in forms.items():
        back = from_wire_form(json.loads(json.dumps(form)))
        assert isinstance(back, Audio)
        assert back.identity == run.results().outputs("channels")[name].identity  # type: ignore[attr-defined]
    stopped = ResultSet([(Record(id="a"), NotRun("cancelled")), (Record(id="b"), Output({"n": numpy.float64(0.5)}))])
    assert stopped.json_forms("n") == {"a": NotRun("cancelled"), "b": 0.5}
