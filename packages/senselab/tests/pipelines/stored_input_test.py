"""A record that names an output of a stored result: its worker reads the store, and its lineage goes on behind it."""

import json
import re
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast

import pytest
from senselab.evaluation import compare
from senselab.evaluation.plausibility import duration_s
from senselab_core.kernel import prov
from senselab_core.kernel.dataset import Dataset, Record, StoredInput
from senselab_core.runtime.call import InputUnreadable
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.events import terminal_events
from senselab_core.runtime.execution.portable import EXTERNAL_ATTRIBUTE
from senselab_core.runtime.execution.provenance_check import check_provenance
from senselab_core.runtime.execution.results import Output, ResultSet
from senselab_core.runtime.execution.run import InputsUnavailable
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.synth_video import synth_video
from stubbed_fixture import stubbed

import senselab as sl

pytestmark = pytest.mark.contract
STUBS = {("multimodal.demux", "pyav"): "stub_demux_fixture"}
"""The worker that stands in for each backend, in this process."""
MARK = "the same content was first made from"
"""What a lineage says of a value whose own history the asker does not know."""


@pytest.fixture(autouse=True)
def stub_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Take a video's sound with the stub in this environment, with a store and a cache of its own."""
    with stubbed(STUBS, tmp_path, monkeypatch):
        yield


def _sound(tmp_path: Path, stream: int | None = None, names: tuple[str, ...] = ("a", "b")) -> ResultSet:
    """Return the sounds of made videos `names`: equal for every `stream`, each stored by itself."""
    videos = {n: {"video": tmp_path / f"{n}.avi"} for n in names}
    for frames, given in enumerate(videos.values(), start=12):
        synth_video(given["video"], frames=frames)
    return sl.run(sl.multimodal.Demux(stream=stream), sl.Dataset.from_mapping(videos))


def _stored(results: ResultSet, port: str) -> RecordSet:
    """Return a dataset whose records name output `port` of `results`."""
    return RecordSet([Record(id=r.id, inputs={"x": _names(o, port)}) for r, o in results])


def _names(output: object, port: str) -> StoredInput:
    assert isinstance(output, Output)
    entry = output.entries[port]
    return StoredInput(
        checksum=entry.checksum, fingerprint=entry.fingerprint, outputs=output.identities[port], port=port
    )


def _held(results: ResultSet, port: str) -> Dataset:
    return sl.Dataset.from_mapping({r.id: {"x": o.outputs[port]} for r, o in results if isinstance(o, Output)})


def _resampled(records: Dataset, rate: int = 16000) -> ResultSet:
    results = sl.run(sl.signal.Resample(target_rate=rate), records)
    assert not results.failures
    assert check_provenance(_folder(results)).problems == ()
    return results


def _twice(records: Dataset) -> ResultSet:
    pipeline = sl.Pipeline("twice")
    first = pipeline.add(sl.signal.Resample(target_rate=8000), series=pipeline.input("x", "Audio"))
    pipeline.output(series=pipeline.add(sl.signal.Resample(target_rate=16000), series=first.out.series).out.series)
    results = sl.run(pipeline, records)
    assert not results.failures
    return results


def _port(results: ResultSet) -> str:
    return next(iter(_made(results).outputs))


def _said(results: ResultSet, record: str = "a") -> str:
    return str(results.lineage(_port(results), record))


def _folder(results: ResultSet) -> Path:
    assert results.run is not None
    return results.run.run_dir


def _made(results: ResultSet, row: int = 0) -> Output:
    output = results[row][1]
    assert isinstance(output, Output)
    return output


def _entry_of(results: ResultSet, tmp_path: Path) -> Path:
    """Return the folder of the entry of the first record's sound."""
    [folder] = (tmp_path / "store").glob(f"results@*/*/{_made(results).entries['audio'].checksum}")
    return folder


def _served(results: ResultSet) -> set[str]:
    assert results.run is not None
    return {e.kind for e in terminal_events(results.run.events(own=True)).values()}


def test_a_worker_reads_a_stored_input_from_the_store(tmp_path: Path) -> None:
    """The run folder holds no copy of the sound, and the lineage goes on to the video."""
    sound = _sound(tmp_path)
    results = _resampled(_stored(sound, "audio"))
    assert not list((_folder(results) / "private").rglob("inputs/*"))
    said = _said(results)
    assert "multimodal.demux" in said
    assert MARK in said
    assert "not recorded" not in said


@pytest.mark.parametrize("first", ["stored", "held"])
def test_a_stored_and_a_held_value_share_an_entry(tmp_path: Path, first: str) -> None:
    """Either serves the other, and only the run that was given the stored output leads back to it."""
    sound = _sound(tmp_path)
    given: dict[str, Dataset] = {"stored": _stored(sound, "audio"), "held": _held(sound, "audio")}
    second = "held" if first == "stored" else "stored"
    ran = {first: _resampled(given[first])}
    before = _said(ran[first])
    ran[second] = _resampled(given[second], 16000)
    assert _served(ran[second]) == {"cache_hit"}
    assert _made(ran["stored"]).entries == _made(ran["held"]).entries
    assert ("multimodal.demux" in before) == (first == "stored")
    assert "multimodal.demux" in _said(ran[second])


def test_two_origins_of_one_content_stay_apart(tmp_path: Path) -> None:
    """Two records of equal sound share a key, and each names the result it was given."""
    one, two = _sound(tmp_path, names=("a",)), _sound(tmp_path, stream=0, names=("a",))
    first, second = _names(_made(one), "audio"), _names(_made(two), "audio")
    assert first != second
    results = _resampled(RecordSet([Record(id="a", inputs={"x": first}), Record(id="b", inputs={"x": second})]))
    assert _made(results).entries == _made(results, 1).entries
    for record, given in (("a", first), ("b", second)):
        assert f"entry {given.checksum.removeprefix('python-')[:12]}" in _said(results, record)


@pytest.mark.parametrize("ran", [_resampled, _twice])
def test_a_later_run_of_equal_sound_does_not_give_its_origin_to_an_earlier_one(
    tmp_path: Path, ran: Callable[[Dataset], ResultSet]
) -> None:
    """The runs share a folder: a result asked for its lineage before the later run keeps it, else it is replaced."""
    one, two = _sound(tmp_path, names=("a",)), _sound(tmp_path, stream=0, names=("a",))
    origins = [f"entry {_names(_made(o), 'audio').checksum.removeprefix('python-')[:12]}" for o in (one, two)]
    asked, late = ran(_stored(one, "audio")), ran(_stored(one, "audio"))
    before = _said(asked)
    assert origins[0] in before
    assert "not recorded" not in before
    second = ran(_stored(two, "audio"))
    assert _folder(second) == _folder(asked)
    assert origins[1] in _said(second)
    assert _said(asked) == before
    assert "not recorded: replaced" in _said(late)


def test_every_hop_behind_a_stored_input_is_marked(tmp_path: Path) -> None:
    """An entry another run made first names that run's origin, so every path behind the input is marked."""
    mine, other = _sound(tmp_path, names=("a",)), _sound(tmp_path, stream=0, names=("a",))
    _resampled(_stored(other, "audio"), 8000)
    given = mine
    for rate in (8000, 4000, 2000):
        given = _resampled(_stored(given, _port(given) if given is not mine else "audio"), rate)
    first, *behind = re.split(r"^\d+\. ", _said(given), flags=re.MULTILINE)[1:]
    assert MARK not in first
    assert len(behind) == 3  # noqa: PLR2004 - two runs and the video's sound
    assert all(MARK in entry for entry in behind)


def test_a_run_of_stored_inputs_resumes_and_one_of_held_values_does_not(tmp_path: Path) -> None:
    """A stored input is read again by its address; a held one is gone with its process."""
    sound = _sound(tmp_path)
    kept = _resampled(_stored(sound, "audio"))
    assert not sl.resume(_folder(kept).name).failures
    held = _resampled(_held(sound, "audio"), 4000)
    with pytest.raises(InputsUnavailable):
        sl.resume(_folder(held).name)
    _resampled(_held(sound, "audio"))
    assert not sl.resume(_folder(kept).name).failures


def test_planning_does_not_read_the_sound_of_a_stored_input(tmp_path: Path) -> None:
    """The plan of a sound whose samples are gone is made; the worker that reads them says so."""
    sound = _sound(tmp_path, names=("a",))
    for samples in _entry_of(sound, tmp_path).rglob("*.bin"):
        samples.unlink()
    run = sl.plan(sl.signal.Resample(target_rate=16000), _stored(sound, "audio")).run()
    assert run.wait(timeout=120).done
    assert [fault.type for _, fault in run.results().failures] == ["UpstreamMissing"]


@pytest.mark.parametrize("policy", ["bytes", "close"])
def test_a_run_of_stored_inputs_resumes_under_another_identity_policy(tmp_path: Path, policy: str) -> None:
    """The input is keyed again by the policy it is resumed under."""
    sound = _sound(tmp_path)
    with sl.use(identity_policy=policy):
        kept = _resampled(_stored(sound, "audio"))
    with sl.use(identity_policy="close" if policy == "bytes" else "bytes"):
        again = sl.resume(_folder(kept).name)
    assert not again.failures
    assert _served(again) == {"finished"}


def test_a_stored_input_that_is_gone_is_refused_at_planning(tmp_path: Path) -> None:
    """The error names the record."""
    given = _names(_made(_sound(tmp_path)), "audio")
    gone = given.model_copy(update={"fingerprint": "0" * 64})
    unknown = given.model_copy(update={"port": "picture"})
    for wrong in (gone, unknown):
        with pytest.raises(InputUnreadable, match="record 'a'.*not in the store"):
            sl.run(sl.signal.Resample(target_rate=16000), RecordSet([Record(id="a", inputs={"x": wrong})]))


def test_a_stored_input_gone_since_planning_fails_its_record_alone(tmp_path: Path) -> None:
    """The other record is computed."""
    sound = _sound(tmp_path)
    placed = sl.plan(sl.signal.Resample(target_rate=16000), _stored(sound, "audio"))
    shutil.rmtree(_entry_of(sound, tmp_path))
    run = placed.run()
    assert run.wait(timeout=120).done
    results = run.results()
    assert [fault.type for _, fault in results.failures] == ["UpstreamMissing"]
    assert isinstance(results[1][1], Output)


def test_the_record_of_a_stored_input_holds_no_path(tmp_path: Path) -> None:
    """The activity lists the entry's address alone, and neither it nor its reads name a file."""
    results = _resampled(_stored(_sound(tmp_path), "audio"))
    nodes = [a.node() for a in ProvStore.read(_folder(results)).activities()]
    listed = [
        cast("list[dict[str, str]]", prov.literal_value(n[EXTERNAL_ATTRIBUTE]))
        for n in nodes
        if EXTERNAL_ATTRIBUTE in n
    ]
    assert len(listed) == 2  # noqa: PLR2004 - the two records
    assert all(set(address) == {"checksum", "fingerprint"} for reads in listed for address in reads)
    assert str(tmp_path) not in json.dumps([[n[EXTERNAL_ATTRIBUTE], n["senselab:reads"]] for n in nodes])


def test_a_function_under_comparison_is_not_given_a_stored_input() -> None:
    """Only a task reads the store: the record fails for the function, with the reason, and its length is unknown."""
    named = StoredInput(checksum="c", fingerprint="0" * 64, outputs="output:" + "0" * 64, port="audio")
    record = Record(id="a", inputs={"x": named})
    rows = RecordSet([record])
    result = compare({"mine": str}, rows, metric=lambda said, truth: 0.0, references={"a": "yes"})
    assert "names a stored output, which a function cannot read" in str(result.items)
    assert duration_s(record, rows) is None
