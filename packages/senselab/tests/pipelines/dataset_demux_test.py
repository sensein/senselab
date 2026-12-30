"""`sl.Dataset.files(folder, demux=True)`: sound in containers beside sound files, in one dataset."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from senselab._api.call import ApiError
from senselab_core.kernel.dataset import FileInput, StoredInput
from senselab_core.kernel.signals import RegularSeries
from senselab_core.runtime.execution.ancestry import EntryNode, SourceNode
from senselab_core.runtime.execution.calls import CallFailed
from senselab_core.runtime.execution.executor import QueueHeld
from senselab_core.runtime.execution.provenance_check import check_provenance
from senselab_core.runtime.execution.results import CutInput
from senselab_core.runtime.planner import IgnoredInputs
from stubbed_fixture import stubbed

import senselab as sl

pytestmark = pytest.mark.contract
STUBS = {("multimodal.demux", "pyav"): "stub_memo_fixture"}
"""The worker that stands in for the backend, in this process."""
M4A = bytes.fromhex("0000001c") + b"ftypM4A " + bytes(64)


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A sound file, two memos of one content and a third, on a store of their own."""
    found = tmp_path / "recordings"
    found.mkdir()
    soundfile.write(found / "a.wav", numpy.full(800, 0.25), 8000, subtype="PCM_16")
    (found / "memo.m4a").write_bytes(M4A + b"one")
    (found / "twin.m4a").write_bytes(M4A + b"one")
    (found / "other.m4a").write_bytes(M4A + b"another")
    with stubbed(STUBS, tmp_path, monkeypatch):
        yield found


def test_a_folder_of_wav_and_m4a_is_one_dataset(folder: Path) -> None:
    """Each file is a record of `audio`, the result of a memo goes back to its file, that of a WAV as before."""
    data = sl.Dataset.files(folder, demux=True)
    kinds = {r.id: type(r.inputs["audio"]) for r in data.records()}
    assert kinds == {"a.wav": FileInput} | dict.fromkeys(["memo.m4a", "other.m4a", "twin.m4a"], StoredInput)
    results = sl.signal.Resample(target_rate=16000).map(data)
    assert not results.failures and results.run is not None
    assert check_provenance(results.run.run_dir).problems == ()
    video = sl.multimodal.demux(folder / "other.m4a").lineage().nodes[-1]
    lineage = results.lineage("series", "other.m4a")
    assert lineage.complete and isinstance(video, SourceNode)
    entries = [n for n in lineage.nodes if isinstance(n, EntryNode)]
    assert [n.call.task for n in entries] == ["signal.resample", "multimodal.demux"]
    assert video.identity in [n.identity for n in lineage.nodes if isinstance(n, SourceNode)]
    assert "read stream 1 of the file with stub 1; the file has a picture too" in str(lineage)
    of_file = results.lineage("series", "a.wav")
    assert [n.call.task for n in of_file.nodes if isinstance(n, EntryNode)] == ["signal.resample"]


def test_a_second_call_takes_out_only_what_is_new(folder: Path) -> None:
    """The sounds taken out before are served from the store, and name the same entries."""

    def named() -> dict[str, object]:
        records = sl.Dataset.files(folder, demux=True).records()
        return {r.id: r.inputs["audio"] for r in records}

    before = named()
    (folder / "new.m4a").write_bytes(M4A + b"new")
    after = named()
    assert {i: v for i, v in after.items() if i != "new.m4a"} == before
    assert isinstance(after["new.m4a"], StoredInput)


@pytest.mark.parametrize(
    ("held", "said"),
    [(b"none", "it holds no sound"), (b"cut", "unreadable"), (b"bad", "no decoder for its sound")],
)
def test_a_file_that_gives_no_sound_stops_the_run_until_it_is_allowed(
    folder: Path, held: bytes, said: str, caplog: pytest.LogCaptureFixture
) -> None:
    """It is `unreadable` as a broken WAV is; the message says why, and the others go on."""
    caplog.set_level("INFO", "senselab")
    (folder / "x.m4a").write_bytes(M4A + held)
    data = sl.Dataset.files(folder, demux=True)
    assert dict(data.ignored) == {"unreadable": ("x.m4a",)}
    assert any(f"1 gave no sound: {said}" in r.getMessage() for r in caplog.records)
    with pytest.raises(IgnoredInputs, match=r"x\.m4a"):
        sl.run(sl.signal.Resample(target_rate=16000), data)
    assert len(sl.run(sl.signal.Resample(target_rate=16000), data, allow_ignored=True)) == 4


@pytest.mark.parametrize(
    ("held", "raised", "said"), [(b"lost", QueueHeld, "lost its library"), (b"odd", CallFailed, "x.m4a: .*audio")]
)
def test_a_failure_that_is_not_the_files_own_raises(
    folder: Path, held: bytes, raised: type[Exception], said: str
) -> None:
    """A lost library or a wrong output says nothing of the recording, so it is not left out for it."""
    (folder / "x.m4a").write_bytes(M4A + held)
    with pytest.raises(raised, match=said):
        sl.Dataset.files(folder, demux=True)


def test_a_memo_that_ends_too_early_is_named_by_the_main_run(folder: Path) -> None:
    """The main run reads a stored sound, and still says which file was cut, as its lineage does."""
    head = M4A[:28]
    (folder / "short.m4a").write_bytes(head + (100).to_bytes(4, "big") + b"mdat" + bytes(52))
    results = sl.signal.Resample(target_rate=16000).map(sl.Dataset.files(folder, demux=True))
    assert results.run is not None and results.cut_inputs == [CutInput("short.m4a", "series", 128, 88)]
    assert results.run.results().cut_inputs == results.cut_inputs
    assert "ends too early: 88 of 128 bytes are there" in str(results.lineage("series", "short.m4a"))


def test_where_an_output_is_stored_is_said_of_outputs_per_record(folder: Path) -> None:
    """An output there is none of is refused, and one of a record is told without its value."""
    results = sl.multimodal.Demux().map(sl.Dataset.files([folder / "memo.m4a"], kind="video"))
    [stored] = results.stored("audio").values()
    assert isinstance(stored, StoredInput) and stored.port == "audio"
    with pytest.raises(LookupError, match="sound"):
        results.stored("sound")


def test_a_call_on_a_path_to_an_m4a_reads_its_sound(folder: Path) -> None:
    """The sound is taken out first, and the lineage goes back through that to the file."""
    made = sl.signal.resample(folder / "memo.m4a", target_rate=16000)
    lineage = made.lineage()
    assert [n.call.task for n in lineage.nodes if isinstance(n, EntryNode)] == ["signal.resample", "multimodal.demux"]
    file = sl.multimodal.demux(folder / "memo.m4a").lineage().nodes[-1]
    assert lineage.complete and lineage.nodes[-1] == file


@sl.pipeline
def resample(series: RegularSeries) -> Any:  # noqa: ANN401
    """The tool alone, as a pipeline (draft)."""
    return {"series": sl.signal.resample(series, target_rate=16000).series}


def test_a_pipeline_written_as_a_function_takes_an_m4a_as_a_tool_does(folder: Path) -> None:
    """The same sound is taken out, so the result is the tool's; the error is the tool's too."""
    made = resample(folder / "memo.m4a")
    assert made.checksum == sl.signal.resample(folder / "memo.m4a", target_rate=16000).checksum
    (folder / "x.m4a").write_bytes(M4A + b"none")
    with pytest.raises(ApiError, match="gives no sound: no-audio"):
        resample(folder / "x.m4a")


@pytest.mark.parametrize(
    ("held", "said"), [(b"none", "gives no sound: no-audio"), (b"bad", "no decoder for its sound")]
)
def test_a_call_on_an_m4a_without_sound_is_refused(folder: Path, held: bytes, said: str) -> None:
    """The error says what is wrong with the file."""
    (folder / "x.m4a").write_bytes(M4A + held)
    with pytest.raises(ApiError, match=said):
        sl.signal.resample(folder / "x.m4a", target_rate=16000)
