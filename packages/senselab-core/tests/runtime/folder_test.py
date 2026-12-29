"""`file_dataset`: a folder, a pattern or a list of files as a dataset, and what it says of the files it leaves out."""

import logging
import os
from pathlib import Path

import pytest
from layout_tree_fixture import write_audio
from senselab_core.kernel.dataset import Dataset, FileInput, StoredInput
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.runtime.datasets import NoRecordings
from senselab_core.runtime.folder import file_dataset
from senselab_core.runtime.planner import IgnoredInputs, plan
from senselab_core.testing.synth_video import synth_video

M4A = bytes.fromhex("0000001c") + b"ftypM4A " + bytes(64)
MP4 = bytes.fromhex("0000001c") + b"ftypisom" + bytes(64)
HEIC = bytes.fromhex("0000001c") + b"ftypheic" + bytes(64)

GRAPH = Graph(
    inputs={"audio": "list[Audio]"},
    nodes=(TaskNode(id="any", task="fake.echo", task_version="1"),),
    edges=(Edge(source="input.audio", target="any.payload", kind="map"),),
)

pytestmark = pytest.mark.logic


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """Two sound files at two levels, one of them named in capitals, a video, a text and a hidden file."""
    found = tmp_path / "recordings"
    (found / "day1").mkdir(parents=True)
    write_audio(found / "b.WAV", 1)
    write_audio(found / "day1" / "a.wav", 2)
    synth_video(found / "clip.avi", frames=2)
    (found / "notes.txt").write_text("hello")
    (found / "._b.wav").write_bytes(b"x")
    return found


def _ids(where: object, kind: str = "audio") -> list[str]:
    return [r.id for r in file_dataset(where, kind=kind).records()]  # type: ignore[arg-type]


def test_a_folder_gives_a_record_for_each_sound_file(folder: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Ids are paths below the folder, the input is `audio`, and one line has counts and suffixes, no names."""
    caplog.set_level(logging.INFO, "senselab")
    data = file_dataset(str(folder))
    records = list(data.records())
    assert [r.id for r in records] == ["b.WAV", "day1/a.wav"]
    first = records[0].inputs["audio"]
    assert isinstance(first, FileInput) and Path(data.locate(first.path)).samefile(folder / "b.WAV")
    assert dict(data.ignored) == {"other-kind": ("clip.avi", "notes.txt")}
    [said] = [r.getMessage() for r in caplog.records]
    counts, hint = said.split("; a video file may hold sound alone")
    assert counts == "took 2 audio files of 4; left out 2 other-kind (.avi 1, other 1)" and 'kind="video"' in hint


def test_sound_is_told_by_content_not_by_suffix(tmp_path: Path) -> None:
    """A WAV file named `.mp4` or without a suffix is sound."""
    write_audio(tmp_path / "x.wav", 1)
    for name in ("x.mp4", "x"):
        (tmp_path / name).write_bytes((tmp_path / "x.wav").read_bytes())
    assert _ids(tmp_path) == ["x", "x.mp4", "x.wav"]


def test_a_folder_gives_its_videos(folder: Path) -> None:
    """Videos are told by their first bytes; a photo in a container of the same family is none."""
    for name, head in {"v.mp4": MP4, "sound.m4a": M4A, "photo.heic": HEIC}.items():
        (folder / name).write_bytes(head)
    (folder / "notes.txt").write_text("The free text of a note")
    data = file_dataset(folder, kind="video")
    assert [r.id for r in data.records()] == ["clip.avi", "sound.m4a", "v.mp4"]
    assert all(list(r.inputs) == ["video"] for r in data.records())
    assert dict(data.ignored) == {"other-kind": ("b.WAV", "day1/a.wav", "notes.txt", "photo.heic")}


def test_a_pattern_and_a_list_keep_the_ids_of_their_folder(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pattern counts from its fixed part, a list from the folder its files share; a file given twice is one."""
    monkeypatch.chdir(folder)
    assert _ids(str(folder / "**" / "*.wav")) == ["day1/a.wav"]
    assert _ids("day1/*") == ["a.wav"] and _ids("*") == ["b.WAV"]
    assert _ids([folder / "b.WAV", "day1/a.wav", "b.WAV"]) == ["b.WAV", "day1/a.wav"]
    assert _ids("day1/a.wav") == ["a.wav"]


def test_a_pattern_is_matched_on_the_paths_of_the_folder(folder: Path) -> None:
    """`**` is any number of folders; other parts match one name each, and only folders that can match are entered."""
    write_audio(folder / "day1" / "b.wav", 4)
    (folder / "day2").symlink_to(folder / "day1")
    assert _ids(str(folder / "day[0-9]" / "**" / "?.wav")) == ["day1/a.wav", "day1/b.wav"]
    assert _ids(str(folder / "**")) == ["b.WAV", "day1/a.wav", "day1/b.wav"]
    assert dict(file_dataset(str(folder / "*.WAV")).ignored) == {}
    with pytest.raises(NoRecordings, match="no files"):
        file_dataset(str(folder / "*.flac"))
    with pytest.raises(FileNotFoundError, match="nowhere"):
        file_dataset(str(folder / "nowhere" / "*.wav"))


def test_a_pattern_gives_each_recording_once_when_folders_link_back(folder: Path) -> None:
    """Links to the folder itself are counted and not entered."""
    for name in ("day1", "day2"):
        (folder / name).mkdir(exist_ok=True)
        (folder / name / "all").symlink_to(folder)
    data = file_dataset(str(folder / "**" / "*.wav"))
    assert [r.id for r in data.records()] == ["day1/a.wav"]
    assert data.ignored["linked-folder"] == ("day1/all", "day2/all")


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any folder")
def test_a_pattern_names_a_folder_it_cannot_read(folder: Path) -> None:
    """It is `unreadable`, as it is for the folder itself."""
    locked = folder / "day2"
    locked.mkdir()
    locked.chmod(0)
    try:
        assert file_dataset(str(folder / "**" / "*.wav")).ignored["unreadable"] == ("day2",)
    finally:
        locked.chmod(0o700)


def test_the_log_holds_no_part_of_a_file_name(folder: Path, caplog: pytest.LogCaptureFixture) -> None:
    """What follows the last dot is given only for a suffix of sound or video."""
    (folder / "notes.Jane Doe 1970").write_text("x")
    (folder / "notes.jd").write_text("x")
    file_dataset(folder)
    assert "jane" not in caplog.text.lower() and ".jd" not in caplog.text and "other 3" in caplog.text


def test_a_sound_file_that_cannot_be_opened_stops_a_plan_until_it_is_allowed(folder: Path) -> None:
    """It is `unreadable`; the refusal names it and `allow_ignored=True`, with which the rest is planned."""
    (folder / "broken.wav").write_bytes(b"RIFFxxxx")
    data = file_dataset(folder)
    assert data.ignored["unreadable"] == ("broken.wav",)
    with pytest.raises(IgnoredInputs, match=r"broken\.wav.*allow_ignored=True"):
        plan(GRAPH, data)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_a_file_of_unknown_kind_that_cannot_be_read_is_unreadable(folder: Path) -> None:
    """Without its bytes nothing says that it is no recording."""
    (folder / "notes.txt").chmod(0)
    assert file_dataset(folder).ignored["unreadable"] == ("notes.txt",)


@pytest.mark.parametrize("suffix", ["m4a", "m4b", "3ga", "mka", "weba"])
def test_sound_in_a_container_names_the_way_to_it(folder: Path, suffix: str) -> None:
    """A file such as M4A, as phones make, stops a plan, whose error says how its sound is read."""
    (folder / f"memo.{suffix}").write_bytes(M4A)
    data = file_dataset(folder)
    assert data.ignored["sound-in-container"] == (f"memo.{suffix}",)
    with pytest.raises(IgnoredInputs, match=rf"memo\.{suffix}.*demux=True"):
        plan(GRAPH, data)


def _stored(name: str) -> StoredInput:
    return StoredInput(checksum=name, fingerprint="0" * 64, outputs="output:" + "0" * 64, port="audio")


@pytest.mark.parametrize("head", [b"\xff\xf1", b"\xff\xf9", b"#!AMR"])
def test_sound_is_taken_out_of_containers_beside_sound_files(
    folder: Path, head: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    """The one dataset has files and stored sounds; a file that gives no sound is unreadable, and one line says why."""
    caplog.set_level(logging.INFO, "senselab")
    (folder / "day1" / "memo.m4a").write_bytes(M4A)
    (folder / "bare.aac").write_bytes(head + bytes(64))
    (folder / "broken.m4a").write_bytes(M4A)
    (folder / "nothing.m4a").write_bytes(b"")
    asked: list[str] = []

    def demux(videos: Dataset) -> dict[str, StoredInput | str]:
        for record in videos.records():
            given = record.inputs["video"]
            assert isinstance(given, FileInput) and Path(videos.locate(given.path)).is_file()
            asked.append(record.id)
        return {i: "it holds no sound" if i == "broken.m4a" else _stored(i) for i in asked}

    data = file_dataset(folder, demux=demux)
    assert asked == ["bare.aac", "broken.m4a", "day1/memo.m4a"]
    assert [r.id for r in data.records()] == ["b.WAV", "bare.aac", "day1/a.wav", "day1/memo.m4a"]
    assert {r.id: r.inputs["audio"] for r in data.records()}["day1/memo.m4a"] == _stored("day1/memo.m4a")
    assert data.ignored["unreadable"] == ("broken.m4a", "nothing.m4a")
    assert caplog.records[-1].getMessage().split("; ")[2] == "1 gave no sound: it holds no sound"


def test_no_demux_runs_without_a_container_and_none_for_videos(folder: Path) -> None:
    """A folder of sound files alone needs no run, and `kind="video"` is refused with it."""

    def never(videos: Dataset) -> dict[str, StoredInput | str]:
        raise AssertionError(videos)

    assert _ids(folder) == [r.id for r in file_dataset(folder, demux=never).records()]
    with pytest.raises(ValueError, match="demux"):
        file_dataset(folder, kind="video", demux=never)


def test_links_to_files_are_read_and_a_linked_folder_is_counted(folder: Path, tmp_path: Path) -> None:
    """A linked file is a record wherever it lies; a linked folder is not entered, and a broken link is unreadable."""
    write_audio(tmp_path / "far" / "c.wav", 3)
    (folder / "c.wav").symlink_to(tmp_path / "far" / "c.wav")
    (folder / "far").symlink_to(tmp_path / "far")
    (folder / "gone.wav").symlink_to(tmp_path / "nothing.wav")
    data = file_dataset(folder)
    assert [r.id for r in data.records()] == ["b.WAV", "c.wav", "day1/a.wav"]
    assert data.ignored["linked-folder"] == ("far",) and data.ignored["unreadable"] == ("gone.wav",)


@pytest.mark.parametrize("names", [[], ["a.mp4", "b.mp4", "notes.txt"]])
def test_a_folder_without_a_recording_is_refused(tmp_path: Path, names: list[str]) -> None:
    """The error names the folder, how many files of which suffix it holds, and `kind="video"` for videos."""
    for name in names:
        (tmp_path / name).write_bytes(MP4 if name.endswith("mp4") else b"hello")
    with pytest.raises(NoRecordings) as refused:
        file_dataset(tmp_path)
    said = str(refused.value)
    expected = [".mp4 2, other 1", "kind='video'"] if names else ["no files"]
    assert all(part in said for part in [str(tmp_path), *expected])


def test_what_is_not_there_is_refused(tmp_path: Path) -> None:
    """A missing folder, a missing file of a list and an unknown kind each raise."""
    with pytest.raises(FileNotFoundError, match="nowhere"):
        file_dataset(tmp_path / "nowhere")
    with pytest.raises(FileNotFoundError, match=r"gone\.wav"):
        file_dataset([tmp_path / "gone.wav"])
    with pytest.raises(ValueError, match="kind"):
        file_dataset(tmp_path, kind="text")  # type: ignore[arg-type]
