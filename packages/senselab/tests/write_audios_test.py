"""`write_audios`: the sounds of a run in a folder, named by record and output."""

import functools
import weakref
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
from senselab_core.kernel.dataset import Record
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.execution.executor import EntryAddress
from senselab_core.runtime.execution.results import Group, NotRun, Output, ResultSet, read_results

import senselab as sl


def _sound(value: float = 0.5, channels: int = 1) -> object:
    return wire_form(Audio.from_array(numpy.full((channels, 100), value, dtype=numpy.float32), 16_000.0))


def _results(**given: dict[str, object] | None) -> ResultSet:
    """Return results of a record each, by id; None for one that did not run."""
    return ResultSet([(Record(id=i), NotRun("cancelled") if o is None else Output(o)) for i, o in given.items()])


def _names(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


@pytest.mark.logic
def test_each_sound_of_a_run_is_a_file_named_by_record_and_output(tmp_path: Path) -> None:
    """A path keeps its folders, a list numbers its sounds, and what is no sound is passed over."""
    results = ResultSet(
        [(Record(id="sub/a.wav"), Output({"clean": _sound(), "clips": [_sound(0.1), _sound(0.2)], "n": 3.0}))],
        shared={"all": Output({"all": _sound()})},
        groups={"subject": (["mean"], [(Group("subject", "s1", ("sub/a.wav",)), Output({"mean": _sound()}))])},
    )
    reports = sl.write_audios(results, tmp_path / "out")
    names = ["all.flac", "s1_mean.flac", "sub/a.wav_clean.flac", "sub/a.wav_clips_0.flac", "sub/a.wav_clips_1.flac"]
    assert _names(tmp_path / "out") == names
    assert sorted(Path(r.path).relative_to(tmp_path / "out").as_posix() for r in reports) == names
    assert soundfile.read(tmp_path / "out/sub/a.wav_clean.flac")[0].tolist() == [0.5] * 100
    sl.write_audios(results, tmp_path / "some", ["clean"])
    assert _names(tmp_path / "some") == ["sub/a.wav_clean.flac"]


@pytest.mark.logic
def test_nothing_is_written_when_one_sound_is_refused(tmp_path: Path) -> None:
    """A sound above full scale, a name that is there and a sound FLAC cannot hold each stop the whole folder."""
    loud = _results(a={"x": _sound()}, b={"x": _sound(2.0)})
    with pytest.raises(ValueError, match="'b_x.flac'.*above full scale"):
        sl.write_audios(loud, tmp_path)
    assert _names(tmp_path) == []
    assert [r.gain for r in sl.write_audios(loud, tmp_path, out_of_range="normalize")] == [1.0, 0.5]
    (tmp_path / "a_x.flac").unlink()
    with pytest.raises(FileExistsError, match="b_x.flac"):
        sl.write_audios(loud, tmp_path, out_of_range="normalize")
    assert _names(tmp_path) == ["b_x.flac"]
    assert len(sl.write_audios(loud, tmp_path, out_of_range="normalize", replace=True)) == 2  # noqa: PLR2004


@pytest.mark.logic
def test_wav_only_where_asked_and_needed(tmp_path: Path) -> None:
    """With `wav_if_needed`, the sound of 9 channels is WAV and the other stays FLAC."""
    results = _results(a={"x": _sound()}, b={"x": _sound(channels=9)})
    with pytest.raises(ValueError, match="FLAC cannot hold 9 channels"):
        sl.write_audios(results, tmp_path)
    sl.write_audios(results, tmp_path, wav_if_needed=True)
    assert _names(tmp_path) == ["a_x.flac", "b_x.wav"]


@pytest.mark.logic
def test_a_record_without_a_sound_is_counted(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A record that did not run has no file, and a warning says how many; no sound at all is refused."""
    sl.write_audios(_results(a={"x": _sound()}, b=None), tmp_path)
    assert "1 records or groups gave no sound" in caplog.text
    with pytest.raises(ValueError, match=r"no sound as \['y'\].*\['x'\]"):
        sl.write_audios(_results(a={"x": _sound(), "y": 1.0}), tmp_path / "new", ["x", "y"])
    with pytest.raises(ValueError, match="no sound: see results.failures"):
        sl.write_audios(_results(a=None), tmp_path)


@pytest.mark.logic
def test_no_file_leaves_the_folder_or_takes_the_name_of_another(tmp_path: Path) -> None:
    """An id that climbs out is refused, and two names that are one on some disks."""
    for id_ in ("../a", "/a"):
        with pytest.raises(ValueError, match="does not stay in the folder"):
            sl.write_audios(_results(**{id_: {"x": _sound()}}), tmp_path / "out")
    with pytest.raises(ValueError, match="two sounds"):
        sl.write_audios(_results(a={"b_x": _sound()}, A_b={"x": _sound()}), tmp_path / "out")
    accents = _results(**{"Jos\u00e9": {"x": _sound()}, "Jose\u0301": {"x": _sound(0.1)}})
    inside = _results(**{"r_x.flac/z": {"x": _sound()}, "r": {"x": _sound()}})
    for replace in (True, False):
        with pytest.raises(ValueError, match="two sounds"):
            sl.write_audios(accents, tmp_path / "out", replace=replace)
        with pytest.raises(ValueError, match="a file and a folder"):
            sl.write_audios(inside, tmp_path / "out", replace=replace)
    assert _names(tmp_path) == []


@pytest.mark.logic
@pytest.mark.parametrize("bad", ["b" * 200, "b\\c", "b\nc", "b" * 300 + "/c"])
def test_a_name_that_cannot_be_written_stops_the_folder_before_its_first_file(tmp_path: Path, bad: str) -> None:
    """The names of all sounds are checked with the sounds."""
    with pytest.raises(ValueError):
        sl.write_audios(_results(**{"a": {"x": _sound()}, bad: {"x": _sound()}}), tmp_path / "out")
    assert _names(tmp_path) == []


@pytest.mark.logic
def test_a_file_in_the_place_of_a_folder_stops_the_folder(tmp_path: Path) -> None:
    """The id `sub/b` needs the folder `sub`, which is a file here."""
    (tmp_path / "sub").write_text("x")
    with pytest.raises(NotADirectoryError, match="sub"):
        sl.write_audios(_results(**{"a": {"x": _sound()}, "sub/b": {"x": _sound()}}), tmp_path)
    assert _names(tmp_path) == ["sub"]


@pytest.mark.logic
def test_bits_are_those_asked_for(tmp_path: Path) -> None:
    """`bits` is of every file."""
    results = _results(a={"x": _sound()}, b={"x": _sound(0.1)})
    assert {r.subtype for r in sl.write_audios(results, tmp_path, bits=16)} == {"PCM_16"}


@pytest.mark.logic
def test_records_that_all_failed_are_counted(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Also when the only sound is one made once for the run."""
    results = ResultSet([(Record(id=i), NotRun("cancelled")) for i in "ab"], shared={"all": Output({"all": _sound()})})
    sl.write_audios(results, tmp_path)
    assert "2 records or groups gave no sound" in caplog.text


@pytest.mark.logic
def test_the_sounds_of_a_run_are_read_one_at_a_time_and_not_kept(tmp_path: Path) -> None:
    """The memory writing takes does not grow with the run: each value is freed before the next is read."""
    seen: list[weakref.ref[Any]] = []
    alive = []

    def read(i: int) -> Output:
        data = numpy.full((1, 1_000), i / 10, dtype=numpy.float32)
        seen.append(weakref.ref(data))
        alive.append(sum(ref() is not None for ref in seen))
        form = dict(wire_form(Audio.from_array(data, 16_000.0)))
        group = {**form["groups"]["audio"], "data": data}
        return Output({"x": {**form, "groups": {"audio": group}}})

    results = ResultSet([(Record(id=str(i)), functools.partial(read, i)) for i in range(6)])
    assert len(sl.write_audios(results, tmp_path)) == 6  # noqa: PLR2004
    assert max(alive) <= 2  # noqa: PLR2004 - the one being read and the one before it


@pytest.mark.logic
def test_the_sounds_of_a_real_run_are_written(tmp_path: Path) -> None:
    """A folder of recordings through `signal.channels` and to files, whose sound is what the run gave."""
    (tmp_path / "in").mkdir()
    for n, name in enumerate("ab"):
        noise = numpy.random.default_rng(n).normal(0, 0.1, (4_000, 2))
        soundfile.write(tmp_path / "in" / f"{name}.wav", noise, 16_000, subtype="PCM_16")
    with sl.use(store=tmp_path / "store"):
        results = sl.signal.Channels(op="mean").map(sl.Dataset.files(tmp_path / "in"))
    reports = sl.write_audios(results, tmp_path / "out")
    assert _names(tmp_path / "out") == ["a.wav_channels.flac", "b.wav_channels.flac"]
    for (_, given), report in zip(results, reports, strict=True):
        assert isinstance(given, Output)
        want = given.outputs["channels"]["groups"]["audio"]["data"]  # type: ignore[index]
        got = soundfile.read(report.path, dtype="float32", always_2d=True)[0].T
        assert float(numpy.abs(got - want).max()) == pytest.approx(report.moved, abs=1e-12)


@pytest.mark.logic
def test_no_layer_keeps_the_sounds_of_a_real_run(tmp_path: Path) -> None:
    """The result set and its reader hold one array the store gave at most, and with the one in use there are two."""
    count = 5
    (tmp_path / "in").mkdir()
    for n in range(count):
        noise = numpy.random.default_rng(n).normal(0, 0.1, (4_000, 2))
        soundfile.write(tmp_path / "in" / f"{n}.wav", noise, 16_000, subtype="PCM_16")
    with sl.use(store=tmp_path / "store"):
        run = sl.signal.Channels(op="mean").map(sl.Dataset.files(tmp_path / "in")).run
    assert run is not None
    given: list[weakref.ref[Any]] = []
    alive = []

    def read(entry: EntryAddress, identity: str) -> Mapping[str, object] | None:
        held = run.entry(entry, identity)
        assert held is not None
        form: Any = held.outputs["channels"]
        given.append(weakref.ref(form["groups"]["audio"]["data"]))
        alive.append(sum(ref() is not None for ref in given))
        return held.outputs

    results = read_results(run.plan, run.events(), read)
    assert len(sl.write_audios(results, tmp_path / "out")) == count
    assert max(alive) <= 2  # noqa: PLR2004 - the one being read and the one before it
    assert sum(ref() is not None for ref in given) <= 1 and len(given) == 2 * count


@pytest.mark.logic
@pytest.mark.parametrize("second", [None, 0.9])
def test_a_sound_that_is_gone_or_another_when_read_again_shifts_no_other(tmp_path: Path, second: float | None) -> None:
    """Each file holds the sound that was checked for it; one that cannot be read again is named, and has no file."""
    reads: Counter[str] = Counter()

    def read(name: str, value: float) -> Output | NotRun:
        reads[name] += 1
        if name == "a" and reads[name] > 1:
            return NotRun("pending") if second is None else Output({"x": _sound(second)})
        return Output({"x": _sound(value)})

    values = {"a": 0.1, "b": 0.25, "c": 0.5}
    results = ResultSet([(Record(id=n), functools.partial(read, n, v)) for n, v in values.items()])
    with pytest.raises(OSError, match=r"a_x\.flac.*2 others are written"):
        sl.write_audios(results, tmp_path)
    assert _names(tmp_path) == ["b_x.flac", "c_x.flac"]
    assert [soundfile.read(tmp_path / f"{n}_x.flac")[0][0] for n in "bc"] == [0.25, 0.5]


@pytest.mark.logic
def test_a_folder_may_have_a_backslash_in_its_name(tmp_path: Path) -> None:
    """The file's own name may not."""
    sl.write_audios(_results(**{"a\\b/c": {"x": _sound()}}), tmp_path)
    assert _names(tmp_path) == ["a\\b/c_x.flac"]


@pytest.mark.logic
def test_sounds_whose_names_differ_in_the_suffix_alone_are_all_written(tmp_path: Path) -> None:
    """A WAV and a FLAC file may share the rest of their name; there is a report for each sound."""
    given = {"a": {"b_x": _sound(0.25, channels=9)}, "a_b": {"x": _sound(0.5)}}
    reports = sl.write_audios(_results(**given), tmp_path, wav_if_needed=True)
    assert len(reports) == len(given)
    assert _names(tmp_path) == ["a_b_x.flac", "a_b_x.wav"]
    assert [soundfile.read(tmp_path / n, always_2d=True)[0][0, 0] for n in _names(tmp_path)] == [0.5, 0.25]
