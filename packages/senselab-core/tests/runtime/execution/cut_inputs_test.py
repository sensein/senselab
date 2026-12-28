"""A run says which of its input files were cut: one warning, and `results.cut_inputs`."""

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy
import pytest
import soundfile
from content_keys_fixture import HEAR, packaged  # noqa: F401 - `packaged` is the autouse fixture of every test here
from content_keys_fixture import graph_of as _graph
from senselab_core.kernel.dataset import FileInput, HeldInput, Record
from senselab_core.runtime.audio_io import open_audio
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.results import CutInput
from senselab_core.runtime.execution.run import NAMED_CUT, Run
from senselab_core.runtime.planner import plan
from senselab_core.testing.pools import POOL_PROFILE, served

pytestmark = pytest.mark.contract
HEARD = _graph([("h", HEAR)], [("input.audio", "h.audio", "map")], audio="list[Audio]")
FRAMES = 800


def _wav(directory: Path, name: str, *, cut: bool) -> Path:
    """Write a 16-bit wav of a sound of its own; cut, without its second half."""
    path = directory / f"{name}.wav"
    soundfile.write(path, numpy.sin(numpy.arange(FRAMES) / (len(name) + 2 + ord(name[-1]))), 8000, subtype="PCM_16")
    if cut:
        path.write_bytes(path.read_bytes()[:-FRAMES])
    return path


def _ran(given: Sequence[FileInput | HeldInput], root: Path) -> Run:
    """Run `HEARD` over each of `given` as records r0, r1, ... and wait for it."""
    records = [Record(id=f"r{i}", inputs={"audio": held}) for i, held in enumerate(given)]
    placed = plan(HEARD, RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)
    with served(root / "pool", run_root=root / "cache") as (session, _):
        run = placed.run(session)
        assert run.wait(60).done
    return run


def test_one_warning_names_the_first_cut_files_and_the_results_hold_all(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Five of six records are cut: one warning with the count and the first three; a run opened again finds all."""
    paths = [_wav(tmp_path, f"a{i}", cut=i != 1) for i in range(6)]
    with caplog.at_level(logging.WARNING, logger="senselab"):
        run = _ran([FileInput(path=str(path)) for path in paths], tmp_path)
    whole = paths[1].stat().st_size
    cut = [CutInput(f"r{i}", "audio", whole, whole - FRAMES) for i in (0, 2, 3, 4, 5)]
    assert run.results().cut_inputs == cut == Run(run.run_dir).results().cut_inputs
    assert repr(run.results()) == "<results of 6 records, 5 cut short: see results.cut_inputs>"
    [said] = [r.getMessage() for r in caplog.records if "before their header says" in r.getMessage()]
    assert "do: 5;" in said and "`results.cut_inputs`" in said
    assert [f"record {c.record!r}" in said for c in cut] == [True] * NAMED_CUT + [False] * 2


def test_a_run_says_what_was_read_whether_it_ran_opened_again_or_was_served(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The note is of the file as its reader found it, so it stays when the file is gone; a stored result has it too."""
    paths = [_wav(tmp_path, f"a{i}", cut=i == 1) for i in range(2)]
    given = [FileInput(path=str(path)) for path in paths]
    run = _ran(given, tmp_path)
    cut = run.results().cut_inputs
    with caplog.at_level(logging.WARNING, logger="senselab"):
        again = _ran(given, tmp_path)
    assert {e.kind for e in again.events(own=True) if e.node == "h"} >= {"cache_hit"}
    assert "header says" in caplog.text and again.results(own=True).cut_inputs == cut
    paths[1].unlink()
    assert [c.record for c in cut] == ["r1"] and Run(run.run_dir).results().cut_inputs == cut


def test_an_opened_recording_is_looked_at_too(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A recording opened before the run is read from its file; for few cut files the warning names each."""
    given = [open_audio(_wav(tmp_path, name, cut=name == "b")) for name in "ab"]
    with caplog.at_level(logging.WARNING, logger="senselab"):
        run = _ran([HeldInput(value=audio) for audio in given], tmp_path)
    assert [c.record for c in run.results().cut_inputs] == ["r1"]
    [said] = [r.getMessage() for r in caplog.records if "before their header says" in r.getMessage()]
    assert "results.cut_inputs" not in said


def test_whole_files_say_nothing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """No warning and no entry."""
    with caplog.at_level(logging.WARNING, logger="senselab"):
        run = _ran([FileInput(path=str(_wav(tmp_path, "c", cut=False)))], tmp_path)
    assert run.results().cut_inputs == [] and "header says" not in caplog.text
