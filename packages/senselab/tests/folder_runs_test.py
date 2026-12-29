"""Runs over a folder of recordings of several channels and rates, on a stand-in for the model."""

from collections.abc import Iterator
from pathlib import Path
from typing import cast

import numpy
import pytest
import soundfile
from api_test import _this_interpreter
from senselab._api.call import ApiError
from senselab._api.packaged import CATALOGUE
from senselab.evaluation import CheckSettings, check_robustness, compare
from senselab.evaluation.tools import AnyTool
from senselab_core.kernel.dataset import Record
from senselab_core.kernel.declare import REGISTRY, Env, Registry
from senselab_core.kernel.signals import Audio, RegularSeries
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime import pcm
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.execution.ancestry import EntryNode
from senselab_core.runtime.execution.executor import Rounding
from senselab_core.runtime.execution.results import Output, ResultSet
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.workers import mit_lock_records, on_devices

import senselab as sl

HOST = {"env": Env.host(), "worker": "canned_diarize_fixture", "worker_sources": {}, "precision": {"cpu": "float32"}}

pytestmark = pytest.mark.contract


@pytest.fixture
def stand_in(tmp_path: Path) -> Iterator[None]:
    """Run `audio.diarize` on the stub of its default model, with a store of its own, and place both tasks on a CPU."""
    registry = Registry()
    for task in REGISTRY.tasks():
        registry.add_task(task)
        for backend in REGISTRY.backends(task.name):
            stood = task.name in ("audio.diarize", "video.localize_events")
            registry.add_backend(on_devices(backend, ("cpu",), **HOST) if stood else backend)
    previous = use_packaged(Packaged(CATALOGUE, _this_interpreter, registry, mit_lock_records))
    try:
        with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path / "store"):
            yield
    finally:
        use_packaged(previous)


def _write(path: Path, channels: int, rate: int, seconds: int = 2) -> None:
    times = numpy.arange(rate * seconds) / rate
    data = numpy.stack([0.3 * numpy.sin(2 * numpy.pi * (200 + 70 * c) * times) for c in range(channels)], axis=1)
    path.parent.mkdir(exist_ok=True)
    soundfile.write(path, data.astype(numpy.float32), rate, subtype="FLOAT")


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """One recording in the form the model takes and two in others."""
    found = tmp_path / "recordings"
    _write(found / "a.wav", 1, 16_000)
    _write(found / "b.wav", 2, 44_100, 3)
    _write(found / "c.wav", 1, 8_000)
    return found


def _by_hand(recordings: Path, *, listed: bool = True) -> ResultSet:
    """Run the pipeline with both steps written out; its input is a list to map over, or one recording."""
    pipeline = sl.Pipeline("who_speaks")
    given = pipeline.input("audio", "list[Audio]" if listed else "Audio")
    audio = pipeline.map(given) if listed else given
    mono = pipeline.add(sl.signal.Channels(op="mean"), series=audio)
    rated = pipeline.add(sl.signal.Resample(target_rate=16000), series=mono.out.channels)
    turns = pipeline.add(sl.audio.Diarize(), audio=rated.out.series)
    pipeline.output(turns=turns.out.turns)
    return sl.run(pipeline, sl.Dataset.files(recordings))


@pytest.mark.usefixtures("stand_in")
def test_a_recording_in_another_form_fails_alone(folder: Path) -> None:
    """The tool refuses it and names the steps to put before it; the other recording has its result."""
    results = sl.audio.Diarize().map(sl.Dataset.files(folder))
    said = {record.id: fault for record, fault in results.failures if isinstance(record, Record)}
    assert said.keys() == {"b.wav", "c.wav"} and {f.type for f in said.values()} == {"ContentFault"}
    assert said["b.wav"].message.endswith(
        'takes mono audio at 16000 Hz, got 2 channels at 44100 Hz. Before it, use signal.channels with op="mean", or '
        'op="select" if each channel holds one speaker, and signal.resample with target_rate=16000'
    )
    assert "signal.channels" not in said["c.wav"].message and "signal.resample" in said["c.wav"].message
    assert len(results.table("turns")) == 2


def _entries(results: ResultSet) -> dict[str, object]:
    assert not results.failures, results.failures
    return {r.id: o.entries["turns"] for r, o in results if isinstance(o, Output)}


@pytest.mark.usefixtures("stand_in")
def test_a_folder_becomes_a_table_of_who_spoke_when(folder: Path, tmp_path: Path) -> None:
    """From sound of three forms, beside a text file, to a CSV file with a line for each turn."""
    (folder / "notes.txt").write_text("a note")
    turns = _by_hand(folder).table("turns")
    turns.to_csv(tmp_path / "turns.csv")
    lines = (tmp_path / "turns.csv").read_text().splitlines()
    assert lines[0] == "record,start_s,end_s,label"
    assert [line.split(",")[0] for line in lines[1:]] == ["a.wav"] * 2 + ["b.wav"] * 2 + ["c.wav"] * 2
    assert max(row["end_s"] for row in turns if row["record"] == "b.wav") == 3.0


def test_the_steps_round_a_recording_in_the_form_once_and_change_nothing_else(folder: Path) -> None:
    """Averaging one channel and resampling to the rate it has give the samples of the file, as the store holds them."""
    mono = sl.signal.channels(folder / "a.wav", op="mean").outputs["channels"]
    assert isinstance(mono, RegularSeries)
    rated = sl.signal.resample(mono, target_rate=16000).outputs["series"]
    assert isinstance(rated, RegularSeries)
    samples, _ = soundfile.read(folder / "a.wav", dtype="float32", always_2d=True)
    numpy.testing.assert_array_equal(mono.read(), pcm.held(samples.T).samples)
    numpy.testing.assert_array_equal(rated.read(), mono.read())


def test_the_lineage_says_which_step_rounded_the_sound(folder: Path) -> None:
    """The first step moves the samples of a decimal file; the second reads whole numbers, which move no more."""
    mono = sl.signal.channels(folder / "a.wav", op="mean")
    held = pcm.held(soundfile.read(folder / "a.wav", dtype="float32", always_2d=True)[0].T)
    made = mono.lineage().nodes[0]
    assert isinstance(made, EntryNode) and made.roundings == (
        Rounding(port="channels", exponents=(held.exponent,), moved=held.moved),
    )
    assert f"channels: rounded to 24 bits, a sample moved by at most {held.moved:.1e}" in str(mono.lineage())
    again = sl.signal.channels(cast(Audio, mono.outputs["channels"]), op="mean")
    last, first, *_ = again.lineage().nodes
    assert isinstance(last, EntryNode) and [r.moved for r in last.roundings] == [0.0]
    assert isinstance(first, EntryNode) and first.roundings == made.roundings


@pytest.mark.usefixtures("stand_in")
def test_a_recording_that_cannot_be_read_stops_the_plan(folder: Path) -> None:
    """The error names its record."""
    (folder / "d.wav").write_bytes(b"RIFFxxxx")
    data = sl.Dataset.from_mapping({n: {"audio": folder / f"{n}.wav"} for n in "ad"})
    with pytest.raises(ApiError, match="record 'd'"):
        sl.audio.Diarize().map(data)


@pytest.mark.usefixtures("stand_in")
def test_a_pipeline_for_one_recording_runs_over_each_of_a_folder(folder: Path) -> None:
    """It gives the stored results of the pipeline that maps over a list."""
    mapped, one = _by_hand(folder), _by_hand(folder, listed=False)
    assert _entries(one) == _entries(mapped)
    assert len(_entries(one)) == 3


def test_a_pipeline_with_two_inputs_is_not_guessed(folder: Path) -> None:
    """Which of two inputs the recordings are is not said, so the refusal says how to say it."""
    pipeline = sl.Pipeline("two")
    for name in ("first", "second"):
        given = pipeline.input(name, "Audio")
        pipeline.output(**{name: pipeline.add(sl.signal.Channels(op="mean"), series=given).out.channels})
    with pytest.raises(ValueError, match=r"pipeline\.map\(pipeline\.input\(.*\"list\[Audio\]\"\)\)"):
        sl.plan(pipeline, sl.Dataset.files(folder))


@pytest.mark.usefixtures("stand_in")
def test_a_check_says_that_a_tool_refuses_another_form(folder: Path) -> None:
    """It is no error of the tool, and the reason names the steps to add."""
    check = check_robustness({"model": sl.audio.Diarize()}, sl.Dataset.files(folder), CheckSettings(repeat=False))
    found = {i.recording: i for i in check.items}
    assert {n: i.status for n, i in found.items()} == {"a.wav": "ran", "b.wav": "refused", "c.wav": "refused"}
    assert "Before it, use signal.channels" in found["b.wav"].reason


@pytest.mark.usefixtures("stand_in")
def test_a_check_goes_on_without_a_recording_equal_to_another_on_another_clock() -> None:
    """As the sound of two muted videos is: the second is refused, the reason names both, and the others run."""
    level = {"a": 0.0, "b": 0.0, "c": 0.5}
    sound = {n: Audio.from_array(numpy.full((1, 16_000), x, numpy.float32), 16_000) for n, x in level.items()}
    clock = {n: {"anchor": TimeAnchor(clock_id=n, absolute_start_ns=None)} for n in level}
    data = sl.Dataset.from_mapping({n: {"audio": s.model_copy(update=clock[n])} for n, s in sound.items()})
    check = check_robustness({"model": sl.audio.Diarize()}, data, CheckSettings(repeat=False))
    found = {i.recording: i for i in check.items}
    assert {n: i.status for n, i in found.items()} == {"a": "ran", "b": "refused", "c": "ran"}
    assert "record 'a'" in found["b"].reason and "record 'b'" in found["b"].reason


@pytest.mark.usefixtures("stand_in")
def test_a_comparison_leaves_out_only_the_recordings_a_tool_does_not_take(folder: Path) -> None:
    """A stereo file is refused by the model alone."""
    data = sl.Dataset.files(folder)
    tools: dict[str, AnyTool] = {"model": sl.audio.Diarize(), "mine": str}
    known = dict.fromkeys(("a.wav", "b.wav", "c.wav"), "x")
    plain = compare(tools, data, lambda *_: 1.0, known)
    assert [(s.tool, s.scored) for s in plain.scores] == [("model", 1), ("mine", 3)]
    said = {i.item: (i.fault_type, i.message) for i in plain.items if i.outcome == "refused"}
    assert said.keys() == {"b.wav", "c.wav"} and {kind for kind, _ in said.values()} == {"ContentFault"}
    assert "got 2 channels at 44100 Hz" in said["b.wav"][1] and "signal.resample" in said["c.wav"][1]
