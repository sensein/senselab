"""`convert=True` of `.map` and `sl.run`: recordings in another form than the model takes, on a stand-in for it."""

import functools
import hashlib
import json
import logging
import threading
from collections.abc import Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy
import pytest
import soundfile
from api_test import _this_interpreter
from huggingface_hub import constants
from senselab._api.call import ApiError
from senselab._api.facade import plan_map, session
from senselab._api.packaged import CATALOGUE
from senselab.evaluation import CheckSettings, check_robustness, compare
from senselab.evaluation.tools import AnyTool, plan_readable
from senselab.video.tasks.localize_events.api import Label
from senselab_core.kernel.declare import REGISTRY, Env, Registry
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio, RegularSeries
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.audio_form import OtherForm
from senselab_core.runtime.call import Packaged, packaged, use_packaged
from senselab_core.runtime.downloads import NotOnThisComputer
from senselab_core.runtime.execution.results import Output, ResultSet
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.synth_video import synth_video
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

HOST = {"env": Env.host(), "worker": "canned_diarize_fixture", "worker_sources": {}, "devices": ("cpu",)}
HOST |= {"precision": {"cpu": "float32"}}

pytestmark = pytest.mark.contract


@pytest.fixture
def stand_in(tmp_path: Path) -> Iterator[None]:
    """Run `audio.diarize` on the stub of its default model, with a store of its own, and place both tasks on a CPU."""
    registry = Registry()
    for task in REGISTRY.tasks():
        registry.add_task(task)
        for backend in REGISTRY.backends(task.name):
            stood = task.name in ("audio.diarize", "video.localize_events")
            registry.add_backend(type(backend)(**{**dict(backend), **HOST}) if stood else backend)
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


def _entries(results: ResultSet) -> dict[str, object]:
    assert not results.failures, results.failures
    return {r.id: o.entries["turns"] for r, o in results if isinstance(o, Output)}


@pytest.mark.usefixtures("stand_in")
def test_recordings_in_another_form_stop_the_plan(folder: Path) -> None:
    """The refusal says what the model takes, how many recordings have which other form, and `convert=True`."""
    with pytest.raises(ApiError) as refused:
        sl.audio.Diarize().map(sl.Dataset.files(folder))
    said = str(refused.value)
    assert said.startswith("audio.diarize (pyannote) takes mono audio at 16000 Hz; 2 of 3 recordings have another form")
    assert "1 with 1 channel at 8000 Hz (such as 'c.wav')" in said
    assert "1 with 2 channels at 44100 Hz (such as 'b.wav')" in said
    assert "convert=True averages the channels and resamples to 16000 Hz" in said and 'op="select"' in said
    assert refused.value.envelope.code == "other_form"
    with pytest.raises(OtherForm, match="convert=True"):
        sl.plan(sl.audio.Diarize(), sl.Dataset.files(folder))


@pytest.mark.usefixtures("stand_in")
def test_convert_shares_its_results_with_the_pipeline_written_by_hand(
    folder: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """All recordings go through the steps, one line says so, and the stored results are the pipeline's."""
    results = sl.audio.Diarize().map(sl.Dataset.files(folder), convert=True)
    assert "2 of 3 recordings needed it, and all 3 go through it" in caplog.text
    assert _entries(results) == _entries(_by_hand(folder))
    assert _entries(results) == _entries(sl.run(sl.audio.Diarize(), sl.Dataset.files(folder), convert=True))


def _hub(files: dict[str, bytes], commit: str) -> type[BaseHTTPRequestHandler]:
    """Return the handler of a hub whose every repository holds `files` at `commit`."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            """Answer with the list of the files, or with one; any other path is not there."""
            digests = {name: hashlib.sha1(body, usedforsecurity=False).hexdigest() for name, body in files.items()}
            tree = [{"type": "file", "path": n, "size": len(b), "oid": digests[n]} for n, b in files.items()]
            name = self.path.partition(f"/resolve/{commit}/")[2]
            listed = f"/tree/{commit}" in self.path
            body = files.get(name, json.dumps(tree).encode() if listed else b"")
            self.send_response(200 if name in files or listed else 404)
            self.send_header("Content-Length", str(len(body)))
            if name in files:
                self.send_header("ETag", f'"{digests[name]}"')
                self.send_header("X-Repo-Commit", commit)
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)

        do_HEAD = do_GET  # noqa: N815 - the name http.server asks for

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - http.server's name
            """Print nothing."""

    return Handler


@pytest.fixture
def offline(stand_in: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:  # noqa: ARG001 - set first
    """Use an offline profile, an empty model cache and a hub on this computer, which only a fetch asks."""
    commit = CATALOGUE.default("audio.diarize").revision
    server = ThreadingHTTPServer(("127.0.0.1", 0), _hub({"config.yaml": b"pipeline: {}"}, commit))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    for name, value in {
        "ENDPOINT": url,
        "HUGGINGFACE_CO_URL_TEMPLATE": url + "/{repo_id}/resolve/{revision}/{filename}",
        "HF_HOME": str(tmp_path / "hf"),
        "HF_HUB_CACHE": str(tmp_path / "hf" / "hub"),
        "HF_XET_CACHE": str(tmp_path / "hf" / "xet"),
        "AGENT_HARNESSES_PATH": str(tmp_path / "hf" / "agents.json"),
        "HF_HUB_OFFLINE": False,
    }.items():
        monkeypatch.setattr(constants, name, value)
    roots = {"isolated": str(tmp_path / "envs"), "server": str(tmp_path / "envs")}
    offline = ExecutionProfile.load("laptop", {"devices": ["cpu"], "network": "offline", "env_roots": roots})
    try:
        with sl.use(execution=offline):
            yield
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.usefixtures("offline")
def test_an_offline_run_that_converts_is_refused_until_its_model_is_fetched(folder: Path) -> None:
    """The form is asked for first; the converted run is refused by its command, and runs after `fetch`."""
    model, data = CATALOGUE.default("audio.diarize").ref, sl.Dataset.files(folder)
    with pytest.raises(OtherForm, match="convert=True"):
        sl.run(sl.audio.Diarize(), data)
    with pytest.raises(NotOnThisComputer, match="this run is offline") as refused:
        sl.run(sl.audio.Diarize(), data, convert=True)
    assert f"- model {model} (used by 'call')" in str(refused.value)
    line = str(refused.value).splitlines()[-1]
    needed = f"signal.channels/numpy:cpu signal.resample/numpy-sinc:cpu audio.diarize/pyannote:cpu={model}"
    assert line == f"senselab fetch {needed} --profile YOUR_PROFILE.yaml"
    with pytest.raises(ApiError) as mapped:
        sl.audio.Diarize().map(data, convert=True)
    assert mapped.value.envelope.code == "not_on_this_computer"
    with pytest.warns(UserWarning, match="not on this computer"):
        planned = sl.plan(sl.audio.Diarize(), data, convert=True)
    assert sl.fetch(planned).fetched == (f"model {model}",)
    assert len(_entries(sl.run(sl.audio.Diarize(), data, convert=True))) == 3


@pytest.mark.usefixtures("offline")
def test_an_offline_plan_names_what_its_conversion_steps_lack(folder: Path) -> None:
    """A step that `convert=True` adds is looked at as every node is: here, one with an environment of its own."""
    held, registry = packaged(), Registry()
    for task in held.registry.tasks():
        registry.add_task(task)
        for backend in held.registry.backends(task.name):
            own = {"env": Env.isolated("pyannote"), "requirements": ()} if task.name == "signal.resample" else {}
            registry.add_backend(type(backend)(**{**dict(backend), **own}))
    use_packaged(replace(held, registry=registry))
    try:
        with pytest.warns(UserWarning, match="not on this computer"):
            lacking = sl.plan(sl.audio.Diarize(), sl.Dataset.files(folder), convert=True).missing_text
    finally:
        use_packaged(held)
    assert "- environment 'pyannote' for cpu (used by 'audio_rate')" in lacking
    assert f"- model {CATALOGUE.default('audio.diarize').ref} (used by 'call')" in lacking


@pytest.mark.usefixtures("stand_in")
def test_a_folder_becomes_a_table_of_who_spoke_when(folder: Path, tmp_path: Path) -> None:
    """From sound of three forms, beside a text file, to a CSV file with a line for each turn."""
    (folder / "notes.txt").write_text("a note")
    turns = sl.audio.Diarize().map(sl.Dataset.files(folder), convert=True).table("turns")
    turns.to_csv(tmp_path / "turns.csv")
    lines = (tmp_path / "turns.csv").read_text().splitlines()
    assert lines[0] == "record,start_s,end_s,label"
    assert [line.split(",")[0] for line in lines[1:]] == ["a.wav"] * 2 + ["b.wav"] * 2 + ["c.wav"] * 2
    assert max(row["end_s"] for row in turns if row["record"] == "b.wav") == 3.0


@pytest.mark.usefixtures("stand_in")
def test_convert_adds_nothing_when_every_recording_has_the_form(folder: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The plan, so its keys and results, is the one without `convert`, and nothing is logged."""
    caplog.set_level(logging.WARNING, "senselab")
    data = sl.Dataset.files([folder / "a.wav"])
    assert sl.plan(sl.audio.Diarize(), data, convert=True).hash == sl.plan(sl.audio.Diarize(), data).hash
    assert not caplog.records


def test_the_steps_change_no_sample_of_a_recording_in_the_form(folder: Path) -> None:
    """Averaging one channel and resampling to the rate it has give the samples of the file."""
    mono = sl.signal.channels(folder / "a.wav", op="mean").outputs["channels"]
    assert isinstance(mono, RegularSeries)
    rated = sl.signal.resample(mono, target_rate=16000).outputs["series"]
    assert isinstance(rated, RegularSeries)
    samples, _ = soundfile.read(folder / "a.wav", dtype="float32", always_2d=True)
    numpy.testing.assert_array_equal(rated.read(), samples.T)


@pytest.mark.usefixtures("stand_in")
def test_a_recording_that_cannot_be_read_stops_the_plan(folder: Path) -> None:
    """With `convert=True` too, and the error names its record."""
    (folder / "d.wav").write_bytes(b"RIFFxxxx")
    data = sl.Dataset.from_mapping({n: {"audio": folder / f"{n}.wav"} for n in "ad"})
    with pytest.raises(ApiError, match="record 'd'"):
        sl.audio.Diarize().map(data, convert=True)


def test_convert_says_what_it_cannot_do(folder: Path) -> None:
    """Two speakers are not made of one channel, a rate that no source states is not guessed, a pipeline has steps."""
    with pytest.raises(OtherForm, match="one speaker in each of its 2 channels") as refused:
        sl.plan(sl.audio.TurnTaking(), sl.Dataset.files([folder / "c.wav"]), convert=True)
    assert "rate" not in str(refused.value).split(". ")[1]
    with pytest.raises(ApiError, match="one task"):
        sl.plan(sl.Pipeline("p"), sl.Dataset.files(folder), convert=True)


def test_a_model_of_unknown_rate_is_not_converted_for(folder: Path) -> None:
    """The catalogue has no entry for it, so nothing says its rate, also when every file is mono."""
    task = sl.audio.SpeechToText(model="openai/whisper-tiny@" + "0" * 40)
    with pytest.raises(ValueError, match="states no rate"):
        sl.plan(task, sl.Dataset.files([folder / "c.wav"]), convert=True)
    assert sl.plan(task, sl.Dataset.files([folder / "c.wav"]))
    tools: dict[str, AnyTool] = {"model": task, "mine": str}
    compared = compare(tools, sl.Dataset.files(folder), lambda *_: 1.0, {"a.wav": "x"}, convert=True)
    assert [t.refusal is None for t in compared.tools] == [False, True]
    assert "states no rate" in str(compared.tools[0].refusal)


def test_a_call_of_a_task_for_two_speakers_names_the_step_that_parts_them(folder: Path) -> None:
    """A mono recording at the right rate needs a channel for each speaker and no resampling."""
    with pytest.raises(ApiError, match=r"Before it, use signal\.mask_by_label") as refused:
        sl.audio.turn_taking(folder / "a.wav")
    assert "resample" not in str(refused.value)


def test_one_recording_is_refused_before_a_model_starts(folder: Path) -> None:
    """A call says what the recording has and which tasks to use before it, and nothing of `convert`."""
    with pytest.raises(ApiError, match=r"this has 2 channels at 44100 Hz\. Before it, use signal\.channels") as refused:
        sl.audio.diarize(folder / "b.wav")
    assert "convert" not in str(refused.value)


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
    """A stereo file fails for the model alone; `convert=True` gives it what `.map` with it does, with its time."""
    data = sl.Dataset.files(folder)
    tools: dict[str, AnyTool] = {"model": sl.audio.Diarize(), "mine": str}
    known = dict.fromkeys(("a.wav", "b.wav", "c.wav"), "x")
    plain = compare(tools, data, lambda *_: 1.0, known)
    assert [(s.tool, s.scored, s.failed) for s in plain.scores] == [("model", 1, 2), ("mine", 3, 0)]
    said = {i.item: (i.fault_type, i.message) for i in plain.items if i.outcome == "failed"}
    assert said.keys() == {"b.wav", "c.wav"} and {kind for kind, _ in said.values()} == {"OtherForm"}
    assert "takes mono audio at 16000 Hz; this has 2 channels at 44100 Hz" in said["b.wav"][1]
    assert "compare(..., convert=True)" in said["b.wav"][1] and "signal.resample" in said["c.wav"][1]
    converted = compare(tools, data, lambda *_: 1.0, known, convert=True)
    assert [(s.tool, s.scored, s.failed) for s in converted.scores] == [("model", 3, 0), ("mine", 3, 0)]
    [model, _] = converted.tools
    assert (model.backend or "").startswith("pyannote@") and model.computed == 3 and model.compute_s is not None
    mapped = sl.audio.Diarize().map(data, convert=True)
    ends = [turns.end_ns for turns in converted.outputs["model"].values() if isinstance(turns, Intervals)]
    assert [r["end_s"] for r in mapped.table("turns")] == [float(e) / 1e9 for end in ends for e in end]


@pytest.mark.usefixtures("stand_in")
def test_sound_beside_a_video_is_refused_or_converted_at_planning(tmp_path: Path) -> None:
    """The rate the default model of `video.localize_events` takes is known before the model is loaded."""
    video = synth_video(tmp_path / "a.avi", frames=25)
    group = Audio.from_array(numpy.zeros((1, 44_100), numpy.float32), 44_100)
    row = {"video": video, "audio": group.model_copy(update={"anchor": video.anchor})}
    data = sl.Dataset.from_mapping({"a": row})
    task = sl.video.LocalizeEvents(instruction="List each x.", labels=(Label(name="x", definition="a sound"),))
    with pytest.raises(OtherForm, match="takes mono audio at 16000 Hz"):
        plan_map(session(), task, data, None)
    steps = plan_map(session(), task, data, None, convert=True).placement.nodes
    assert list(steps) == ["audio_mono", "audio_rate", "call"]


@pytest.mark.parametrize("first", range(4))
def test_only_what_cannot_be_converted_is_left_out_in_any_order(first: int) -> None:
    """The stereo files of a model for two speakers are resampled wherever the mono file is among them."""
    forms = [(1, 16_000), (2, 44_100), (2, 16_000), (2, 44_100)]
    noise, ids = numpy.random.default_rng(0), "abcd"
    sound = [Audio.from_array(noise.random(form, numpy.float32), form[1]) for form in forms[first:] + forms[:first]]
    data = sl.Dataset.from_mapping({i: {"audio": held} for i, held in zip(ids, sound, strict=True)})
    plan = functools.partial(plan_map, session(), sl.audio.TurnTaking(), bind=None, convert=True)
    planned, left = plan_readable(plan, data, tuple(data.records()))
    mono = ids[-first % 4]
    assert planned is not None and [*left] == [mono]
    assert sorted(r.id for r in planned.manifest.rows) == sorted(set(ids) - {mono})
