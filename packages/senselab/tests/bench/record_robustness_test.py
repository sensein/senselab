"""`scripts/record_robustness.py`: what each tool is tried on, what a record may hold, and when a run stops."""

import importlib.util
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from senselab._api.call import ConfiguredTask
from senselab._api.facade import plan_on, session
from senselab._api.packaged import CATALOGUE
from senselab.evaluation.robustness import CheckRow, RobustnessCheck
from senselab.evaluation.tools import Answer, ToolRow, _session_of
from senselab.reference import _robustness_tools as tools
from senselab.reference._robustness_tools import ToolId
from senselab_core.kernel.dataset import Record
from senselab_core.kernel.declare import BackendSpec
from senselab_core.runtime.datasets import from_records
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.planner import one_node_graph
from senselab_core.runtime.profiles import NoDevice
from senselab_core.testing.contracts import contract_items

pytestmark = pytest.mark.logic

ROOT = Path(__file__).resolve().parents[4]
LICENSED = {
    "akhaliq/RetinaFace-R50",
    "maai-kyoto/vap_en_kyoto",
    "j-hartmann/emotion-english-distilroberta-base",
    "coml/VTC-2",
}
"""The models of the catalogue whose authors state no license."""


@pytest.fixture(autouse=True)
def _outside_a_job(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests start tools however little time is left of the Slurm job they run in."""
    for name in ("SLURM_JOB_END_TIME", "SLURM_JOB_ID"):
        monkeypatch.delenv(name, raising=False)


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("record_robustness", ROOT / "scripts" / "record_robustness.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["record_robustness"] = module
    spec.loader.exec_module(module)
    return module


script: Any = _module()
TOOLS = tools.tool_ids()
QC = ToolId("signal.qc", "numpy")
HOST: dict[str, Any] = {"cpu_count": 8, "memory_bytes": 2**36, "apple_silicon": False, "platform": "linux-x86_64"}
CARD = GpuInfo(name="NVIDIA H100", memory_bytes=80 * 2**30, driver=None)


@pytest.mark.parametrize("tool", TOOLS, ids=lambda t: t.stem)
def test_every_tool_has_a_source_for_each_input_and_can_be_configured(tool: ToolId) -> None:
    """A new task fails here until `scripts/data/robustness_records.yaml` says where its inputs come from."""
    producers = tools.settings(ROOT)["producers"]
    ports = tools.sources(ROOT, tool)
    assert set(ports) == set(tools.types_of(tool))
    for port, source in [(port, part) for port, whole in ports.items() for part in tools.parts(whole)]:
        if source in producers:
            made = tools.spec(producers[source]["task"]).outputs[producers[source]["output"]]
            read = tools.types_of(tool)[port]
            one = read.removeprefix("list[").rstrip("]")
            taken = {
                "Embedded": ("Embedding", "EmbeddingRows"),
                "LabelScores": ("Intervals", "TextSpans"),
                "RegularSeries": ("RegularSeries", "RegularRecording"),
                "Text": ("PlainText", "Transcript"),
            }.get(one, (one,))
            assert made.removeprefix("list[").rstrip("]") in taken
        else:
            assert source in (tools.RECORDING, tools.MADE)
    for name in tools.needed(ROOT, tool):
        script.configured(tools.maker(ROOT, name), tools.params_of(ROOT, tools.maker(ROOT, name)))
    assert script.configured(tool, tools.params_of(ROOT, tool)).name == tool.task
    assert tools.recordings_for(ROOT, tool) or tools.kind_of(ROOT, tool) == "made"


def _placed(tool: ToolId, task: ConfiguredTask, hardware: HardwareInfo) -> BackendSpec:
    """Return the backend that `task`, configured for `tool`, is planned on, on a host with `hardware`."""
    [item] = contract_items(tools.spec(tool.task), ids=("a",), backend=tool.declared() if tool.backend else None)
    graph = one_node_graph(task._task_call(), task.registry, every_port=True)
    current = _session_of(task, tool.backend or None, session())
    planned = plan_on(current, graph, from_records([item]), hardware=hardware)
    [node] = planned.placement.nodes.values()
    backends: Sequence[BackendSpec] = task.registry.backends(task.name)
    return next(b for b in backends if b.name == node.backend)


@pytest.mark.parametrize("cards", [(), (CARD,)], ids=["cpu", "gpu"])
@pytest.mark.parametrize("tool", [t for t in TOOLS if not tools.left_out(ROOT, t)], ids=lambda t: t.stem)
def test_every_tool_and_what_makes_its_inputs_is_planned_on_the_backend_asked_for(
    tool: ToolId, cards: tuple[GpuInfo, ...]
) -> None:
    """On a host with a GPU, and without one if a backend runs there."""
    host = HardwareInfo(**HOST, gpus=cards)
    for used in [tool, *(tools.maker(ROOT, name) for name in tools.needed(ROOT, tool))]:
        task = script.configured(used, tools.params_of(ROOT, used))
        backends = [b for b in task.registry.backends(used.task) if used.backend in ("", b.name)]
        defaults = {name for e in CATALOGUE.entries if used.task in e.default_for for name in e.backends}
        if not used.backend and defaults:
            backends = [b for b in backends if b.name in defaults]  # a call with no model takes the default
        if not cards and not any("cpu" in b.devices for b in backends):
            with pytest.raises(NoDevice):
                _placed(used, task, host)
        else:
            placed = _placed(used, task, host)
            assert placed.name == used.backend or not used.backend


@pytest.mark.parametrize("name", sorted(tools.settings(ROOT)["producers"]))
def test_a_tool_that_makes_an_input_reads_the_recordings_it_is_given(name: str) -> None:
    """On the backend it is planned on: some backends of a task read videos, the others sounds."""
    used = tools.maker(ROOT, name)
    given = {tools.kind_of(ROOT, t) for t in TOOLS if name in tools.needed(ROOT, t)} - {"made"}
    host = HardwareInfo(**HOST, gpus=(CARD,))
    placed = _placed(used, script.configured(used, tools.params_of(ROOT, used)), host)
    types = tools.types_of(ToolId(used.task, placed.name, used.model))
    read = {types[port] for port, source in tools.producer_sources(ROOT, name).items() if source == tools.RECORDING}
    assert not read or all(("Video" in read) == (kind == "video") for kind in given)


def test_every_setting_of_a_source_names_something() -> None:
    """A port, a producer or a recording that is gone does not stay in the file."""
    held = tools.settings(ROOT)
    ports = {
        f"{name}.{port}" for t in TOOLS for name in (t.task, f"{t.task}--{t.backend}") for port in tools.types_of(t)
    }
    used = {name for t in TOOLS for name in tools.needed(ROOT, t)}
    given = {(task, backend) for task, params in held["params"].items() for backend in params}
    assert given <= {(t.task, t.backend) for t in TOOLS}
    assert set(held["ports"]) <= ports and used == set(held["producers"])
    names = [name for kind in held["recordings"].values() for name in kind]
    assert len(names) == len(set(names))
    for what in (w for kind in held["recordings"].values() for w in kind.values() if "manifest" in w):
        assert what["file"] in {f.path for f in tools.manifest(ROOT, what["manifest"]).files}


def test_a_model_without_a_stated_license_is_left_out_with_whatever_it_feeds() -> None:
    """The others run, also those for research alone; a task the settings name is not tried."""
    out = {t: why for t in TOOLS if (why := tools.left_out(ROOT, t))}
    assert {t.model for t in out if t.model} == LICENSED
    named = {"metrics.cca", "metrics.cka", "signal.detect_peaks"}
    assert {t.task for t in out if t.model is None} == {"audio.turn_taking_events", *named}
    assert all("state no license" in why for t, why in out.items() if t.task not in named)


def test_the_models_a_backend_loads_beside_its_own_count_for_the_license() -> None:
    """MaAI states one for its models, and none is stated for the encoder they load."""
    [tool] = [t for t in TOOLS if t.task == "audio.turn_taking"]
    assert "librilight" in (tools.left_out(ROOT, tool) or "")
    [canary] = [t for t in TOOLS if t.backend == "canary-qwen"]
    assert [m.id for m in tools.models(ROOT, canary)] == [canary.model, "Qwen/Qwen3-1.7B"]


def test_a_gated_model_is_named_until_its_terms_are_accepted() -> None:
    """A task fed by the default diarizer needs no sign-up, as that model has none."""
    diarize = next(t for t in TOOLS if t.backend == "pyannote")
    fed = next(t for t in TOOLS if t.task == "labels.overlaps")
    assert tools.gated(ROOT, diarize, lambda _: False) == diarize.model
    assert tools.gated(ROOT, diarize, lambda _: True) is None
    assert tools.gated(ROOT, fed, lambda _: False) is None


def test_every_task_tried_on_sound_is_said_to_be_for_children_or_not() -> None:
    """A new one is given no child's recording, and fails here until it is in a list."""
    held = tools.settings(ROOT)
    tried = {t.task for t in TOOLS if tools.kind_of(ROOT, t) == "audio"}
    allowed, kept = set(held["for_children"]), set(held["not_for_children"])
    assert all(held[name] == sorted(held[name]) for name in ("for_children", "not_for_children"))
    assert not allowed & kept and tried <= allowed | kept and kept <= tried
    for task in allowed:
        spec = tools.spec(task)
        assert not any("Embedding" in kind for kind in {*spec.inputs.values(), *spec.outputs.values()})
        assert not any(word in task for word in ("speaker", "diariz", "embedding", "turn", "voice_c"))


@pytest.mark.parametrize("tool", TOOLS, ids=lambda t: t.stem)
def test_a_childs_recording_is_only_for_the_tasks_named(tool: ToolId) -> None:
    """Of the tool and of every one that makes an input."""
    tasks = {tool.task, *(tools.maker(ROOT, n).task for n in tools.needed(ROOT, tool))}
    given = [what for what in tools.recordings_for(ROOT, tool).values() if what.get("child")]
    kept = tasks & set(tools.settings(ROOT)["not_for_children"])
    assert bool(given) == (tools.kind_of(ROOT, tool) == "audio" and not kept)
    assert all(what["status_only"] for what in given)


def _check(*rows: CheckRow) -> RobustnessCheck:
    return RobustnessCheck(rows, (), (ToolRow("t", "task", device="cpu", compute_s=1.25),), {}, (), {}, {})


def test_a_record_holds_only_the_status_of_a_child_and_no_message_on_a_real_recording() -> None:
    """The message of an error can quote the recording, a path or this machine."""
    tool = next(t for t in TOOLS if t.task == "signal.qc")
    tried = script.Recordings({n: None for n in ("clean", "noise", "meeting", "child_1")}, {}, {"clean", "noise"})
    broken: dict[str, Any] = {"status": "failed", "fault_type": "ValueError", "repeat": "same"}
    rows = [CheckRow(tool.stem, n, reason="said hello", **broken) for n in ("clean", "meeting", "child_1")]
    private = CheckRow(tool.stem, "noise", reason="no file /scratch/somebody/a.wav", **broken)
    made = script.record(tool, _check(*rows, private), tried, "cpu")
    held = {t.recording: t for t in made.tried}
    assert (held["clean"].reason, held["noise"].reason, held["meeting"].reason) == ("said hello", "", "")
    assert (held["meeting"].fault_type, held["meeting"].repeat) == ("ValueError", "same")
    assert held["child_1"].model_dump(exclude_defaults=True) == {
        "recording": "child_1",
        "status": "failed",
        "status_only": True,
    }


def test_an_output_with_nothing_in_it_is_told_from_one_also_on_a_real_recording() -> None:
    """With the parts that are missing."""
    rows = [
        CheckRow("t", "clean", "ran", missing=("f0",)),
        CheckRow("t", "meeting", "ran", empty=True),
        CheckRow("t", "child_1", "ran", empty=True, missing=("f0",)),
    ]
    made = script.record(
        QC, _check(*rows), script.Recordings(dict.fromkeys(["clean", "meeting", "child_1"]), {}, {"clean"}), "x"
    )
    assert [(t.status, t.missing) for t in made.tried] == [("ran", ("f0",)), ("empty", ()), ("empty", ())]


@pytest.mark.parametrize(("placed", "said"), [("cuda", "A GPU"), ("cpu", "cpu")])
def test_the_device_is_the_one_the_tool_was_placed_on(placed: str, said: str) -> None:
    """A tool that refuses everything, or whose model is served by another process, reports no GPU memory."""
    found = RobustnessCheck(
        (CheckRow("t", "clean", "refused"),), (), (ToolRow("t", "task", device=placed),), {}, (), {}, {}
    )
    assert script.record(QC, found, script.Recordings({"clean": None}, {}, {"clean"}), "A GPU").device == said


class _Producer:
    """Stands for `prepare`: gives each recording the next answer of a list, and counts the runs."""

    def __init__(self, *answers: Answer | str) -> None:
        self.answers, self.runs = answers, 0

    def __call__(self, name: str, tool: object, reading: Any) -> Any:  # noqa: ANN401, ARG002 - as `prepare`
        self.runs += 1
        ids = [r.id for r in reading.records]
        if isinstance(self.answers[0], str):
            return lambda: (ToolRow(name, "task", refusal=self.answers[0]), {})
        return lambda: (ToolRow(name, "task"), dict(zip(ids, self.answers, strict=False)))


def _broke(message: str) -> Answer:
    return Answer(none="failed", fault=FaultRecord.from_exception(ValueError(message)))


FULL = "[Errno 28] No space left on device"
GIVEN: dict[str, Record] = {
    r.id: r for r in from_records([{"id": i, "inputs": {"recording": i}} for i in ("a", "b")]).records()
}


def test_what_a_producer_gave_is_read_by_the_next_tool_and_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also that it broke on a recording, which its dependents name."""
    producer = _Producer(Answer({"windows": 7}), _broke("odd"))
    monkeypatch.setattr(script, "prepare", producer)
    for _ in range(2):
        made = script.produced(["windows"], GIVEN, tmp_path)["windows"]
    assert (made["a"].status, made["a"].value, made["b"].status, made["b"].value) == ("ran", 7, "failed", None)
    assert producer.runs == 1
    assert script._without({"windows": made}, GIVEN) == {"b": "signal.windows"}


def test_a_producer_that_breaks_on_everything_is_named_and_not_run_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next tool that needs it is told at once."""
    producer = _Producer(_broke("odd"), _broke("odd"))
    monkeypatch.setattr(script, "prepare", producer)
    for _ in range(2):
        with pytest.raises(
            script.NotTried, match="signal.windows, which makes windows, failed on every recording: odd"
        ):
            script.produced(["windows"], GIVEN, tmp_path)
    assert producer.runs == 1


def test_a_producer_the_machine_stopped_is_tried_again_by_produce_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tool that needs it is not tried."""
    producer = _Producer(Answer({"windows": 7}), _broke(FULL))
    monkeypatch.setattr(script, "prepare", producer)
    for _ in range(2):
        with pytest.raises(script.NotTried, match="kept from 1 recordings"):
            script.produced(["windows"], GIVEN, tmp_path)
    assert producer.runs == 1
    assert script.make_all([], tmp_path) == 0
    producer.answers = (Answer({"windows": 8}),)
    assert script.produced(["windows"], GIVEN, tmp_path)["windows"]["b"].value == 8 and producer.runs == 2


def test_a_producer_without_a_device_here_is_read_from_a_run_elsewhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is kept of the refusal."""
    monkeypatch.setattr(script, "prepare", _Producer("no GPU"))
    with pytest.raises(script.NotTried, match="text.pii_spans, which makes pii, cannot run here: no GPU"):
        script.produced(["pii"], GIVEN, tmp_path)
    monkeypatch.setattr(script, "prepare", _Producer(Answer({"spans": 1}), Answer({"spans": 2})))
    script.produced(["pii"], GIVEN, tmp_path)
    monkeypatch.setattr(script, "prepare", _Producer("no GPU"))
    assert {i: m.value for i, m in script.produced(["pii"], GIVEN, tmp_path)["pii"].items()} == {"a": 1, "b": 2}


def test_a_recording_is_said_to_lack_the_first_thing_that_was_not_made_for_it() -> None:
    """A transcript that was refused, not the spans that are made from it."""
    lost = {"b": script.Made("refused")}
    made = {"transcript": lost, "spoken_pii": {}}
    assert script._without(made, ["b"]) == {"b": "audio.speech_to_text"}


@pytest.mark.parametrize(("left", "late"), [(None, False), (899.0, True), (901.0, False)])
def test_nothing_is_kept_from_the_end_of_a_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, left: float | None, late: bool
) -> None:
    """In which a worker takes no work, so that what a tool did not answer says nothing about it."""
    monkeypatch.setattr(script, "seconds_left", lambda: left)
    monkeypatch.setattr(script, "prepare", _Producer(Answer({"windows": 7}), _broke("odd")))
    if late:
        with pytest.raises(script.NotTried, match="its job had 899 s left"):
            script.produced(["windows"], GIVEN, tmp_path)
    else:
        script.produced(["windows"], GIVEN, tmp_path)
    assert bool(list(tmp_path.rglob("*.pickle"))) is not late


def test_a_tool_that_ran_into_the_end_of_its_job_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not even the full result."""
    monkeypatch.setattr(script, "seconds_left", lambda: 600.0)
    monkeypatch.setattr(script, "recordings", lambda *_: script.Recordings(GIVEN, {}, set()))
    rows = _check(CheckRow("t", "a", "ran"), CheckRow("t", "b", "blocked", FULL))
    monkeypatch.setattr(script, "check_robustness", lambda *_: rows)
    with pytest.raises(script.NotTried, match="its job had 600 s left"):
        script.check(QC, tmp_path)
    assert not list(tmp_path.rglob("check.json"))


@pytest.mark.parametrize("spare", [-1, 1])
def test_no_tool_is_started_that_could_run_into_the_end_of_its_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], spare: int
) -> None:
    """The time a tool may take and the last part of the job, in which nothing is kept, must be left."""
    needed = script.CheckSettings().time_limit_s + tools.settings(ROOT)["tool_s"]
    monkeypatch.setattr(script, "seconds_left", lambda: needed + spare)
    monkeypatch.setattr(script, "bounded", lambda *_: 0)
    args = script.argparse.Namespace(work=tmp_path, out=tmp_path / "out", profile=None, produce=False)
    assert script._run_all([QC], args) == (1 if spare < 0 else 0)
    assert capsys.readouterr().err == (f"not started: {QC.stem}\n" if spare < 0 else "")


def test_making_all_inputs_goes_on_after_a_tool_and_says_which_lack_some(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """And returns an error."""
    asked = [t for t in TOOLS if t.task in ("signal.spans", "signal.summarize", "signal.detect_peaks")]
    monkeypatch.setattr(script, "recordings", lambda *_: script.Recordings(GIVEN, {}, set()))
    monkeypatch.setattr(script, "produced", lambda names, *_: _raise("no disk") if "windows" in names else {})
    assert script.make_all(asked, tmp_path) == 1
    said = capsys.readouterr()
    assert said.out == "made the inputs of signal.summarize--numpy\n"
    assert said.err == "not made for signal.spans--numpy: no disk\n"


def _raise(message: str) -> None:
    raise script.NotTried(message)


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_a_lack_of_gpu_memory_has_a_word_of_its_own(device: str) -> None:
    """Of a child's recording, too; on the CPU the same type is an error."""
    rows = [CheckRow("t", name, "failed", fault_type="ResourceExhausted") for name in ("clean", "child_1")]
    found = RobustnessCheck(tuple(rows), (), (ToolRow("t", "task", device=device),), {}, (), {}, {})
    made = script.record(QC, found, script.Recordings(dict.fromkeys(["clean", "child_1"]), {}, {"clean"}), "x")
    assert {t.status for t in made.tried} == {"out_of_memory" if device == "cuda" else "failed"}


FOUR = {r.id: r for r in from_records([{"id": i, "inputs": {"recording": i}} for i in "abcd"]).records()}


@pytest.mark.parametrize(
    ("full", "answers", "flags"),
    [("d", "xxxy", []), ("cd", "xxxx", ["same_answer"])],
    ids=["same at first", "too few at first"],
)
def test_a_tool_the_machine_stopped_is_run_whole_again(  # noqa: PLR0913 - what a run is made of
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full: str, answers: str, flags: list[str]
) -> None:
    """What is said of all recordings together is of all of them, not of those before the disk was full."""
    said = dict(zip(FOUR, answers, strict=True))
    lacking = set(full)

    def answer(series: str) -> str:
        if series in lacking:
            raise OSError(28, "No space left on device")
        return f"the answer {said[series]}"

    monkeypatch.setattr(script, "recordings", lambda *_: script.Recordings(FOUR, {}, set()))
    monkeypatch.setattr(script, "_tool", lambda *_: script.Tool(answer))
    with pytest.raises(script.NotTried, match=f"kept from {len(full)} recordings"):
        script.check(QC, tmp_path)
    lacking.clear()
    found, _ = script.check(QC, tmp_path)
    assert [(i.recording, i.status) for i in found.items] == [(i, "ran") for i in FOUR]
    assert [f.kind for f in found.flags if f.recording is None] == flags


def test_a_recording_that_ended_the_process_is_named(capsys: pytest.CaptureFixture[str]) -> None:
    """The host may have run out of memory."""
    script._say_crashed(
        QC, _check(CheckRow("t", "a", "ran"), CheckRow("t", "b", "failed", fault_type="JobCrashedWorker"))
    )
    assert "its process died on b" in capsys.readouterr().out


def test_a_run_ends_with_the_tools_that_have_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Those not tried apart from those that broke."""
    codes = iter([0, script.NOT_TRIED, 1])
    monkeypatch.setattr(script, "bounded", lambda *_: next(codes))
    asked = [t for t in TOOLS if t.task in ("signal.qc", "signal.filter", "signal.envelope")]
    args = script.argparse.Namespace(work=tmp_path, out=tmp_path / "out", profile=None, produce=False)
    assert script._run_all(asked, args) == 1
    assert capsys.readouterr().err == f"not tried: {asked[1].stem}\nbroke: {asked[2].stem}\n"


def test_a_run_ends_with_what_became_of_the_recordings_of_each_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tool that failed on all of them has a record, so that it ended as `done` says nothing of it."""
    tried = [{"recording": "clean", "status": "failed", "fault_type": "TypeError"}]
    monkeypatch.setattr(script, "bounded", lambda *_: 0)
    script._write(script.Recorded.model_validate({**script.blank(QC), "kind": "audio", "tried": tried}), tmp_path)
    args = script.argparse.Namespace(work=tmp_path / "work", out=tmp_path, profile=None, produce=False)
    script._run_all([QC], args)
    said = capsys.readouterr().out.splitlines()
    assert said[-1] == f"{QC.stem}: 1 failed; NOT SHOWN TO RUN"
    assert script.main(["--task", QC.task, "--summary", "--out", str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines() == said[-1:]


@pytest.mark.parametrize("code", [1, -9], ids=["error", "signal"])
@pytest.mark.parametrize("before", ["none", "ran", "damaged"])
def test_a_tool_whose_process_died_is_said_to_have_crashed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], before: str, code: int
) -> None:
    """At the end of the run and on the page, whatever record it had; what it had is not of this run."""
    monkeypatch.setattr(script, "bounded", lambda *_: code)
    for name in ("scripts", "benchmarks"):
        (tmp_path / name).symlink_to(script.ROOT / name)
    out = tmp_path / script.records.RECORDS
    if before != "none":
        script._write(_record(commit="0" * 40), out)
    if before == "damaged":
        (out / f"{QC.stem}.json").write_text("{", encoding="utf-8")
    args = script.argparse.Namespace(work=tmp_path / "work", out=out, profile=None, produce=False)
    assert script._run_all([QC], args) == 1
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith(f"{QC.stem}: CRASHED on ") and ("; of before, at 000000000000" in last) == (before == "ran")
    page, counted = script.records.runs_on(tmp_path), script.records.counts(tmp_path)
    assert ("The last try, on" in page) == (before == "ran") and ("crashed on 20" in page) == (before != "ran")
    assert ("1 crashed before it had a result" in counted) == (before != "ran")


def test_a_run_says_of_a_record_it_cannot_read(tmp_path: Path) -> None:
    """In the place of what became of the recordings."""
    (tmp_path / f"{QC.stem}.json").write_text("{", encoding="utf-8")
    assert script._summary([QC], tmp_path) == f"{QC.stem}: ITS RECORD CANNOT BE READ"


def test_a_run_that_used_up_its_hours_names_what_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The tool it stopped, those it did not come to, and those that ended without a record before."""
    codes = iter([script.NOT_TRIED, None])
    monkeypatch.setattr(script, "bounded", lambda *_: next(codes))
    asked = [t for t in TOOLS if t.task in ("signal.qc", "signal.filter", "signal.envelope", "signal.spans")]
    args = script.argparse.Namespace(work=tmp_path, out=tmp_path / "out", profile=None, produce=False)
    assert script._run_all(asked, args) == 3  # noqa: PLR2004 - its exit code
    first, second, *rest = (t.stem for t in asked)
    said = capsys.readouterr().err.splitlines()
    assert said[-3:] == [f"not tried: {first}", f"stopped: {second}", f"not started: {', '.join(rest)}"]
    assert "GPU hours are used up" in said[0]


def test_a_list_of_embeddings_has_that_of_the_recording_and_that_of_clean() -> None:
    """A mean or a grouping is of more than one."""
    [mean] = [t for t in TOOLS if t.task == "audio.embedding_mean"]
    ports, types = tools.sources(ROOT, mean), tools.types_of(mean)
    value = contract_items(tools.spec(mean.task), ids=("x",))[0]["inputs"]["embeddings"][0]
    made = {
        "embedding": {"a": script.Made("ran", value)},
        "clean_embedding": {i: script.Made("ran", value) for i in GIVEN},
    }
    bound = script._bound(GIVEN["a"], ports, types, made)
    assert len(bound.inputs["embeddings"].value) == 2  # noqa: PLR2004 - its own and that of `clean`
    assert script._bound(GIVEN["b"], ports, types, made) is None
    assert script._without(made, GIVEN) == {"b": "audio.embeddings"}


def test_a_tool_that_takes_a_list_of_texts_is_given_each_text_as_a_list_of_one() -> None:
    """It is tried on the texts, as a tool that takes one text is."""
    decide = next(t for t in TOOLS if t.task == "text.decide")
    assert tools.kind_of(ROOT, decide) == "text"
    [record] = from_records([{"id": "a", "inputs": {tools.RECORDING: "Yes."}}]).records()
    bound = script._bound(record, tools.sources(ROOT, decide), tools.types_of(decide), {})
    assert [text.content for text in bound.inputs["texts"].value] == ["Yes."]


def test_a_check_the_machine_disturbed_leaves_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its exit code is an error, and is told from a crash."""
    found = _check(CheckRow("t", "clean", "ran"), CheckRow("t", "noise", "blocked", FULL))
    monkeypatch.setattr(script, "check_robustness", lambda *_: found)
    monkeypatch.setattr(script, "recordings", lambda *_: script.Recordings(GIVEN, {}, set()))
    asked = ["--task", QC.task, "--work", str(tmp_path), "--out", str(tmp_path / "out"), "--child"]
    assert script.main(asked) == script.NOT_TRIED
    assert "was not tried: it was kept from 1 recordings: [Errno 28]" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_a_job_with_too_little_time_for_a_worker_leaves_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The check itself says that the machine kept the tool from being tried, whatever the script knows of the job."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("SLURM_JOB_END_TIME", str(time.time() + 600))
    monkeypatch.setattr(script, "seconds_left", lambda: None)
    [item] = contract_items(tools.spec(QC.task), ids=("clean",), backend=QC.declared())
    [sound] = item["inputs"].values()
    given = {r.id: r for r in from_records([{"id": "clean", "inputs": {tools.RECORDING: sound}}]).records()}
    monkeypatch.setattr(script, "recordings", lambda *_: script.Recordings(given, {}, set()))
    asked = ["--task", QC.task, "--work", str(tmp_path), "--out", str(tmp_path / "out"), "--child"]
    assert script.main(asked) == script.NOT_TRIED
    said = capsys.readouterr().err
    assert "it was kept from 1 recordings: this Slurm job has" in said and "use a longer job" in said
    assert not (tmp_path / "out").exists()


def test_a_recording_that_cannot_be_fetched_keeps_a_tool_from_being_tried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A condition senselab cannot make does not."""

    def absent(*_: object) -> Path:
        raise OSError("server down")

    monkeypatch.setattr(script, "conditions", lambda _: ())
    monkeypatch.setattr(script, "fetched", absent)
    given = from_records([{"id": "clean", "inputs": {"audio": "x"}}])
    monkeypatch.setattr(script, "recordings_of", lambda asked, _: (given, {c.name: _fault(c) for c in asked}))
    with pytest.raises(script.NotTried, match="could not be fetched: server down"):
        script.recordings(QC, tmp_path, tmp_path)


def _fault(condition: Any) -> FaultRecord:  # noqa: ANN401 - a Condition
    try:
        condition.make(Path())
    except OSError as error:
        return FaultRecord.from_exception(error)
    raise AssertionError(condition.name)


def test_a_run_stops_when_the_hours_of_all_runs_are_used(tmp_path: Path) -> None:
    """The time of a run that is over counts, and one that uses up the rest is ended."""
    done = [sys.executable, "-c", ""]
    endless = [sys.executable, "-c", "import signal; signal.pause()"]
    ticks = iter(range(0, 10**6, 1800))
    assert script.bounded(done, tmp_path, 1, 30, clock=lambda: 0.0) == 0
    assert script.bounded(endless, tmp_path, 1, 0.05, clock=lambda: float(next(ticks))) is None
    assert script.used_hours(tmp_path) >= 1
    assert script.bounded(done, tmp_path, 1, 30) is None


def test_a_tool_that_can_use_a_gpu_is_not_recorded_without_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its record would say that it cannot run, or that it is slow."""
    monkeypatch.setattr(script, "gpu_name", lambda: None)
    assert script.main(["--task", "audio.diarize", "--work", str(tmp_path)]) == 1
    assert "has no GPU" in capsys.readouterr().err


def _record(**changes: object) -> Any:  # noqa: ANN401 - a Recorded
    return script.replaced(script.blank(QC) | {"tried": [{"recording": "clean", "status": "ran"}]}, **changes)


def test_a_tool_with_a_record_of_this_commit_is_done(tmp_path: Path) -> None:
    """One of another commit, or whose last try crashed, is made again."""
    assert not script.is_done(QC, tmp_path)
    script._write(_record(), tmp_path)
    assert script.is_done(QC, tmp_path)
    script.mark_failed(QC, tmp_path)
    assert not script.is_done(QC, tmp_path)
    script._write(_record(commit="0" * 40), tmp_path)
    assert not script.is_done(QC, tmp_path)


def test_a_damaged_record_stops_its_own_tool_alone(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Half a file is made again."""
    path = tmp_path / f"{QC.stem}.json"
    path.write_text('{"format": "robust', encoding="utf-8")
    assert not script.is_done(QC, tmp_path) and "is damaged" in capsys.readouterr().err
    script._write(_record(), tmp_path)
    assert script.is_done(QC, tmp_path) and [p.name for p in tmp_path.iterdir()] == [path.name]
