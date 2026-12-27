"""`scripts/record_robustness.py`: what each tool is tried on, what a record may hold, and when a run stops."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from senselab.evaluation.robustness import CheckRow, RobustnessCheck
from senselab.evaluation.tools import ToolRow
from senselab.reference import _robustness as records
from senselab.reference._robustness import ToolId

pytestmark = pytest.mark.logic

ROOT = Path(__file__).resolve().parents[4]
LICENSED = {"maai-kyoto/vap_en_kyoto", "j-hartmann/emotion-english-distilroberta-base"}
"""The models of the catalogue whose authors state no license."""


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("record_robustness", ROOT / "scripts" / "record_robustness.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["record_robustness"] = module
    spec.loader.exec_module(module)
    return module


script: Any = _module()
TOOLS = records.tool_ids()


@pytest.mark.parametrize("tool", TOOLS, ids=lambda t: t.stem)
def test_every_tool_has_a_source_for_each_input_and_can_be_configured(tool: ToolId) -> None:
    """A new task fails here until `scripts/data/robustness_records.yaml` says where its inputs come from."""
    producers = script._settings()["producers"]
    ports = script.sources(tool)
    assert set(ports) == set(script._types(tool))
    for port, source in ports.items():
        if source in producers:
            made = script._spec(producers[source]["task"]).outputs[producers[source]["output"]]
            assert made.removeprefix("list[").rstrip("]") == script._types(tool)[port].removeprefix("list[").rstrip("]")
        else:
            assert source in (script.RECORDING, script.MADE)
    for name in script.needed(tool):
        script.configured(script._made_with(name))
    assert script.configured(tool).name == tool.task
    assert script.recordings_for(tool) or script.kind_of(tool) == "made"


def test_every_setting_of_a_source_names_something() -> None:
    """A port, a producer or a recording that is gone does not stay in the file."""
    held = script._settings()
    ports = {f"{t.task}.{port}" for t in TOOLS for port in script._types(t)}
    used = {name for t in TOOLS for name in script.needed(t)}
    assert set(held["ports"]) <= ports and used == set(held["producers"])
    names = [name for kind in held["recordings"].values() for name in kind]
    assert len(names) == len(set(names))
    for what in (w for kind in held["recordings"].values() for w in kind.values() if "manifest" in w):
        assert what["file"] in {f.path for f in records.manifest(ROOT, what["manifest"]).files}


def test_a_model_without_a_stated_license_is_left_out_with_whatever_it_feeds() -> None:
    """The others run, also those for research alone."""
    out = {t: why for t in TOOLS if (why := script.left_out(t, lambda _: True))}
    assert {t.model for t in out if t.model} == LICENSED
    assert [t.task for t in out if t.model is None] == ["audio.turn_taking_events"]
    assert all("state no license" in why for why in out.values())


def test_a_gated_model_whose_terms_were_not_accepted_is_left_out() -> None:
    """With what it feeds, by name."""
    diarize = next(t for t in TOOLS if t.backend == "pyannote")
    fed = next(t for t in TOOLS if t.task == "labels.overlaps")
    assert "were not accepted" in script.left_out(diarize, lambda _: False)
    assert "made by audio.diarize" in script.left_out(fed, lambda _: False)


@pytest.mark.parametrize("tool", TOOLS, ids=lambda t: t.stem)
def test_no_tool_about_speakers_gets_a_childs_recording(tool: ToolId) -> None:
    """None that diarizes, embeds, compares or groups, nor one that is fed by those."""
    names = {tool.task, *(script._made_with(n).task for n in script.needed(tool))}
    about = {"audio.diarize", "audio.turn_taking"} | {n for n in names if "embedding" in n or "speaker" in n}
    given = {name for name in script.recordings_for(tool) if name.startswith("child")}
    assert not (names & about and given)
    assert bool(given) == (script.kind_of(tool) == "audio" and not names & about)


def _check(*rows: CheckRow) -> RobustnessCheck:
    return RobustnessCheck(rows, (), (ToolRow("t", "task", backend="numpy@1", compute_s=1.25),), {}, (), {}, {})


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


def test_a_recording_without_an_input_was_not_tried() -> None:
    """The tool that makes the input gave none."""
    tool = next(t for t in TOOLS if t.task == "signal.changes")
    ran = CheckRow(tool.stem, "clean", "ran")
    made = script.record(tool, _check(ran), script.Recordings({"clean": None, "silence": None}, {}, {"silence"}), "cpu")
    assert [(t.recording, t.status) for t in made.tried] == [("clean", "ran"), ("silence", "not_run")]
    assert made.inputs == {"measures": "signal.qc"}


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


def test_a_tool_with_a_record_of_this_commit_is_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One of another commit, or of other recordings, is made again."""
    tool = next(t for t in TOOLS if t.task == "signal.qc")
    assert not script.is_done(tool, tmp_path)
    blank = script.blank(tool)
    script._write(script.replaced(blank, left_out="this test"), tmp_path)
    assert script.is_done(tool, tmp_path)
    script._write(script.replaced(blank | {"commit": "0" * 40}, left_out="this test"), tmp_path)
    assert not script.is_done(tool, tmp_path)
