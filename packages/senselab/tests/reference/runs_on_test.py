"""The "Runs on" page: what a committed record may hold, and what the page says of each tool."""

import copy
import functools
import importlib
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from senselab.reference import _robustness as records
from senselab.reference import _robustness_tools as tools
from senselab.reference._catalog import catalogue
from senselab.reference._robustness import DamagedRecord, Recorded
from senselab.reference._robustness_tools import ToolId, settings, tool_ids
from senselab.reference._site import pages
from senselab_core.kernel.declare import REGISTRY

pytestmark = pytest.mark.logic

ROOT = Path(__file__).resolve().parents[4]
QC = ToolId("signal.qc", "numpy")


def _record(**changes: object) -> dict[str, Any]:
    made = {
        "format": "robustness-record@2.0",
        **QC._asdict(),
        "versions": records.versions(ROOT, QC),
        "commit": "a" * 40,
        "date": "2026-12-26",
        "kind": "audio",
        "device": "cpu",
        "tried": [{"recording": "clean", "status": "ran"}, {"recording": "silence", "status": "refused"}],
    }
    return {**made, **changes}


def _refused(recording: str, reason: str) -> dict[str, Any]:
    return {"recording": recording, "status": "refused", "generated": True, "reason": reason}


@pytest.mark.parametrize(
    "text",
    [
        "/scratch/somebody/x",
        "in ~" + "/data/x",
        "C:\\data\\x",
        "file:///scratch/somebody/x",
        "failed:/scratch/somebody/x",
        "no space on /scratch",
        "somebody@example.org",
        "node at 10.1.2.3",
        "http://node1234:8000/v1",
        "lost on gpunode-12",
        "lost on gpu-a100-07",
        "login.example.edu said no",
        "https://10.1.2.3/v1",
    ],
)
def test_a_record_with_a_path_or_an_address_is_refused(text: str) -> None:
    """Whichever field has it."""
    said = {"recording": "clean", "status": "failed", "generated": True, "reason": text}
    with pytest.raises(ValidationError):
        Recorded.model_validate(_record(tried=[said]))
    with pytest.raises(ValidationError):
        Recorded.model_validate(_record(device=text))


@pytest.mark.parametrize(
    "text",
    ["a model such as openai/whisper-large-v3", "1/2 of it", "see https://example.org/a/b.", "and/or", "node call"],
)
def test_a_model_or_a_link_is_no_path(text: str) -> None:
    """They stay in a reason."""
    assert records.refuse_private(text) == text


@pytest.mark.parametrize(
    "tried",
    [
        {"recording": "meeting", "status": "failed", "reason": "it said hello"},
        {"recording": "child_1", "status": "failed", "status_only": True, "fault_type": "ValueError"},
        {"recording": "child_1", "status": "ran", "status_only": True, "repeat": "same"},
        {"recording": "child_1", "status": "ran", "status_only": True, "missing": ["f0"]},
        {"recording": "child_1", "status": "ran", "note": "x"},
        {"recording": "clean", "status": "blocked"},
        {"recording": "<b>x</b>", "status": "ran"},
    ],
)
def test_what_a_record_may_not_say_of_a_recording(tried: dict[str, Any]) -> None:
    """A message on a real recording, more than the status of a child's, an unknown field, and markup."""
    with pytest.raises(ValidationError):
        Recorded.model_validate(_record(tried=[tried]))


def test_the_committed_records_are_read_and_hold_only_the_status_of_a_child() -> None:
    """Each file is the record of a tool of this build."""
    children = {name for name, what in settings(ROOT)["recordings"]["audio"].items() if what.get("child")}
    held = [r for t in tool_ids() if (r := records.read_record(ROOT / records.RECORDS, t))]
    assert held and {r.tool.stem for r in held} == {p.stem for p in (ROOT / records.RECORDS).glob("*.json")}
    assert all(t.status_only for record in held for t in record.tried if t.recording in children)


def _said(tmp_path: Path, **changes: object) -> str:
    """Return the page of a checkout whose one record is `_record(**changes)`."""
    for name in ("scripts", "benchmarks"):
        (tmp_path / name).symlink_to(ROOT / name)
    record = Recorded.model_validate(_record(**changes))
    path = tmp_path / records.RECORDS / f"{record.tool.stem}.json"
    path.parent.mkdir(parents=True)
    path.write_text(record.model_dump_json(), encoding="utf-8")
    page: str = records.runs_on(tmp_path)
    return page


def _section(text: str, task: str) -> str:
    return text.split(f'<a id="{records.anchor(task)}">')[1].split("<a id=", maxsplit=1)[0]


def test_a_task_declared_outside_the_package_is_no_tool_of_the_page() -> None:
    """As a user's own task, or one of a test."""
    importlib.import_module("senselab_core.runtime.fake_backend")
    assert REGISTRY.backends("fake.echo") and not [t for t in tool_ids() if t.task == "fake.echo"]


def test_the_page_lists_the_recordings_of_a_tool_by_what_became_of_it(tmp_path: Path) -> None:
    """And says at the top how many tools were run, and of one without a record that it was not."""
    tried = [
        {"recording": "clean", "status": "ran", "missing": ["noise_dB"]},
        {"recording": "meeting", "status": "empty"},
        _refused("stereo", "it takes 1 channel, got 2 in `ch`"),
        _refused("six_channels", "it takes 1 channel, got 6 in `ch`"),
        {"recording": "child_1", "status": "refused", "status_only": True},
        {"recording": "silence", "status": "absent"},
        {"recording": "noise", "status": "not_run", "without": "audio.diarize"},
    ]
    text = _said(tmp_path, tried=tried)
    section = _section(text, "signal.qc")
    for line in (
        "- ran: `clean`",
        "- refused: `child_1`, `six_channels`, `stereo`",
        "  - `it takes 1 channel, got 2 in 'ch'`: `stereo`, `six_channels`",
        "- ran, but gave nothing: `meeting`",
        "- absent: `silence`",
        "- not tried: `noise`",
        "- no input from [`audio.diarize`](tasks/audio.diarize.html): `noise`",
        "- ran, without any value of `noise_dB`: `clean`",
    ):
        assert line in section.splitlines()
    assert records.OUTDATED not in section and "crashed" not in section
    assert records.counts(tmp_path).startswith(f"**1 of {len(tool_ids())} tools gave an output on a recording")
    assert "not run yet" in _section(text, "signal.crop")


def test_the_legend_of_the_page_has_the_words_of_its_tables() -> None:
    """One word for each end."""
    legend = (ROOT / "docs_site" / "runs_on.md").read_text("utf-8")
    assert all(f"- **{word}**" in legend for word in records.SAID.values())


@pytest.mark.parametrize("field", ["task_version", "backend_version", "env_lock", "recordings", "setting"])
def test_a_record_of_something_else_says_so(tmp_path: Path, field: str) -> None:
    """Of another version, other recordings, or other tools and settings behind it."""
    old = records.versions(ROOT, QC).model_copy(update={field: "other"})
    assert records.OUTDATED in _said(tmp_path, versions=old)


@pytest.mark.parametrize(
    "path",
    [
        ("producers", "other_transcript", "model"),
        ("params", "metrics.wer"),
        ("ports", "metrics.wer.hypothesis"),
    ],
    ids=".".join,
)
def test_what_a_tool_is_run_with_is_part_of_its_versions(tmp_path: Path, path: tuple[str, ...]) -> None:
    """The model and the params of the tool that makes an input, its own params, and where the input is from."""
    wer = ToolId("metrics.wer", "numpy-wer")
    held = copy.deepcopy(dict(settings(ROOT)))
    into = functools.reduce(lambda inner, key: inner[key], path[:-1], held)
    into[path[-1]] = {
        "model": "openai/whisper-large-v3-turbo",
        "metrics.wer": {"numpy-wer": {"normalise": "none"}},
        "metrics.wer.hypothesis": "transcript",
    }[path[-1]]
    file = tmp_path / tools.SETTINGS
    file.parent.mkdir(parents=True)
    file.write_text(yaml.safe_dump(held), encoding="utf-8")
    assert tools.setting_digest(tmp_path, wer) != tools.setting_digest(ROOT, wer)


def test_a_record_says_when_a_later_try_crashed(tmp_path: Path) -> None:
    """Its results are those of before."""
    assert "The last try, on 2026-12-27, crashed" in _said(tmp_path, last_failed="2026-12-27")


def test_a_damaged_record_is_said_of_its_tool_alone(tmp_path: Path) -> None:
    """The page of the others is built."""
    _said(tmp_path)
    path = tmp_path / records.RECORDS / f"{QC.stem}.json"
    path.write_text(path.read_text("utf-8")[:90], encoding="utf-8")
    with pytest.raises(DamagedRecord):
        records.read_record(path.parent, QC)
    text = records.runs_on(tmp_path)
    assert "1 has a record that cannot be read" in records.counts(tmp_path)
    assert "its record cannot be read" in _section(text, "signal.qc") and text.count("cannot be read") == 1


def test_a_tool_tried_on_made_up_values_says_so_and_is_counted_apart(tmp_path: Path) -> None:
    """That it ran on them says little."""
    eer = ToolId("metrics.eer", "numpy-eer")
    tried = [{"recording": "made_up", "status": "ran", "generated": True}]
    changes = {**eer._asdict(), "kind": "made", "versions": records.versions(ROOT, eer), "tried": tried}
    directory = tmp_path / records.RECORDS
    _said(tmp_path)
    before = records.counts(tmp_path)
    (directory / f"{eer.stem}.json").write_text(Recorded.model_validate(_record(**changes)).model_dump_json(), "utf-8")
    assert "0 on made-up values only" in before
    text = records.runs_on(tmp_path)
    assert "- tried on made-up values only, on no recording: ran" in _section(text, "metrics.eer").splitlines()
    said = f"**1 of {len(tool_ids())} tools gave an output on a recording so far**, 1 on made-up"
    assert records.counts(tmp_path).startswith(said)


@pytest.mark.parametrize("status", ["refused", "absent", "failed", "out_of_memory", "stopped", "not_run"])
def test_a_tool_that_gave_no_output_on_any_recording_is_not_shown_to_run(tmp_path: Path, status: str) -> None:
    """It is not counted as run, and its lines say so."""
    text = _said(
        tmp_path, tried=[{"recording": "clean", "status": status}, {"recording": "noise", "status": "refused"}]
    )
    counted = records.counts(tmp_path)
    assert counted.startswith("**0 of ") and "1 was tried and is not shown to run" in counted
    assert records.NOT_SHOWN in _section(text, "signal.qc")


def test_a_tool_that_gave_nothing_on_any_recording_is_counted_apart(tmp_path: Path) -> None:
    """It ran, so it is not one that is not shown to; one output that holds something is enough."""
    text = _said(tmp_path, tried=[{"recording": "clean", "status": "empty"}, {"recording": "a", "status": "refused"}])
    counted = records.counts(tmp_path)
    assert counted.startswith("**0 of ") and "1 ran, but gave nothing on any recording" in counted
    assert "0 were tried and are not shown to run" in counted
    assert records.GAVE_NOTHING in _section(text, "signal.qc") and records.NOT_SHOWN not in text


def test_a_tool_that_crashed_before_it_had_a_record_says_so(tmp_path: Path) -> None:
    """It is neither run nor not tried, and says when and at what commit."""
    text = _section(_said(tmp_path, tried=[], last_failed="2026-12-27"), "signal.qc")
    assert "crashed on 2026-12-27" in text and "a" * 12 in text and "not run yet" not in text
    counted = records.counts(tmp_path)
    assert "1 crashed before it had a result" in counted and counted.startswith("**0 of ")
    with pytest.raises(ValidationError, match="says what a tool was tried on"):
        Recorded.model_validate(_record(tried=[]))


def test_the_summary_of_a_run_begins_with_the_tools_that_failed() -> None:
    """A line each, with every way its recordings ended."""

    def of(task: str, *ended: str, **changes: object) -> Recorded:
        tried = [{"recording": f"r{i}", "status": s} for i, s in enumerate(ended)]
        return Recorded.model_validate(_record(task=task, tried=tried, commit="a" * 40, date="2026-12-27", **changes))

    held = [
        of("a.ran", "ran", "refused"),
        of("b.half", "ran", "failed"),
        of("c.no", "refused"),
        of("d.all", *["failed"] * 2),
        of("e.nothing", "empty", "refused"),
        of("f.crashed", last_failed="2026-12-28"),
        of("g.crashed", "ran", last_failed="2026-12-28"),
    ]
    assert records.summary(held, "a" * 40).splitlines() == [
        "f.crashed--numpy: CRASHED on 2026-12-28, without a result",
        "g.crashed--numpy: CRASHED on 2026-12-28; of before, at aaaaaaaaaaaa on 2026-12-27: 1 ran",
        "d.all--numpy: 2 failed; NOT SHOWN TO RUN",
        "b.half--numpy: 1 ran, 1 failed",
        "c.no--numpy: 1 refused; NOT SHOWN TO RUN",
        "e.nothing--numpy: 1 ran, but gave nothing, 1 refused; GAVE NOTHING ON ANY RECORDING",
        "a.ran--numpy: 1 ran, 1 refused",
    ]
    assert records.summary(held[:1], "b" * 40) == (
        "a.ran--numpy: of before, at aaaaaaaaaaaa on 2026-12-27: 1 ran, 1 refused"
    )


def test_a_tool_that_is_not_run_as_the_others_has_a_note() -> None:
    """One with params of its own, or with one recording for two inputs. Every note is of a tool or task there is."""
    own = {ToolId(task, name).stem for task, given in settings(ROOT)["params"].items() for name in given}
    twice = {t.stem for t in tool_ids() if list(tools.sources(ROOT, t).values()).count(tools.RECORDING) > 1}
    assert own | twice <= {t.stem for t in tool_ids() if tools.note(ROOT, t)}
    assert set(settings(ROOT)["notes"]) <= {n for t in tool_ids() for n in (t.stem, t.task)}


def test_a_tool_left_out_has_its_reason(tmp_path: Path) -> None:
    """In place of the recordings."""
    assert "left out, as the authors of" in _section(_said(tmp_path), "audio.turn_taking")


def test_the_page_measures_no_accuracy_and_each_task_page_links_to_its_section() -> None:
    """The sentence is above everything the records say."""
    found = {p.path: p.markdown for p in pages(ROOT, catalogue())}
    text = found["runs_on.html"]
    assert "It measures no accuracy" in text.split("## The recordings")[0]
    assert text.index("tools gave an output on a recording") < text.index("- **ran**")
    for task in {t.task for t in tool_ids()}:
        assert (
            f"**Tried on:** [recordings of many kinds](../runs_on.html#{records.anchor(task)})"
            in found[f"tasks/{task}.html"]
        )
        assert f'<a id="{records.anchor(task)}"></a>' in text


def test_a_model_at_a_url_has_a_record_named_by_its_file() -> None:
    """The record holds the address; its file's name has the file's name only. Other marks are still refused."""
    url = "https://example.org/a/b/model_x.onnx"
    assert ToolId("video.facial_affect", "emotieff", url).stem == "video.facial_affect--emotieff--model_x.onnx"
    assert Recorded.model_validate(_record(model=url)).model == url
    for wrong in ("https://example.org/<b>", "file:///x", "a:b"):
        with pytest.raises(ValidationError):
            Recorded.model_validate(_record(model=wrong))
