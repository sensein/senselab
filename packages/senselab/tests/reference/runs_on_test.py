"""The "Runs on" page: what a committed record may hold, and what the page says of each tool."""

import importlib
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from senselab.reference import _robustness as records
from senselab.reference._catalog import catalogue
from senselab.reference._robustness import Recorded, ToolId
from senselab.reference._site import pages
from senselab_core.kernel.declare import REGISTRY

pytestmark = pytest.mark.logic

ROOT = Path(__file__).resolve().parents[4]
QC = ToolId("signal.qc", "numpy")


def _record(**changes: object) -> dict[str, Any]:
    made = {
        "format": "robustness-record@1.0",
        **QC._asdict(),
        "versions": records.versions(ROOT, QC, "audio"),
        "commit": "a" * 40,
        "date": "2026-12-26",
        "kind": "audio",
        "device": "cpu",
        "tried": [{"recording": "clean", "status": "ran"}, {"recording": "silence", "status": "refused"}],
    }
    return {**made, **changes}


@pytest.mark.parametrize(
    "text",
    ["/scratch/somebody/x", "in ~" + "/data/x", "C:\\data\\x", "somebody@example.org", "node at 10.1.2.3"],
)
def test_a_record_with_a_path_or_an_address_is_refused(text: str) -> None:
    """Whichever field has it."""
    said = {"recording": "clean", "status": "failed", "generated": True, "reason": text}
    with pytest.raises(ValidationError):
        Recorded.model_validate(_record(tried=[said]))
    with pytest.raises(ValidationError):
        Recorded.model_validate(_record(device=text))


@pytest.mark.parametrize("text", ["a model such as openai/whisper-large-v3", "1/2 of it", "https://example.org/a/b"])
def test_a_model_or_a_link_is_no_path(text: str) -> None:
    """They stay in a reason."""
    assert records.refuse_private(text) == text


@pytest.mark.parametrize(
    "tried",
    [
        {"recording": "meeting", "status": "failed", "reason": "it said hello"},
        {"recording": "child_1", "status": "failed", "status_only": True, "fault_type": "ValueError"},
        {"recording": "child_1", "status": "ran", "status_only": True, "repeat": "same"},
        {"recording": "child_1", "status": "ran", "note": "x"},
        {"recording": "<b>x</b>", "status": "ran"},
    ],
)
def test_what_a_record_may_not_say_of_a_recording(tried: dict[str, Any]) -> None:
    """A message on a real recording, more than the status of a child's, an unknown field, and markup."""
    with pytest.raises(ValidationError):
        Recorded.model_validate(_record(tried=[tried]))


def test_the_committed_records_are_read_and_hold_only_the_status_of_a_child() -> None:
    """Each is named after its tool, one of this build."""
    held = records.settings(ROOT)["recordings"]
    children = {name for name, what in held["audio"].items() if what.get("status_only")}
    found = records.load_records(ROOT)
    assert found and set(found) <= set(records.tool_ids())
    for record in found.values():
        assert all(t.status_only for t in record.tried if t.recording in children)


def _said(tmp_path: Path, **changes: object) -> str:
    """Return the page of a checkout whose one record is `_record(**changes)`."""
    for name in ("scripts", "benchmarks"):
        (tmp_path / name).symlink_to(ROOT / name)
    record = Recorded.model_validate(_record(**changes))
    path = tmp_path / records.RECORDS / f"{record.tool.stem}.json"
    path.parent.mkdir(parents=True)
    path.write_text(record.model_dump_json(), encoding="utf-8")
    return records.runs_on(tmp_path)


def test_a_task_declared_outside_the_package_is_no_tool_of_the_page() -> None:
    """As a user's own task, or one of a test."""
    importlib.import_module("senselab_core.runtime.fake_backend")
    assert REGISTRY.backends("fake.echo") and not [t for t in records.tool_ids() if t.task == "fake.echo"]


def test_the_page_lists_the_recordings_of_a_tool_by_what_became_of_it(tmp_path: Path) -> None:
    """And says of a tool without a record that it was not run."""
    text = _said(tmp_path)
    section = text.split(records.anchor("signal.qc"))[1].split("<a id=")[0]
    assert "- ran: `clean`" in section and "- refused: `silence`" in section and "older version" not in section
    assert "not run yet" in text.split(records.anchor("signal.crop"))[1].split("<a id=")[0]


@pytest.mark.parametrize("field", ["task_version", "backend_version", "env_lock", "recordings"])
def test_a_record_of_another_version_says_so(tmp_path: Path, field: str) -> None:
    """Of the tool, its env or the recordings."""
    old = records.versions(ROOT, QC, "audio").model_copy(update={field: "other"})
    assert "Run at an older version" in _said(tmp_path, versions=old)


def test_a_tool_left_out_has_its_reason(tmp_path: Path) -> None:
    """In place of the recordings."""
    text = _said(tmp_path, tried=[], left_out="its authors state no license")
    assert "left out, as its authors state no license" in text


def test_the_page_measures_no_accuracy_and_each_task_page_links_to_its_section() -> None:
    """The sentence is above everything the records say."""
    found = {p.path: p.markdown for p in pages(ROOT, catalogue())}
    text = found["runs_on.html"]
    assert "It measures no accuracy" in text.split("## The recordings")[0]
    for task in {t.task for t in records.tool_ids()}:
        assert f"(../runs_on.html#{records.anchor(task)})" in found[f"tasks/{task}.html"]
        assert f'<a id="{records.anchor(task)}"></a>' in text
