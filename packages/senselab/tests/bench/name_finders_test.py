"""`benchmarks/name_finders.py`: the person rule, the two forms of a transcript, the counts, and going on."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from senselab._api.call import ApiError
from senselab.text.tasks.pii_spans.clairic import REVIEWED_COMMITS
from senselab_core.kernel.identity import ModelRef
from senselab_core.runtime.execution.executor import FaultRecord
from senselab_core.runtime.execution.results import NotRun

pytestmark = pytest.mark.logic

BENCHMARKS = Path(__file__).resolve().parents[4] / "benchmarks"


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("name_finders", BENCHMARKS / "name_finders.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _module()


def _fault(kind: str, load: bool = False) -> FaultRecord:
    return FaultRecord(
        fault=kind, type="ContentFault", message="the answer was cut off", gap=False, charged=False, load=load
    )


def test_a_role_is_no_name_and_a_name_keeps_only_its_own_words() -> None:
    """A mention of role words alone is dropped; role words around a name are trimmed off."""
    assert bench.name_words(["marketing", "expert"]) is None
    assert bench.name_words(["Project", "Manager"]) is None
    assert bench.name_words(["U_I_D_"]) is None
    assert bench.name_words(["our", "Project", "Manager", "David", "Jordan"]) == (3, 5)


def test_both_forms_of_a_transcript_place_the_same_mention() -> None:
    """The plain form has no capitals and no punctuation, and the label is on the same words."""
    lines = [[("Hi", False), (",", True), ("Agnes", False), (".", True)], [("Yes", False)]]
    for plain, text, name in ((False, "Hi, Agnes.\nYes", "Agnes"), (True, "hi agnes\nyes", "agnes")):
        made, at = bench.render(lines, plain=plain)
        assert made == text
        assert made[at[(0, 2)][0] : at[(0, 2)][1]] == name


def test_a_miss_is_a_letter_left_uncovered_and_a_false_mark_touches_no_label() -> None:
    """A label is missed unless the marks cover its letters and digits; marks of two finders cover together."""
    text = "Dana Wu met the team"
    labels = [(0, 7, "PERSON")]
    assert bench.counts(text, labels, [(0, 4, "PERSON")]) == ([("PERSON", True)], [])
    assert bench.counts(text, labels, [(0, 4, "PERSON"), (5, 7, "OTHER")]) == ([("PERSON", False)], [])
    assert bench.counts(text, labels, [(16, 20, "ORGANIZATION")]) == ([("PERSON", True)], ["ORGANIZATION"])


def test_a_stopped_run_goes_on_after_its_last_whole_line(tmp_path: Path) -> None:
    """A line cut off by the stop is dropped, so its document is asked again."""
    saved = tmp_path / "gemma.jsonl"
    saved.write_text('{"id": "a", "spans": []}\n{"id": "b", "sp', encoding="utf-8")
    assert [row["id"] for row in bench.saved_rows(saved)] == ["a"]
    assert saved.read_text(encoding="utf-8") == '{"id": "a", "spans": []}\n'


def test_the_tables_are_scored_by_compare_over_meetings() -> None:
    """Missed labels and false marks of each finder and pair, pooled over the documents."""
    labels = [(0, 4, "PERSON"), (9, 12, "PERSON")]
    found = [bench.Document("ami", f"d{i}", f"m{i}", "Dana met Lee", labels) for i in range(2)]
    saved = {
        "gemma": {d.id: {"spans": [[0, 4, "PERSON"]]} for d in found},
        "clairic": {d.id: {"spans": [[5, 8, "LOCATION"], [9, 12, "PERSON"]]} for d in found},
    }
    text = bench.table(found, saved, "ami")
    assert "| gemma + clairic | 0.0 (0 of 4)" in text
    assert "| gemma | 50.0 (2 of 4)" in text
    assert "| clairic | 0.0 | 333.3 |" in text, "one false place in three words, and no false person"


def test_each_named_model_has_a_revision_the_parser_takes_and_the_code_was_read() -> None:
    """A Clairic finder names a commit whose code was read."""
    for finder in ("clairic", "clairic-flash"):
        model = bench.FINDERS[finder]
        assert model is not None
        named = ModelRef.parse(model)
        assert named.ref in REVIEWED_COMMITS[named.id]


def test_a_refused_call_stops_the_run_and_saves_no_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A wrong call is not saved as a failed document, which a later run would skip."""
    monkeypatch.setitem(bench.FINDERS, "clairic", "Cloudflare/clairic")
    with pytest.raises(ApiError, match="explicit revision"):
        bench.run("clairic", [bench.Document("ami", "d", "u", "text", [])], tmp_path, None, batch=1)
    assert not bench.saved_rows(tmp_path / "clairic.jsonl")


def test_a_batch_is_one_row_per_document_and_each_takes_its_share_of_the_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fault of one text is its row, without the text; the time of the batch is shared out."""
    monkeypatch.setattr(bench.time, "monotonic", iter([10.0, 16.0]).__next__)
    spans = SimpleNamespace(start=[0], end=[4], label=["PERSON"])
    fault = _fault("content")
    assert bench.answered(["a", "b"], lambda: [spans, fault]) == [
        {"id": "a", "spans": [[0, 4, "PERSON"]], "seconds": 3.0},
        {"id": "b", "spans": [], "error": "content: the answer was cut off", "seconds": 3.0},
    ]


@pytest.mark.parametrize(
    "given",
    [_fault("infrastructure"), _fault("resource", load=True), NotRun(kind="pending")],
    ids=["infrastructure", "load", "not-run"],
)
def test_what_is_not_a_fault_of_the_text_stops_the_run_and_saves_no_row(given: object) -> None:
    """A failed worker or load would fail every later document, which a later run must ask again."""
    with pytest.raises(RuntimeError, match="d"):
        bench.answered(["d"], lambda: [given])


def test_a_run_asks_the_documents_not_yet_saved_in_batches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each batch is one call, so the time between calls is not counted for every text."""
    (tmp_path / "gemma.jsonl").write_text('{"id": "d0", "spans": []}\n', encoding="utf-8")
    asked: list[list[str]] = []

    def given(task: object, batch: list[Any]) -> list[Any]:
        asked.append([d.id for d in batch])
        return [SimpleNamespace(start=[], end=[], label=[])] * len(batch)

    monkeypatch.setattr(bench, "_given", given)
    documents = [bench.Document("ami", f"d{i}", "u", "text", []) for i in range(4)]
    bench.run("gemma", documents, tmp_path, None, batch=2)
    assert asked == [["d1", "d2"], ["d3"]]
    assert [row["id"] for row in bench.saved_rows(tmp_path / "gemma.jsonl")] == ["d0", "d1", "d2", "d3"]


def test_found_names_other_details_and_the_wrong_share_of_the_marks_are_told_with_a_baseline() -> None:
    """A share of letters and digits; the baseline marks capitalized words and numbers."""
    text = "Dana paid 500 to the Bank"
    labels = [(0, 4, "PERSON"), (10, 13, "ID")]
    found = [bench.Document("ami", "d0", "m0", text, labels)]
    saved = {"gemma": {"d0": {"spans": [[0, 4, "PERSON"], [21, 25, "ORGANIZATION"]]}}}
    lines = bench.summary(found, saved, "ami").splitlines()
    assert "| gemma | 100.0 | 0.0 | 50.0 |" in lines
    assert f"| {bench.BASELINE} | 100.0 | 100.0 | 36.4 |" in lines
    assert bench.sampled(found * 1, 1) == found
