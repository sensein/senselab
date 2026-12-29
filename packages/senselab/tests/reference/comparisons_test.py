"""The "Comparisons" page: what a saved comparison may hold, and what the page says of it."""

import json
import runpy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from senselab.evaluation import Tool, compare
from senselab.metrics import Wer
from senselab.reference import _comparisons as records
from senselab.reference._catalog import catalogue
from senselab.reference._site import pages

import senselab as sl

pytestmark = pytest.mark.logic

ROOT = Path(__file__).resolve().parents[4]
HERE = "words"
SECRET = "said-by-ann"  # noqa: S105 - what a record must not hold
MODEL = "openai/whisper-large-v3-turbo"


def _facts(**changes: object) -> dict[str, Any]:
    outside = {"version": "1.2", "link": "https://example.org/other", "license": "MIT", "weights": "none"}
    made = {
        "format": "comparison-facts@1.0",
        "task": "audio.speech_to_text",
        "title": "Words of read books",
        "date": "2026-12-29",
        "question": "How many words does each tool get wrong?",
        "computer": "CPU",
        "data": {"librispeech": {"manifest": "librispeech-test-clean", "language": "English"}},
        "tools": {
            "whisper": {"trained_on_data": "not known"},
            "other": {"trained_on_data": "no", "trained_source": "https://example.org/other/data", "outside": outside},
        },
        "limits": ["Books read aloud only."],
        "again": "benchmarks/compare_trackers.py",
        "discussion": "https://example.org/discussions/1",
    }
    return {**made, **changes}


def _ran(**changes: object) -> dict[str, Any]:
    made = {
        "tool": "whisper",
        "task": "audio.speech_to_text",
        "task_version": "1",
        "backend": "transformers",
        "backend_version": "0",
        "model": MODEL,
        "revision": "a" * 40,
        "settings": {"language": "en"},
    }
    return {**made, **changes}


def _table(**changes: object) -> dict[str, Any]:
    scores = [
        {
            "tool": "whisper",
            "values": [{"value": 0.0512, "low": 0.04, "high": 0.06}],
            "ended": {"scored": 9, "failed": 1},
            "faults": {"OutOfMemoryError": 1},
            "compute_s": 12.5,
            "computed": 9,
            "gpu_bytes": 2_000_000_000,
        },
        {"tool": "other", "values": [{"value": 0.25, "reason": "too few groups"}], "ended": {"scored": 10}},
    ]
    made = {
        "data": "librispeech",
        "recordings": 10,
        "people": 4,
        "measures": [{"name": "word error rate", "better": "lower"}],
        "scores": scores,
    }
    return {**made, **changes}


def _record(**changes: object) -> dict[str, Any]:
    made = {
        "format": "comparison-record@1.0",
        "scored_by": "compare",
        "senselab": "2.0.0.dev9",
        "tools": [_ran(), {"tool": "other"}],
        "tables": [_table()],
    }
    return {**made, **changes}


def _checkout(root: Path, record: Mapping[str, Any] | None = None, facts: Mapping[str, Any] | None = None) -> Path:
    """Make a checkout at `root` whose one comparison is `record` with `facts`."""
    root.mkdir(exist_ok=True)
    (root / "benchmarks").symlink_to(ROOT / "benchmarks")
    directory = root / records.RECORDS
    directory.mkdir(parents=True)
    (directory / f"{HERE}.json").write_text(json.dumps(record or _record()), "utf-8")
    (directory / f"{HERE}.yaml").write_text(yaml.safe_dump(facts or _facts()), "utf-8")
    return root


def test_the_table_comes_first_and_says_which_way_is_better(tmp_path: Path) -> None:
    """Then what it does not show, and the details in folds; no tool is named the best."""
    text = records.comparisons(_checkout(tmp_path))
    assert "| Tool | word error rate (lower is better) | Recordings scored | No result |" in text
    assert "| whisper | 0.0512 (0.04 to 0.06) | 9 of 10 | 1 failed (OutOfMemoryError: 1) |" in text
    assert "| other | 0.25 | 10 of 10 | - |" in text
    order = ["| Tool |", "What this does not show", "Books read aloud only.", "<summary>Data</summary>"]
    assert [text.index(part) for part in order] == sorted(text.index(part) for part in order)
    assert "No interval: too few groups (other)" in text and "winner" not in text


def test_what_the_packages_know_is_read_from_them(tmp_path: Path) -> None:
    """The commit, license, and link of a model, the license of its backend, and those of the data."""
    text = records.comparisons(_checkout(tmp_path))
    model = next(m for m in catalogue()["tasks"] if m["name"] == "audio.speech_to_text")["models"][0]
    assert f"[`{MODEL}`](https://huggingface.co/{MODEL}/tree/{'a' * 40})" in text and model["license"]["expression"]
    assert "librispeech-test-clean" in text and "CC-BY-4.0" in text
    assert "[1.2](https://example.org/other)" in text and "2.0 GB" in text and "12.5 s" in text
    assert text.count("not known") >= 2


def test_a_tool_of_another_version_says_so(tmp_path: Path) -> None:
    """Of another version of the task or backend, or another commit of the model."""
    assert records.OUTDATED in records.comparisons(_checkout(tmp_path / "a"))
    now = records.version_now("audio.speech_to_text", "transformers", MODEL)
    same = _record(tools=[_ran(**now), {"tool": "other"}])
    assert records.OUTDATED not in records.comparisons(_checkout(tmp_path / "b", same))
    for field in now:
        older = _record(tools=[_ran(**{**now, field: "b" * 40}), {"tool": "other"}])
        assert records.OUTDATED in records.comparisons(_checkout(tmp_path / field, older))


def test_a_comparison_scored_by_a_script_says_so(tmp_path: Path) -> None:
    """One scored by `compare` does not."""
    assert records.BY_SCRIPT not in records.comparisons(_checkout(tmp_path / "a"))
    assert records.BY_SCRIPT in records.comparisons(_checkout(tmp_path / "b", _record(scored_by="script")))


NO_LICENSE = {"name": "mine", "version": "1", "link": "https://example.org/d"}


@pytest.mark.parametrize(
    "changes",
    [
        {"data": {"librispeech": NO_LICENSE}},
        {"data": {"librispeech": {**NO_LICENSE, "license": "LicenseRef-none-stated"}}},
        {"data": {"librispeech": {**NO_LICENSE, "license": "agreement with the hospital"}}},
        {"data": {"librispeech": {**NO_LICENSE, "license": "CC-BY-4.0", "link": "http://10.0.0.1/data"}}},
        {"data": {"librispeech": {"manifest": "librispeech-test-clean", "license": "CC-BY-4.0"}}},
        {"data": {"other": {"manifest": "librispeech-test-clean"}}},
        {"data": {"librispeech": {"manifest": "librispeech-test-clean", "people": 4}}},
        {"task": "audio.no_such_task"},
        {"again": "benchmarks/no_such_script.py"},
        {"question": "Is /scratch/somebody/x better?"},
        {"limits": []},
        {"tools": {"whisper": {"trained_on_data": "not known"}}},
        {"tools": {"whisper": {"trained_on_data": "yes"}, "other": _facts()["tools"]["other"]}},
        {"tools": {"whisper": {"trained_on_data": "not known"}, "other": {"trained_on_data": "not known"}}},
        {"tools": {n: _facts()["tools"]["other"] for n in ("whisper", "other")}},
    ],
)
def test_facts_that_are_refused(tmp_path: Path, changes: dict[str, Any]) -> None:
    """No public license or link, a fact the packages or the record hold, a private word, or something left out."""
    with pytest.raises(records.BadComparison, match=HERE):
        records.read(_checkout(tmp_path, facts=_facts(**changes)), HERE)


@pytest.mark.parametrize(
    "changes",
    [
        {"tools": [_ran(settings={"where": "/scratch/somebody/x"}), {"tool": "other"}]},
        {"tools": [_ran(model="nobody/no-such-model"), {"tool": "other"}]},
        {"tables": [_table(items=[{"item": SECRET}])]},
        {"tables": [_table(scores=[{"tool": "whisper", "values": [], "ended": {}}])]},
        {"tables": []},
    ],
)
def test_records_that_are_refused(tmp_path: Path, changes: dict[str, Any]) -> None:
    """A path in a setting, a model the catalogue lacks, a recording, and a table with a missing number."""
    with pytest.raises(records.BadComparison, match=HERE):
        records.read(_checkout(tmp_path, _record(**changes)), HERE)


def _breaks(text: str) -> str:
    if text == "b":
        raise RuntimeError(f"no luck with {SECRET}")
    return text


def _compared() -> dict[str, Any]:
    rows: list[dict[str, Any]] = [
        {"id": f"{SECRET}-{t}", "inputs": {"text": t}, "sidecar": {"person": SECRET}} for t in ("a", "b", "c")
    ]
    given = sl.Dataset.from_records(rows)
    references = {row["id"]: "a" for row in rows}
    found = compare({"whisper": Tool(_breaks), "other": Tool(str.upper)}, given, Wer(), references, group="person")
    return found.to_dict()


def test_a_comparison_is_saved_without_its_recordings_and_people(tmp_path: Path) -> None:
    """The script keeps the counts and the kinds of fault, and drops ids, groups, and messages."""
    outside = _facts()["tools"]["other"]
    root = _checkout(tmp_path, facts=_facts(tools={"whisper": outside, "other": outside}))
    given = tmp_path / "compared.json"
    given.write_text(json.dumps(_compared()), "utf-8")
    assert SECRET in given.read_text("utf-8")
    script = runpy.run_path(str(ROOT / "scripts" / "record_comparison.py"))
    script["main"]([HERE, f"librispeech={given}"], root)
    held = (root / records.RECORDS / f"{HERE}.json").read_text("utf-8")
    assert SECRET not in held and "no luck" not in held
    record, _ = records.read(root, HERE)
    [table] = record.tables
    assert (record.scored_by, table.recordings, table.people) == ("compare", 3, 1)
    broke = next(row for row in table.scores if row.tool == "whisper")
    assert (dict(broke.ended), dict(broke.faults)) == ({"scored": 2, "failed": 1}, {"RuntimeError": 1})


def test_two_metrics_of_one_name_look_different() -> None:
    """The column has the version of the metric, and its params."""
    given = [{**_compared(), "metric": "metrics.wer@3", "metric_params": {"normalise": how}} for how in ("none", "en")]
    names = [records.table_of(one, "librispeech").measures[0].name for one in given]
    assert [name.partition(", on the")[0] for name in names] == [
        'metrics.wer, version 3, normalise="none"',
        'metrics.wer, version 3, normalise="en"',
    ]


def test_the_terms_of_data_stand_beside_its_license(tmp_path: Path) -> None:
    """As of a set whose labels alone have the license."""
    data = {**NO_LICENSE, "license": "CC-BY-4.0", "terms": "the videos for research only"}
    text = records.comparisons(_checkout(tmp_path, facts=_facts(data={"librispeech": data})))
    assert "| CC-BY-4.0; the videos for research only |" in text


def test_the_script_saves_nothing_over_data_without_a_public_license(tmp_path: Path) -> None:
    """The record that was there stays as it was."""
    facts = _facts(data={"librispeech": {**NO_LICENSE, "license": "LicenseRef-none-stated"}})
    root = _checkout(tmp_path, facts=facts)
    before = (root / records.RECORDS / f"{HERE}.json").read_bytes()
    given = tmp_path / "compared.json"
    given.write_text(json.dumps(_compared()), "utf-8")
    script = runpy.run_path(str(ROOT / "scripts" / "record_comparison.py"))
    with pytest.raises(records.BadComparison, match="license"):
        script["main"]([HERE, f"librispeech={given}"], root)
    assert (root / records.RECORDS / f"{HERE}.json").read_bytes() == before


def test_the_committed_comparisons_are_on_the_page_and_each_task_page_links_to_its_own() -> None:
    """Each record has its facts, and each facts file its record."""
    directory = ROOT / records.RECORDS
    names = records.names(ROOT)
    assert names and {p.stem for p in directory.iterdir() if p.name != "README.md"} == set(names)
    found = {p.path: p.markdown for p in pages(ROOT, catalogue())}
    for name in names:
        record, facts = records.read(ROOT, name)
        assert f'<a id="{name}"></a>' in found["comparisons.html"]
        for task in {facts.task, *(t.task for t in record.tools if t.task)}:
            assert f"[{facts.title}](../comparisons.html#{name})" in found[f"tasks/{task}.html"]


def test_a_yes_or_no_of_yaml_is_the_word() -> None:
    """Written without quotes, it is read as true or false."""
    given = yaml.safe_load("{trained_on_data: no, trained_source: it has no weights}")
    assert records.ToolFacts.model_validate(given).trained_on_data == "no"


def test_a_private_word_is_refused_by_field() -> None:
    """In the record itself, before any fact is read."""
    with pytest.raises(ValidationError):
        records.Record.model_validate(_record(senselab="/scratch/somebody"))
