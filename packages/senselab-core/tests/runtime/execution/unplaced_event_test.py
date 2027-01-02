"""The notes of an item's result: an unplaced segment is an event of the run and an attribute of its provenance."""

import platform
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from senselab_core.cli import _event_line
from senselab_core.kernel import prov
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.runtime.call import Packaged, RunConfig, TaskCall, bind_input, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution import runner
from senselab_core.runtime.execution.calls import call
from senselab_core.runtime.execution.events import Event, EventLog, read_events, run_dir_of, status_from
from senselab_core.runtime.execution.executor import (
    EntryAddress,
    FaultRecord,
    JobRef,
    LanguageNote,
    Raised,
    Unplaced,
    Validation,
)
from senselab_core.runtime.execution.providers import open_worker
from senselab_core.runtime.execution.records import add_plan_entity
from senselab_core.runtime.execution.results import Output, ResultSet, read_results
from senselab_core.runtime.execution.step_notes import ReplyNote, StepLanguageNote
from senselab_core.runtime.licenses import license_record
from senselab_core.runtime.planner import Plan, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.pools import POOL_PROFILE, served, session_root
from senselab_core.testing.undeclared import without_tasks

NOTING = TaskSpec(
    name="notes_test.align",
    version="1",
    kind="transform",
    inputs={"text": "json"},
    outputs={"value": "json"},
    params=TaskParams,
    reply_changes={"bad_label": "an item with a label that was not asked for was left out"},
    other_counts={"clamped": "a time outside the item"},
)
REGISTRY = Registry()
REGISTRY.add_task(NOTING)
REGISTRY.add_backend(
    BackendSpec(
        task=NOTING.name,
        name="noting",
        version="1",
        stack="dsp",
        env=Env.host(),
        devices=("cpu",),
        batch_invariant=True,
        worker="backends.noting_backend_fixture",
        load_stub={},
    )
)


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(
        python=source_tree_python(),
        python_version=platform.python_version(),
        lock_sha="1" * 64,
        wheel_set="2" * 64,
        torch_index=None,
    )


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The runner reads this module's registry and opens every env as this interpreter, MIT-locked; cache here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    records = {
        "pkg": license_record("MIT", source="lock", verified={"date": "2026-11-02", "how": "pep639"}, gated=False)
    }
    previous = use_packaged(
        Packaged(Catalogue.load("format: catalogue@3.0\nentries: []\n"), _this_interpreter, REGISTRY, lambda _: records)
    )
    yield
    use_packaged(previous)


def _plan(*texts: str) -> tuple[Plan, dict[str, Any]]:
    graph = Graph(
        inputs={"text": "list[json]"},
        nodes=(TaskNode(id="a", task=NOTING.name, task_version="1"),),
        edges=(Edge(source="input.text", target="a.text", kind="map"),),
    )
    records = [Record(id=f"r{i}", inputs={"text": ValueInput(value=t)}) for i, t in enumerate(texts)]
    placed = plan(graph, RecordSet(records), config=RunConfig(), execution=POOL_PROFILE, inputs=None)
    return placed, {bind_input("x", "json", t)[0]: t for t in texts}


def _run(placed: Plan, values: dict[str, Any], tmp_path: Path, name: str = "run") -> tuple[Any, list[Any]]:
    events = EventLog(tmp_path / name, "a1", 1)
    with served(tmp_path / "pool") as (session, _):
        outcome = runner.PydraRunner(profile=POOL_PROFILE, work_dir=tmp_path / f"pydra-{name}").run_plan(
            placed, session, values=values, events=events
        )
    return outcome, read_events(tmp_path / name)


@pytest.mark.contract
def test_an_unplaced_segment_is_an_event_of_the_job_with_its_index_backend_and_typed_reason(tmp_path: Path) -> None:
    """A job whose item reports an unplaced segment logs it, beside its `finished`, and counts as done."""
    placed, values = _plan("fine", "note")
    outcome, events = _run(placed, values, tmp_path)
    assert outcome.done and status_from(events).counts["done"] == 2
    [event] = [e for e in events if e.kind == "unplaced"]
    assert event.node == "a" and event.job is not None and event.job.element == (1,)
    assert event.unplaced is not None
    assert (event.unplaced.segment, event.unplaced.backend, event.unplaced.fault) == (1, "noting", "content")
    assert event.unplaced.message == "a segment holds 10 ms"
    assert event.key == next(e.key for e in events if e.kind == "finished" and e.job.element == (1,))
    assert sorted(e.kind for e in events if e.job is not None and e.job.element == (0,)) == [
        "finished",
        "queued",
        "queued",
    ]


@pytest.mark.contract
def test_a_job_served_from_the_store_logs_the_same_event(tmp_path: Path) -> None:
    """A second run of the same item is a `cache_hit`, and the reason of its unplaced segment is logged again."""
    placed, values = _plan("note")
    _run(placed, values, tmp_path, "first")
    _, events = _run(placed, values, tmp_path, "second")
    assert [e.kind for e in events if e.kind in {"finished", "cache_hit"}] == ["cache_hit"]
    [event] = [e for e in events if e.kind == "unplaced"]
    assert event.unplaced is not None and event.unplaced.message == "a segment holds 10 ms"


@pytest.mark.contract
def test_the_execution_activity_records_the_unplaced_segments_and_an_item_without_one_records_none(
    tmp_path: Path,
) -> None:
    """The execution's provenance carries `senselab:unplaced`, the notes as reported, only where there are some."""
    placed, values = _plan("fine", "note")
    _run(placed, values, tmp_path)
    plan_entity = ProvStore()
    add_plan_entity(plan_entity, placed.hash)
    run_dir = run_dir_of(placed.hash, session_root(tmp_path / "pool"))
    plan_entity.write(run_dir)
    noted = [a for a in ProvStore.read(run_dir).activities() if "senselab:unplaced" in a.node()]
    [activity] = noted
    assert prov.literal_value(activity.node()["senselab:unplaced"]) == [
        {"segment": 1, "backend": "noting", "fault": "content", "message": "a segment holds 10 ms"}
    ]


@pytest.mark.contract
def test_the_execution_activity_records_the_validation_counts_of_its_item(tmp_path: Path) -> None:
    """An item reporting validation counts carries them as `senselab:validation`; its neighbour carries none."""
    placed, values = _plan("fine", "counted")
    outcome, _ = _run(placed, values, tmp_path)
    assert outcome.done
    plan_entity = ProvStore()
    add_plan_entity(plan_entity, placed.hash)
    run_dir = run_dir_of(placed.hash, session_root(tmp_path / "pool"))
    plan_entity.write(run_dir)
    [activity] = [a for a in ProvStore.read(run_dir).activities() if "senselab:validation" in a.node()]
    assert prov.literal_value(activity.node()["senselab:validation"]) == [
        {"backend": "noting", "counts": {"bad_label": 2, "clamped": 0}, "spans_ns": {"held": [[0, 40], [80, 120]]}}
    ]


@pytest.mark.contract
def test_a_malformed_note_fails_its_job_and_no_other(tmp_path: Path) -> None:
    """A note that is not an unplaced segment is a fault of its item, and its neighbour still finishes."""
    placed, values = _plan("fine", "badnote")
    outcome, events = _run(placed, values, tmp_path)
    assert [e.kind for e in events if e.kind in {"finished", "failed"}] == ["finished", "failed"]
    assert not [e for e in events if e.kind == "unplaced"] and outcome is not None
    [failed] = [e for e in events if e.kind == "failed"]
    assert failed.failure is not None and failed.failure.fault == "content"


@pytest.mark.contract
def test_a_key_named_notes_among_the_outputs_is_no_note(tmp_path: Path) -> None:
    """Notes are a sibling of the outputs: an output called `_notes` is read as an output, never as notes."""
    placed, values = _plan("_notes")
    outcome, events = _run(placed, values, tmp_path)
    assert [e.kind for e in events if e.kind in {"finished", "failed"}] == ["finished"]
    assert not [e for e in events if e.kind == "unplaced"] and outcome is not None


def _event(kind: str, **fields: Any) -> Event:  # noqa: ANN401 - the fields of an event
    job = JobRef(plan_hash="ab" * 32, node="a", element=(0,))
    return Event(kind=kind, node="a", job=job, attempt="a", ordinal=1, writer="w", seq=0, t_ns=1, **fields)


@pytest.mark.logic
def test_an_unplaced_event_carries_its_reason_and_no_other_event_does() -> None:
    """The kind and the payload come together; the line round-trips as `run-event@11.5`."""
    reason = Unplaced(segment=3, backend="mms", fault="content", message="no character")
    event = _event("unplaced", unplaced=reason)
    assert event.format == "run-event@11.5"
    assert Event.model_validate(event.model_dump(mode="json")) == event
    with pytest.raises(ValueError, match="unplaced event"):
        _event("unplaced")
    with pytest.raises(ValueError, match="unplaced event"):
        _event("queued", unplaced=reason)
    with pytest.raises(ValueError, match="names the job"):
        Event(kind="unplaced", node="a", unplaced=reason, attempt="a", ordinal=1, writer="w", seq=0, t_ns=1)


@pytest.mark.contract
def test_the_language_of_an_item_is_on_its_event_whether_it_ran_or_was_served_from_the_store(tmp_path: Path) -> None:
    """A language note is on the job's `finished`, on its `cache_hit` in a later run, and on no other event."""
    placed, values = _plan("fine", "spoken")
    for name, kind in (("first", "finished"), ("second", "cache_hit")):
        _, events = _run(placed, values, tmp_path, name)
        ends = {e.job.element: e for e in events if e.kind == kind}
        assert set(ends) == {(0,), (1,)} and ends[(0,)].language == ()
        [noted] = ends[(1,)].language
        assert noted.backend == "noting"
        assert (noted.language_from, noted.languages) == ("assumed", ("en",))
        assert [e.kind for e in events if e.language] == [kind]


BEFORE = "56ac1d43ece079e9acd62da99fed76b37fddc606c0a9416c266a56def452cc96"
"""The hash of the plan of `fine` and `counted` when no task could declare its counts."""
KEYS_BEFORE = {
    (0,): "python-7412e668741d622ddf828b78ba53bb95873d1653d00020687687826353d26880",
    (1,): "python-c10f7f6993690d00518114ea70d2a74509e9520c4723c0846f369ebc2b048c44",
}
"""The keys of its jobs then."""


@pytest.mark.contract
def test_the_counts_of_an_item_are_on_the_event_of_its_result_and_in_reply_notes(tmp_path: Path) -> None:
    """They are there when it ran and when it was served, and unnamed where the task is not declared; no key moves."""
    placed, values = _plan("fine", "counted")
    assert placed.hash == BEFORE
    for name, kind in (("first", "finished"), ("second", "cache_hit")):
        _, events = _run(placed, values, tmp_path, name)
        assert {e.job.element: e.key for e in events if e.kind == kind} == KEYS_BEFORE
        assert [(e.kind, e.validation) for e in events if e.validation] == [
            (kind, (Validation(backend="noting", counts={"bad_label": 2}),))
        ]
        results = read_results(placed, events, lambda *_: None)
        assert results.reply_notes == [ReplyNote("r1", "a", (1,), NOTING.name, {"bad_label": 2}, 0)]
        assert repr(results) == (
            "<results of 2 records\n  notes_test.align: part of a model's reply was left out or changed (bad_label 2) "
            "for 1 record: see results.reply_notes>"
        )
        with without_tasks(NOTING.name):
            assert results.reply_notes == [ReplyNote("r1", "a", (1,), NOTING.name, {}, 1)]


@pytest.mark.contract
def test_a_call_has_the_reply_note_of_its_result_also_from_the_store(tmp_path: Path) -> None:
    """`Result.reply_notes` is there when the call ran and when it was served, and empty for a clean reply."""
    with served(tmp_path / "pool") as (session, _):
        for text, changed in (("counted", [{"bad_label": 2}]), ("counted", [{"bad_label": 2}]), ("fine", [])):
            asked = TaskCall(task=NOTING.name, task_version="1", inputs={"text": text}, params=TaskParams())
            result = call(asked, session=session, profile=POOL_PROFILE)
            assert [note.changed for note in result.reply_notes] == changed


@pytest.mark.contract
def test_of_counts_its_task_does_not_declare_only_their_number_is_shown(tmp_path: Path) -> None:
    """The run is done, and neither the notes nor the printed result has a name, which may be text of a reply."""
    placed, values = _plan("odd", "odd")
    outcome, events = _run(placed, values, tmp_path)
    assert outcome.done
    results = read_results(placed, events, lambda *_: None)
    assert results.reply_notes == [ReplyNote(f"r{i}", "a", (i,), NOTING.name, {}, 2) for i in range(2)]
    assert repr(results) == (
        "<results of 2 records\n  notes_test.align: counts that are not described (4) for 2 records: "
        "see results.reply_notes>"
    )


@pytest.mark.logic
def test_a_job_of_several_records_is_counted_once_when_printed() -> None:
    """Each of its records has the note; the counts of other jobs are added."""
    shared = [ReplyNote(record, "a", (0,), "t", {"unparsed": 1}, 1) for record in ("r0", "r1")]
    other = ReplyNote("r2", "b", (2,), "t", {"unparsed": 1, "clamped": 40}, 0)
    held = [(Record(id=f"r{i}"), Output({})) for i in range(3)]
    assert repr(ResultSet(held, reply_notes=lambda: [*shared, other])) == (
        "<results of 3 records\n  t: part of a model's reply was left out or changed (clamped 40, unparsed 2) for "
        "3 records: see results.reply_notes\n  t: counts that are not described (1) for 2 records: "
        "see results.reply_notes>"
    )


@pytest.mark.contract
def test_a_clean_run_has_no_reply_note_and_prints_none(tmp_path: Path) -> None:
    """Nothing is printed when there is nothing to say."""
    placed, values = _plan("fine")
    results = read_results(placed, _run(placed, values, tmp_path)[1], lambda *_: None)
    assert (results.reply_notes, repr(results)) == ([], "<results of 1 record>")


@pytest.mark.logic
def test_only_the_event_of_a_result_carries_counts_and_a_line_without_them_is_read() -> None:
    """A `finished` line round-trips; one written before `run-event@11.5` has none; a `queued` one is refused."""
    note = Validation(backend="mms", counts={"bad_label": 1})
    entry = EntryAddress(checksum="python-" + "1" * 64, fingerprint="2" * 64)
    line = _event("finished", key=entry.checksum, entry=entry, validation=(note,)).model_dump(mode="json")
    assert Event.model_validate(line).validation == (note,)
    old = {k: v for k, v in line.items() if k != "validation"} | {"format": "run-event@11.4"}
    assert Event.model_validate(old).validation == ()
    with pytest.raises(ValueError, match="only an event naming"):
        _event("queued", validation=(note,))


@pytest.mark.logic
def test_a_count_is_declared_as_a_change_of_the_reply_or_as_another_count() -> None:
    """One name with both meanings is refused."""
    with pytest.raises(ValueError, match="bad_label"):
        TaskSpec.model_validate({**dict(NOTING), "other_counts": {"bad_label": "x"}})


@pytest.mark.logic
def test_an_event_written_before_an_item_had_several_language_notes_is_read() -> None:
    """Its one note, or none, becomes the notes."""
    entry = {"checksum": "n-" + "1" * 64, "fingerprint": "2" * 64}
    line = _event("finished", key=entry["checksum"], entry=entry).model_dump(mode="json")
    note = {"backend": "mms", "language_from": "assumed", "languages": ["en"]}
    for older in ({**line, "format": "run-event@11.2"}, {**line, "format": "run-event@11.3"}):
        assert Event.model_validate({**older, "language": None}).language == ()
        assert Event.model_validate({**older, "language": note}).language == (LanguageNote.model_validate(note),)
    raised = Raised(error="own", at=("own",))
    failure = FaultRecord.from_exception(ValueError("m")).model_copy(update={"raised": raised})
    failed = _event("failed", fault=failure.fault, failure=failure).model_dump(mode="json")
    read = Event.model_validate({**failed, "format": "run-event@11.3", "language": None})
    assert read.failure is not None and read.failure.raised == raised and read.language == ()


@pytest.mark.logic
def test_an_unplaced_event_is_no_job_state() -> None:
    """A run's counts hold the job's `finished` alone."""
    reason = Unplaced(segment=0, backend="mms", fault="content", message="m")
    events = [_event("queued"), _event("started"), _event("unplaced", unplaced=reason)]
    assert status_from(events).counts["running"] == 1 and status_from(events).counts["done"] == 0


@pytest.mark.logic
def test_explain_shows_the_reason_an_unplaced_event_carries() -> None:
    """The line of an unplaced event says which segment, which backend, which fault class and why."""
    reason = Unplaced(segment=3, backend="mms", fault="content", message="no character")
    line = _event_line(_event("unplaced", unplaced=reason))
    assert line.endswith("segment 3 left unplaced by mms (content): no character")


def _two_plan(first: str, second: str) -> tuple[Plan, dict[str, Any]]:
    graph = Graph(
        inputs={"first": "list[json]", "second": "list[json]"},
        nodes=(
            TaskNode(id="a", task=NOTING.name, task_version="1"),
            TaskNode(id="b", task=NOTING.name, task_version="1"),
        ),
        edges=(
            Edge(source="input.first", target="a.text", kind="map"),
            Edge(source="input.second", target="b.text", kind="map"),
        ),
        outputs={"value": "b.value"},
    )
    records = [Record(id="r1", inputs={"first": ValueInput(value=first), "second": ValueInput(value=second)})]
    placed = plan(graph, RecordSet(records), config=RunConfig(), execution=POOL_PROFILE, inputs=None)
    return placed, {bind_input(name, "json", text)[0]: text for name, text in (("first", first), ("second", second))}


@pytest.mark.logic
def test_language_notes_name_each_step_that_has_one(tmp_path: Path) -> None:
    """A run's language notes name each step, with its notes, and none for a step without one."""
    placed, values = _two_plan("spoken", "heard")
    _, events = _run(placed, values, tmp_path)
    results = read_results(placed, events, lambda *_: None)
    assert results.language_notes == [
        StepLanguageNote(
            "r1", "a", (0,), NOTING.name, (LanguageNote(backend="noting", language_from="assumed", languages=("en",)),)
        ),
        StepLanguageNote(
            "r1", "b", (0,), NOTING.name, (LanguageNote(backend="noting", language_from="detected", languages=("fr",)),)
        ),
    ]
    placed, values = _two_plan("fine", "fine")
    _, events = _run(placed, values, tmp_path, "clean")
    assert read_results(placed, events, lambda *_: None).language_notes == []


@pytest.mark.contract
def test_language_notes_are_there_when_a_step_is_served_from_the_store(tmp_path: Path) -> None:
    """A `cache_hit` carries the language note of the result it serves, as a `finished` does."""
    placed, values = _two_plan("spoken", "fine")
    for name, kind in (("first", "finished"), ("second", "cache_hit")):
        _, events = _run(placed, values, tmp_path, name)
        assert [e.kind for e in events if e.kind == kind and e.language] == [kind]
        assert read_results(placed, events, lambda *_: None).language_notes == [
            StepLanguageNote(
                "r1",
                "a",
                (0,),
                NOTING.name,
                (LanguageNote(backend="noting", language_from="assumed", languages=("en",)),),
            )
        ]


@pytest.mark.contract
def test_an_isolated_worker_sends_the_notes_beside_the_outputs(backends_importable: None) -> None:
    """The client hands a result its notes as the worker wrote them, and an item with none has none."""
    with open_worker(source_tree_python(), "backends.noting_backend_fixture", init={}, request_timeout=30) as client:
        plain, noted = client.run(
            [{"id": "a", "inputs": {"text": "fine"}}, {"id": "b", "inputs": {"text": "note"}}], {}
        )
    assert "notes" not in plain and noted["outputs"] == {"value": "note"}
    assert noted["notes"] == [
        {"segment": 1, "backend": "noting", "fault": "content", "message": "a segment holds 10 ms"}
    ]
