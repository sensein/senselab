"""A record whose list is absent or empty is left out of its group: the result, the failures and the lineage name it."""

import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import pytest
from elements_fixture import (
    ADMITTED,
    BOTH,
    COUNTED,
    FILMED,
    FRAGILE,
    HEAR,
    JOIN,
    KEPT,
    MAYBE,
    SPLIT,
    TITLE,
    packaged_here,
)
from lineage_fixture import lineage_plan
from routes_fixture import edge, task
from senselab_core.kernel.dataset import FileInput, Record, ValueInput
from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.executor import EntryAddress
from senselab_core.runtime.execution.plan_walk import store_counts
from senselab_core.runtime.execution.provenance_check import check_provenance
from senselab_core.runtime.execution.results import Group, LeftOut, NotRun, Output, Reader, ResultSet, read_results
from senselab_core.runtime.execution.run import Run, bind_sources, start
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE, served
from senselab_core.testing.synth_video import write_avi
from senselab_core.testing.undeclared import without_tasks

pytestmark = pytest.mark.contract

OUTPUTS = {"joined": "j.value"}


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _plan(spans: Sequence[str], groups: Sequence[str] = (), split: TaskSpec = SPLIT) -> Plan:
    """Split each record's `spans`, hear each segment, and join what was heard per site, by default one for all."""
    port = "spans" if split is SPLIT else "counted"
    nodes = [task("s", split), task("h", HEAR), {**task("j", JOIN), "over": "site"}]
    edges = [
        edge("input.name", f"s.{port}", "map"),
        edge("s.segments", "h.audio", "map"),
        edge("h.value", "j.values", "gather"),
    ]
    return lineage_plan(nodes, edges, spans, outputs=OUTPUTS, groups=groups or ["p"] * len(spans))


def _results(root: Path, *plans: Plan) -> list[ResultSet]:
    """Run `plans` in turn on one pool and one store; return the results of each."""
    found = []
    with served(root / "pool", POOL_PROFILE) as (session, _):
        for placed in plans:
            run = start(placed, session, values=bind_sources(placed))
            assert run.wait(timeout=120).done
            found.append(run.results())
    return found


def _given(results: ResultSet, at: int = 0) -> tuple[Group, Output]:
    group, held = results.groups["site"][at]
    assert isinstance(held, Output)
    return group, held


def _absent(record: str, row: int, port: str = "segments") -> LeftOut:
    return LeftOut(record, "values", f"s[{row}].{port}", cause_class="content", cause="no-speech")


@pytest.mark.parametrize("at", [0, 1, 2])
@pytest.mark.parametrize("split", [SPLIT, COUNTED], ids=["its only output", "one of two outputs"])
def test_a_record_whose_list_is_absent_is_named_on_the_result(tmp_path: Path, at: int, split: TaskSpec) -> None:
    """First, in the middle or last, it is named with the cause and the job that gave it; the others are joined."""
    spans = ["b", "c"]
    spans.insert(at, "content")
    [results] = _results(tmp_path, _plan(spans, split=split))
    _, held = _given(results)
    assert str(held.outputs["joined"]).count("+") == 1
    assert held.left_out == (_absent(f"r{at}", at),)
    assert str(held.left_out[0]) == f"computed without 'r{at}': no-speech (s[{at}].segments)"
    assert results.failures == []


def test_the_lineage_names_the_record_and_the_job(tmp_path: Path) -> None:
    """The entry that read the group says which record it did without, and why."""
    [results] = _results(tmp_path, _plan(["b", "content", "", "c"]))
    shown = str(results.lineage("joined", "p")).splitlines()
    assert "   values: computed without 'r1': no-speech (s[1].segments)" in shown
    assert "   values: computed without 'r2': its list is empty (s[2].segments)" in shown


def test_an_empty_list_is_named_as_empty_and_never_as_absent(tmp_path: Path) -> None:
    """It has no cause, and it is not a note on the result: the record was read and has nothing in it."""
    [results] = _results(tmp_path, _plan(["b", ""]))
    _, held = _given(results)
    assert held.left_out == () and results.failures == []
    assert "absent" not in str(results.lineage("joined", "p"))


def test_a_group_in_which_every_list_is_absent_is_that_absence(tmp_path: Path) -> None:
    """Nothing was computed, so no record is named as left out; the other group is not touched."""
    [results] = _results(tmp_path, _plan(["content", "b", "content"], ["p", "q", "p"]))
    joined = results.outputs("joined")
    assert getattr(joined["p"], "cause", None) == "no-speech"
    assert [_given(results, i)[1].left_out for i in (0, 1)] == [(), ()]


def test_an_environment_cause_is_listed_with_the_failures_until_a_run_takes_the_record_in(tmp_path: Path) -> None:
    """The first run gives a result and says to run again; the second reads the record and lists nothing."""
    ready = tmp_path / "ready"
    placed = _plan(["b", f"review:{ready}", "c"])
    with served(tmp_path / "pool", POOL_PROFILE) as (session, _):
        first = start(placed, session, values=bind_sources(placed))
        first.wait(timeout=120)
        before = first.results()
        group, held = _given(before)
        listed = before.failures
        ready.touch()
        second = start(placed, session, values=bind_sources(placed))
        second.wait(timeout=120)
        after = second.results()
        [(of, fault)] = listed
        assert str(held.outputs["joined"]).count("+") == 1
        assert (of, fault.type) == (group, "ComputedWithout")
        assert fault.message == "group 'p' was computed without 'r1': awaiting-review; run again"
        assert str(_given(after)[1].outputs["joined"]).count("+") == 2
        assert after.failures == [] and _given(after)[1].left_out == ()


def test_two_runs_that_share_an_entry_have_a_note_each(tmp_path: Path) -> None:
    """The note is of the run and not of the stored result: one group did without a record, the other has none."""
    without, whole = _results(tmp_path, _plan(["b", "content", "c"]), _plan(["b", "c"]))
    (_, one), (_, other) = _given(without), _given(whole)
    assert one.entries == other.entries and one.outputs == other.outputs
    assert one.left_out == (_absent("r1", 1),) and other.left_out == ()
    again = str(whole.lineage("joined", "p"))
    assert "computed without" not in again


def test_the_order_of_the_runs_does_not_matter(tmp_path: Path) -> None:
    """A result made of a whole group and served to one with a record left out has the note there."""
    whole, without = _results(tmp_path, _plan(["b", "c"]), _plan(["b", "content", "c"]))
    assert _given(whole)[1].left_out == () and _given(without)[1].left_out == (_absent("r1", 1),)


def _heard(spans: Sequence[str], reader: TaskSpec, hear: TaskSpec = HEAR) -> Plan:
    """Read by `reader` what `hear` heard in each segment of all records, in one group."""
    nodes = [task("s", SPLIT), task("h", hear), {**task("j", reader), "over": "site"}]
    edges = [
        edge("input.name", "s.spans", "map"),
        edge("s.segments", f"h.{next(iter(hear.inputs))}", "map"),
        edge("h.value", f"j.{next(iter(reader.inputs))}", "gather"),
    ]
    return lineage_plan(nodes, edges, spans, outputs=OUTPUTS, groups=["p"] * len(spans))


def _accepting(spans: Sequence[str]) -> Plan:
    """Join what was heard of all records by a task that accepts an absent member of its list."""
    return _heard(spans, ADMITTED)


@pytest.mark.parametrize("at", [0, 1, 2])
def test_a_task_that_accepts_an_absent_member_gets_it_at_the_records_place(tmp_path: Path, at: int) -> None:
    """The list has the elements of each record in order, and one `Absent` for a record whose list is absent."""
    spans = ["b,c", "d"]
    spans.insert(at, "content")
    [plain, results] = _results(tmp_path, _accepting(["b,c", "d"]), _accepting(spans))
    parts = str(_given(plain)[1].outputs["joined"]).split("+")
    parts.insert([0, 2, 3][at], "absent:no-speech")
    held = _given(results)[1]
    assert str(held.outputs["joined"]).split("+") == parts
    assert held.left_out == () and "computed without" not in str(results.lineage("joined", "p"))
    assert f"s[{at}]" in str(results.lineage("joined", "p"))


def test_a_task_that_accepts_gets_every_absent_list_and_no_place_for_an_empty_one(tmp_path: Path) -> None:
    """A group without any element is still computed; an empty list adds nothing to it."""
    [absent, empty] = _results(tmp_path, _accepting(["content", "content"]), _accepting(["b", "", "content"]))
    assert _given(absent)[1].outputs["joined"] == "absent:no-speech+absent:no-speech"
    assert str(_given(empty)[1].outputs["joined"]).endswith("+absent:no-speech")
    assert str(_given(empty)[1].outputs["joined"]).count("+") == 1


def test_an_accepted_environment_absence_is_replaced_by_the_records_elements_in_the_next_run(tmp_path: Path) -> None:
    """The first run's result has the `Absent` in it, and is not served to the second, which reads the element."""
    ready = tmp_path / "ready"
    placed = _accepting(["b", f"review:{ready}", "c"])
    with served(tmp_path / "pool", POOL_PROFILE) as (session, _):
        found, listed = [], []
        for _ in range(2):
            run = start(placed, session, values=bind_sources(placed))
            run.wait(timeout=120)
            results = run.results()
            found.append(str(_given(results)[1].outputs["joined"]).split("+"))
            listed.append([(of, fault.type, fault.message) for of, fault in results.failures])
            ready.touch()
    message = "group 'p' was computed without 'r1': awaiting-review; run again"
    assert listed == [[(_given(results)[0], "ComputedWithout", message)], []]
    assert found[0][1] == "absent:awaiting-review" and not found[1][1].startswith("absent")
    assert [found[0][i] for i in (0, 2)] == [found[1][i] for i in (0, 2)]


def test_the_lineage_leads_from_each_member_to_its_record(tmp_path: Path) -> None:
    """Also of records of equal content, which share their entries, and of the one whose list is absent."""
    [results] = _results(tmp_path, _accepting(["b", "b", "content"]))
    shown = str(results.lineage("joined", "p"))
    assert "admitted: absent (content: no-speech): segments of" in shown
    assert all(f"input 'name' of record 'r{i}'" in shown for i in range(3))


@pytest.mark.parametrize("split", [SPLIT, COUNTED], ids=["its only output", "one of two outputs"])
def test_a_list_that_is_gone_from_the_store_is_not_called_empty(tmp_path: Path, split: TaskSpec) -> None:
    """The group's result is kept, and it is not told whether the record had no segment or was absent."""
    placed = _plan(["b", ""], split=split)
    with served(tmp_path / "pool", POOL_PROFILE) as (session, _):
        run = start(placed, session, values=bind_sources(placed))
        run.wait(timeout=120)
        results = read_results(placed, run.events(), _without_segments(run), run)
    [gone] = _given(results)[1].left_out
    assert (gone.record, gone.gone, gone.cause) == ("r1", True, None)
    assert "is not known" in str(gone) and "empty" not in str(gone)
    assert results.failures == []


MAYBE_ALONE = ([task("m", MAYBE)], [edge("input.name", "m.maybe", "map")])


def _unread(record: str, source: str, port: str) -> LeftOut:
    return LeftOut(record, port, source, cause_class="content", cause="unreadable", unread=True, input="name")


@pytest.mark.parametrize("after", [None, TITLE, KEPT], ids=["alone", "a step after it", "a step that accepts"])
def test_a_file_that_cannot_be_read_is_named_by_record_and_input(tmp_path: Path, after: TaskSpec | None) -> None:
    """Whatever follows, each is named once, and the printed results say how many; another absence is no such file."""
    nodes, edges = [task("m", MAYBE)], [edge("input.name", "m.maybe", "map")]
    spans = ["b", "unreadable", "content", "unreadable"]
    if after is not None:
        nodes.append(task("t", after))
        edges.append(edge("m.value", f"t.{next(iter(after.inputs))}"))
    placed = lineage_plan(nodes, edges, spans, outputs={"out": f"{nodes[-1]['id']}.value"})
    [results] = _results(tmp_path, placed)
    assert results.left_out == [_unread(f"r{i}", f"m[{i}].value", "maybe") for i in (1, 3)]
    assert str(results.left_out[0]) == "input 'name' of 'r1': unreadable (m[1].value)"
    assert repr(results) == "<results of 4 records, 2 unreadable: see results.left_out>" and results.failures == []


@pytest.mark.parametrize("reader", [JOIN, ADMITTED], ids=["propagates", "accepts"])
def test_a_file_a_group_went_without_is_named_once(tmp_path: Path, reader: TaskSpec) -> None:
    """The group's note and the record's are one line, with the input; so it is when the whole group is absent."""
    [some, none] = _results(tmp_path, _heard(["b", "unreadable", "c"], reader), _heard(["unreadable"], reader))
    assert some.left_out == [_unread("r1", "s[1].segments", "spans")] and some.failures == []
    assert none.left_out == [_unread("r0", "s[0].segments", "spans")]
    assert "1 unreadable" in repr(some) and "1 unreadable" in repr(none)


@pytest.mark.parametrize("reader", [JOIN, ADMITTED], ids=["propagates", "accepts"])
@pytest.mark.parametrize("renamed", [None, TITLE.name], ids=["not declared", "renamed"])
def test_a_group_is_read_where_its_tasks_are_not_declared(
    tmp_path: Path, reader: TaskSpec, renamed: str | None
) -> None:
    """Its value, the file it went without and the failures are those a process that has the tasks reads."""
    names = ["b", "unreadable", f"review:{tmp_path / 'ready'}"]
    placed = _heard(names, reader)
    [results] = _results(tmp_path, placed)
    assert isinstance(results.run, Run)

    def read(given: ResultSet) -> tuple[object, ...]:
        return dict(given.outputs("joined")), given.left_out, given.failures

    known = read(results)
    assert (len(results.left_out), len(results.failures)) == (2, 1)
    with without_tasks(*(node.task for node in placed.graph.nodes), renamed=renamed):
        assert read(results.run.results()) == known


def test_a_group_whose_task_accepts_an_absence_names_the_file_it_did_without(tmp_path: Path) -> None:
    """On the group's own result; an absence that says something of the recording is not named."""
    nodes = [task("m", MAYBE), {**task("j", ADMITTED), "over": "site"}]
    edges = [edge("input.name", "m.maybe", "map"), edge("m.value", "j.admitted")]
    placed = lineage_plan(nodes, edges, ["b", "unreadable", "content"], outputs=OUTPUTS, groups=["p"] * 3)
    [results] = _results(tmp_path, placed)
    assert [(gone.record, gone.cause) for gone in _given(results)[1].left_out] == [("r1", "unreadable")]
    assert results.left_out == [_unread("r1", "m[1].value", "maybe")] and "1 unreadable" in repr(results)


@pytest.mark.parametrize("names", [["unreadable", "unreadable", "b"], ["b", "unreadable", "b", "unreadable"]])
@pytest.mark.parametrize("grouped", [False, True], ids=["alone", "in a group"])
def test_each_record_of_equal_bad_files_is_named_in_every_run(tmp_path: Path, names: list[str], grouped: bool) -> None:
    """One job serves the two, such as empty files; so do a resumed run and another run served from the store."""

    def planned(over: list[str]) -> Plan:
        return _plan(over) if grouped else lineage_plan(*MAYBE_ALONE, over, outputs={"out": "m.value"})

    first, resumed, served_again = _results(tmp_path, planned(names), planned(names), planned([*names, "c"]))
    made, port = ("s[{}].segments", "spans") if grouped else ("m[{}].value", "maybe")
    bad = [_unread(f"r{i}", made.format(i), port) for i, name in enumerate(names) if name == "unreadable"]
    for results in (first, resumed, served_again):
        assert results.left_out == bad
        assert repr(results) == f"<results of {len(results)} records, 2 unreadable: see results.left_out>"


def test_a_file_that_several_steps_read_is_named_once(tmp_path: Path) -> None:
    """The first of the steps is given, and what the groups of the others went without is not said again."""
    nodes = [task("a", MAYBE), task("m", MAYBE), {**task("j", ADMITTED), "over": "site"}]
    edges = [edge("input.name", "a.maybe", "map"), edge("input.name", "m.maybe", "map"), edge("m.value", "j.admitted")]
    placed = lineage_plan(nodes, edges, ["b", "unreadable"], outputs=OUTPUTS, groups=["p"] * 2)
    [results] = _results(tmp_path, placed)
    assert len(_given(results)[1].left_out) == 1
    assert results.left_out == [_unread("r1", "a[1].value", "maybe")]


@pytest.mark.parametrize("own", [True, False], ids=["its own video and label", "only the label its own"])
def test_a_step_with_several_inputs_names_the_video_or_no_input(tmp_path: Path, own: bool) -> None:
    """The step says only that a file was unreadable; an input that is no video is never named for it."""
    path = write_avi(tmp_path / "a.avi", frames=2)
    nodes = [task("f", FILMED)] if own else [task("t", TITLE), task("f", BOTH)]
    edges = [edge("input.name", "f.about" if own else "f.right", "map")]
    edges.append(edge("input.film", "f.film", "map") if own else edge("input.name", "t.title", "map"))
    edges.extend([] if own else [edge("t.value", "f.left")])
    inputs = {"name": "list[json]", **({"film": "list[Video]"} if own else {})}
    graph = Graph.model_validate({"inputs": inputs, "nodes": nodes, "edges": edges, "outputs": {"out": "f.value"}})
    held = {"name": ValueInput(value="unreadable"), **({"film": FileInput(path=str(path))} if own else {})}
    placed = plan(graph, RecordSet([Record(id="r1", inputs=held)]), config=RunConfig(), execution=POOL_PROFILE)
    [results] = _results(tmp_path, placed)
    [gone] = results.left_out
    named = "input 'film'" if own else "an input"
    assert str(gone) == f"{named} of 'r1': unreadable (f[0].value)"
    assert repr(results) == "<results of 1 record, 1 unreadable: see results.left_out>"


def test_printing_the_results_reads_nothing_from_the_store(tmp_path: Path) -> None:
    """The count comes from the events of the run, also for a step of two outputs in front of a group."""
    placed = _plan(["b", "unreadable", "c"], split=COUNTED)
    with served(tmp_path / "pool", POOL_PROFILE) as (session, _):
        run = start(placed, session, values=bind_sources(placed))
        run.wait(timeout=120)
        reads: list[EntryAddress] = []

        def read(entry: EntryAddress, identity: str) -> Mapping[str, object] | None:
            reads.append(entry)
            return run._read(entry, identity)  # noqa: SLF001 - the run's own reader

        results = read_results(placed, run.events(), read, run)
        Path(run.store().path).rename(tmp_path / "gone")
        assert repr(results) == "<results of 3 records, 1 unreadable: see results.left_out>" and reads == []


def test_results_without_a_file_that_cannot_be_read_say_only_how_many_they_are(tmp_path: Path) -> None:
    """An environment absence of a group is in the same list."""
    [whole, waiting] = _results(tmp_path, _plan(["b", "c"]), _plan(["b", f"review:{tmp_path / 'never'}"]))
    assert repr(whole) == "<results of 2 records>" and whole.left_out == []
    assert [(gone.record, gone.cause, gone.input) for gone in waiting.left_out] == [("r1", "awaiting-review", None)]


def _without_segments(run: Run) -> Reader:
    """Return the reader of `run`'s results that finds no entry of a list of segments."""

    def read(entry: EntryAddress, identity: str) -> Mapping[str, object] | None:
        held = run._read(entry, identity)  # noqa: SLF001 - the run's own reader
        return None if held is not None and "segments" in held else held

    return read


def _events(run: Run, node: str) -> list[tuple[str, tuple[str, ...]]]:
    return [(e.kind, e.upstream) for e in run.events() if e.node == node and e.kind in ("blocked", "cancelled")]


@pytest.mark.parametrize("reader", [JOIN, ADMITTED], ids=["propagates", "accepts"])
def test_a_group_blocked_by_a_member_names_its_node_and_its_fault(tmp_path: Path, reader: TaskSpec) -> None:
    """One member fails, so the group is not computed; what it reads is named by its node of the graph."""
    placed = _heard(["b,a", "c"], reader, FRAGILE)
    with served(tmp_path / "pool", POOL_PROFILE) as (session, _):
        run = start(placed, session, values=bind_sources(placed))
        run.wait(timeout=120)
        [(_, held)] = run.results().groups["site"]
    assert _events(run, "j") == [("blocked", ("h",))]
    assert isinstance(held, NotRun) and held.kind == "blocked" and held.because is not None


@pytest.mark.parametrize("reader", [JOIN, ADMITTED], ids=["propagates", "accepts"])
def test_a_run_that_was_cancelled_is_completed_by_the_next(tmp_path: Path, reader: TaskSpec) -> None:
    """Every record is there twice, so jobs that share a key are withdrawn; the next run gives the whole group."""
    letters = [f"{chr(0x4E00 + 2 * i)},{chr(0x4E01 + 2 * i)}" for i in range(12)]
    placed = _heard(["content", *letters, *letters], reader)
    with served(tmp_path / "pool", POOL_PROFILE) as (session, _):
        first = start(placed, session, values=bind_sources(placed))
        deadline = time.monotonic() + 60
        while not any(e.kind == "finished" and e.node == "h" for e in first.events()) and time.monotonic() < deadline:
            time.sleep(0.01)
        first.cancel()
        assert first.wait(timeout=120).cancelled
        assert [upstream for kind, upstream in _events(first, "j") if kind == "cancelled"] == [("h",)]
        second = start(placed, session, values=bind_sources(placed))
        assert second.wait(timeout=120).done
        joined = str(_given(second.results())[1].outputs["joined"]).split("+")
        report = check_provenance(second.run_dir)
    assert len(joined) == 4 * len(letters) + (reader is ADMITTED) and not report.problems


@pytest.mark.parametrize("reader", [JOIN, ADMITTED], ids=["propagates", "accepts"])
def test_the_plan_of_the_next_run_finds_the_groups_result_in_the_store(tmp_path: Path, reader: TaskSpec) -> None:
    """The plan follows the group's members as the run does, so it asks the store for the same key."""
    placed = _heard(["b", "content", "c", "b"], reader)
    with served(tmp_path / "pool", POOL_PROFILE) as (session, _):
        values = bind_sources(placed)
        assert start(placed, session, values=values).wait(timeout=120).done
        counted = store_counts(
            placed, values, store=session.store, work=tmp_path / "work", run=RunConfig(), profile=POOL_PROFILE
        )
    found = {(node, element): outcome for held in counted.values() for node, element, outcome in held.jobs}
    assert found["j", (0,)] == "servable" and "computed" not in found.values()
