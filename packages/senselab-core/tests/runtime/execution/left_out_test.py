"""A record whose list is absent or empty is left out of its group: the result, the failures and the lineage name it."""

from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
import soundfile
from backends.elements_backend_fixture import NS_PER_SPAN, RATE, samples
from elements_fixture import ADMITTED, COUNTED, ECHO, FIRST, FIRST_ADMITTED, HEAR, JOIN, QUIET, SPLIT, packaged_here
from lineage_fixture import lineage_plan
from routes_fixture import edge, task
from senselab_core.kernel.dataset import FileInput, Record
from senselab_core.kernel.declare import TaskSpec
from senselab_core.kernel.graph import Graph
from senselab_core.kernel.identity import InputIdentity
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime.call import RunConfig, bind_input
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.results import Group, LeftOut, Output, ResultSet
from senselab_core.runtime.execution.run import bind_sources, start
from senselab_core.runtime.planner import Plan, plan
from senselab_core.testing.pools import POOL_PROFILE, served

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


def _accepting(spans: Sequence[str]) -> Plan:
    """Join what was heard of all records by a task that accepts an absent member of its list."""
    nodes = [task("s", SPLIT), task("h", HEAR), {**task("j", ADMITTED), "over": "site"}]
    edges = [
        edge("input.name", "s.spans", "map"),
        edge("s.segments", "h.audio", "map"),
        edge("h.value", "j.admitted", "gather"),
    ]
    return lineage_plan(nodes, edges, spans, outputs=OUTPUTS, groups=["p"] * len(spans))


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
        found = []
        for _ in range(2):
            run = start(placed, session, values=bind_sources(placed))
            run.wait(timeout=120)
            found.append(str(_given(run.results())[1].outputs["joined"]).split("+"))
            ready.touch()
    assert found[0][1] == "absent:awaiting-review" and not found[1][1].startswith("absent")
    assert [found[0][i] for i in (0, 2)] == [found[1][i] for i in (0, 2)]


def test_the_lineage_leads_from_each_member_to_its_record(tmp_path: Path) -> None:
    """Also of records of equal content, which share their entries, and of the one whose list is absent."""
    [results] = _results(tmp_path, _accepting(["b", "b", "content"]))
    shown = str(results.lineage("joined", "p"))
    assert "admitted: absent (content: no-speech): segments of" in shown
    assert all(f"input 'name' of record 'r{i}'" in shown for i in range(3))


@pytest.mark.parametrize("reader", [FIRST, FIRST_ADMITTED], ids=["propagates", "accepts"])
def test_a_group_reads_an_entry_two_groups_share_at_its_own_records_time(tmp_path: Path, reader: TaskSpec) -> None:
    """Two recordings hold the same second of sound, so its result is one entry, and each group has its own time."""
    starts = {"p": 1000 * NS_PER_SPAN, "q": 5000 * NS_PER_SPAN}
    values: dict[InputIdentity, object] = {}
    records = []
    for site, start_ns in starts.items():
        path = tmp_path / f"{site}.wav"
        soundfile.write(path, samples(site), RATE, subtype="FLOAT")
        identity, held, *_ = bind_input("recording", "Audio", str(path))
        assert isinstance(held, Audio)
        values[identity] = held.model_copy(update={"anchor": TimeAnchor(clock_id="day", absolute_start_ns=start_ns)})
        records.append(Record(id=site, inputs={"recording": FileInput(path=str(path))}, entities={"site": site}))
    document = {
        "inputs": {"recording": "list[Audio]"},
        "nodes": [task("s", QUIET), task("e", ECHO), {**task("j", reader), "over": "site"}],
        "edges": [
            edge("input.recording", "s.quiet", "map"),
            edge("s.segments", "e.echo", "map"),
            edge("e.audio", "j.first", "gather"),
        ],
        "outputs": {"first": "j.audio"},
    }
    placed = plan(Graph.model_validate(document), RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)
    with served(tmp_path / "pool", POOL_PROFILE) as (session, _):
        run = start(placed, session, values=values)
        assert run.wait(timeout=120).done
        found = {site: held["anchor"]["absolute_start_ns"] for site, held in run.results().outputs("first").items()}
    assert found == {site: start_ns + NS_PER_SPAN for site, start_ns in starts.items()}
