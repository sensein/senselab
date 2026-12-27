"""A group's result that rests on a value the environment did not give: `failures` names the record and the element."""

import shutil
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import ADMITTED_LISTS, DROPPED, FLAGS, GATE, MAYBE, PARTS, SOME, packaged_here
from lineage_fixture import lineage_plan
from routes_fixture import edge, task
from senselab_core.runtime.execution.executor import EntryAddress
from senselab_core.runtime.execution.results import Output, ResultSet, read_results
from senselab_core.runtime.execution.run import Run, bind_sources, start
from senselab_core.runtime.planner import Plan
from senselab_core.testing.pools import POOL_PROFILE, served
from senselab_core.vendor.pydra.engine.portable.layout import cdir_for

pytestmark = pytest.mark.contract


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _grouped(
    nodes: Sequence[dict[str, Any]], edges: Sequence[dict[str, Any]], names: Sequence[str], groups: Sequence[str] = ()
) -> Plan:
    """Return `nodes` planned over the records `names`, by default one group, whose node `j` gives each group."""
    last = {**nodes[-1], "over": "site"}
    sites = groups or ["p"] * len(names)
    return lineage_plan([*nodes[:-1], last], edges, names, outputs={"joined": "j.value"}, groups=sites)


def _elements(names: Sequence[str], groups: Sequence[str] = ()) -> Plan:
    """Answer each part of each record's name, and name the answers of a group."""
    nodes = [task("p", PARTS), task("g", GATE), task("j", FLAGS)]
    edges = [
        edge("input.name", "p.parts", "map"),
        edge("p.answers", "g.answer", "map"),
        edge("g.ok", "j.flags", "gather"),
    ]
    return _grouped(nodes, edges, names, groups)


def _one_each(names: Sequence[str], groups: Sequence[str] = ()) -> Plan:
    """Answer each record's name, and name the answers of a group."""
    nodes = [task("g", GATE), task("j", FLAGS)]
    return _grouped(nodes, [edge("input.name", "g.answer", "map"), edge("g.ok", "j.flags")], names, groups)


def _runs(root: Path, placed: Plan, ready: Path) -> list[ResultSet]:
    """Run `placed`, make `ready` and run it again; return the results of both, read while the pool is there."""
    found = []
    with served(root / "pool", POOL_PROFILE) as (session, _):
        for _ in range(2):
            run = start(placed, session, values=bind_sources(placed))
            assert run.wait(timeout=120).done
            results = run.results()
            assert results.groups
            found.append(results)
            ready.touch()
    return found


def _listed(results: ResultSet) -> list[str]:
    assert all(fault.type == "ComputedWithout" for _, fault in results.failures)
    return [fault.message for _, fault in results.failures]


def _joined(results: ResultSet, group: str = "p") -> list[str]:
    return str(results.outputs("joined")[group]).split("+")


def test_one_element_of_several_is_named_with_its_record(tmp_path: Path) -> None:
    """Its record is in the result but for that element; a content absence beside it is not listed."""
    ready = tmp_path / "ready"
    first, second = _runs(tmp_path, _elements(["yes,no", f"yes,review:{ready},unsure", "no"]), ready)
    assert _joined(first) == ["True", "False", "True", "absent:awaiting-review", "absent:unfitted", "False"]
    assert _listed(first) == ["group 'p' was computed without element [1] of 'r1': awaiting-review; run again"]
    assert _joined(second) == ["True", "False", "True", "True", "absent:unfitted", "False"]
    assert _listed(second) == []


def test_the_one_value_of_a_record_is_named_as_the_record(tmp_path: Path) -> None:
    """It is gathered over the records alone; a content absence beside it is not listed."""
    ready = tmp_path / "ready"
    first, second = _runs(tmp_path, _one_each(["yes", f"review:{ready}", "unsure"]), ready)
    assert _joined(first) == ["True", "absent:awaiting-review", "absent:unfitted"]
    assert _listed(first) == ["group 'p' was computed without 'r1': awaiting-review; run again"]
    assert _joined(second) == ["True", "True", "absent:unfitted"] and _listed(second) == []


@pytest.mark.parametrize("groups", [["p", "p"], ["p", "q"]], ids=["one group", "two groups"])
def test_two_records_that_share_the_absent_element_are_each_named(tmp_path: Path, groups: list[str]) -> None:
    """Equal content is computed once, and it is missing in both."""
    ready = tmp_path / "ready"
    name = f"yes,review:{ready}"
    first, second = _runs(tmp_path, _elements([name, name], groups), ready)
    assert _listed(first) == [
        f"group {group!r} was computed without element [1] of 'r{i}': awaiting-review; run again"
        for i, group in enumerate(groups)
    ]
    assert _listed(second) == []


def test_a_member_that_was_dropped_is_named(tmp_path: Path) -> None:
    """The result over the others rests on it as much as one that holds the `Absent`."""
    nodes = [task("p", PARTS), task("m", MAYBE), task("j", DROPPED)]
    edges = [
        edge("input.name", "p.parts", "map"),
        edge("p.answers", "m.maybe", "map"),
        edge("m.value", "j.items", "gather"),
    ]
    first, _ = _runs(tmp_path, _grouped(nodes, edges, ["b", "content,c,environment"]), tmp_path / "ready")
    assert _joined(first) == ["m:b", "m:c"]
    assert _listed(first) == ["group 'p' was computed without element [2] of 'r1': resource-unavailable; run again"]


@pytest.mark.parametrize("held", ["environment,content", "content,environment"])
def test_one_value_with_absences_of_both_classes_is_named(tmp_path: Path, held: str) -> None:
    """It is named for the one another run may replace, wherever that one is in the value."""
    nodes = [task("s", SOME), task("j", ADMITTED_LISTS)]
    edges = [edge("input.name", "s.some", "map"), edge("s.values", "j.admitted")]
    first, _ = _runs(tmp_path, _grouped(nodes, edges, ["a", held]), tmp_path / "ready")
    assert _listed(first) == ["group 'p' was computed without 'r1': resource-unavailable; run again"]


def _answered(root: Path, name: str) -> Iterator[Run]:
    """Yield the finished run of `_elements` over the one record `name`."""
    placed = _elements([name])
    with served(root / "pool", POOL_PROFILE) as (session, _):
        run = start(placed, session, values=bind_sources(placed))
        assert run.wait(timeout=120).done
        yield run


def test_the_members_that_are_wholly_absent_or_present_are_named_without_reading_them(tmp_path: Path) -> None:
    """What the store records of their absences is enough, as their values may be large."""
    [run] = _answered(tmp_path, f"yes,review:{tmp_path / 'ready'},unsure")
    held: list[str] = []

    def read(entry: EntryAddress, identity: str) -> Mapping[str, object] | None:
        found = run._read(entry, identity)  # noqa: SLF001 - the run's own reader
        held.extend(found or ())
        return found

    results = read_results(run.plan, run.events(), read, run)
    assert _listed(results) == ["group 'p' was computed without element [1] of 'r0': awaiting-review; run again"]
    assert "ok" not in held


def test_nothing_is_said_of_an_element_that_is_gone_from_the_store(tmp_path: Path) -> None:
    """The group's result does not tell what it was, and it is not guessed."""
    [run] = _answered(tmp_path, f"yes,review:{tmp_path / 'ready'}")
    for event in run.events():
        if event.node == "g" and event.entry is not None:
            address = f"{cdir_for(event.entry.checksum)}/{event.entry.fingerprint}"
            [stored] = Path(run.store().path).glob(f"**/{address}")
            shutil.rmtree(stored)
    [(_, held)] = run.results().groups["site"]
    assert isinstance(held, Output) and held.left_out == () and run.results().failures == []
