"""Loops compiled onto pydra's `workflow.loop`: one requirement of § Loop requirements per test, L1-L6."""

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from elements_fixture import FLAGS, packaged_here
from loops_fixture import loop_plan, looped
from routes_fixture import task
from runs_fixture import ended as _ended
from runs_fixture import run_served as _run
from senselab_core.kernel.absent import Absent
from senselab_core.runtime.execution.events import Event, LoopEnd, read_events, run_dir_of
from senselab_core.runtime.execution.records import add_plan_entity
from senselab_core.runtime.execution.results import Output
from senselab_core.runtime.planner import NotRunYet, resume
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.pools import POOL_PROFILE, served, session_root

pytestmark = pytest.mark.contract


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _keys(events: Sequence[Event], node: str) -> dict[tuple[int, ...], str | None]:
    """Return the key each element of `node` ended under."""
    return {e.job.element: e.key for e in events if e.job and e.node == node and e.kind in ("finished", "cache_hit")}


def _round_nodes(events: Sequence[Event]) -> set[str]:
    return {e.job.node for e in events if e.job and e.job.node.startswith("l/")}


def test_loop_stops_on_until(tmp_path: Path) -> None:
    """L1: each record's loop stops at its first round whose `until` is true; `k` reads that round's value."""
    outcome, values, events = _run(loop_plan(looped(), ["0|u3", "0|u1"]), tmp_path)
    assert outcome.done
    assert outcome.loops == {"l": {(0,): LoopEnd(rounds=3, stopped="until"), (1,): LoopEnd(rounds=1, stopped="until")}}
    assert values["l/r0/s"] == {(0,): "1|u3", (1,): "1|u1"}
    assert values["l/r2/s"] == {(0,): "3|u3"}
    assert _round_nodes(events) == {"l/r0/s", "l/r1/s", "l/r2/s"}
    assert values["k"] == {(0,): "t:3|u3", (1,): "t:1|u1"}


def test_loop_stops_on_absent_until_with_its_absent(tmp_path: Path) -> None:
    """L1: an `Absent` `until` stops the loop, and the loop's outputs are that `Absent`, its class and cause kept."""
    outcome, _, _ = _run(loop_plan(looped(), ["0|a2", "0|u1"]), tmp_path)
    assert outcome.loops == {"l": {(0,): LoopEnd(rounds=2, stopped="absent"), (1,): LoopEnd(rounds=1, stopped="until")}}
    assert outcome.absent["k"] == {(0,): Absent(cause_class="content", cause="unfitted")}


def test_loop_max_rounds_reports_max_rounds(tmp_path: Path) -> None:
    """L2: `max_rounds` stops a loop never done, and its stop is `max-rounds`."""
    outcome, values, events = _run(loop_plan(looped(max_rounds=2), ["0|u9"]), tmp_path)
    assert outcome.done
    assert outcome.loops == {"l": {(0,): LoopEnd(rounds=2, stopped="max-rounds")}}
    assert _round_nodes(events) == {"l/r0/s", "l/r1/s"}
    assert values["k"] == {(0,): "t:2|u9"}


def test_loop_cycle_stop_reports_cycle(tmp_path: Path) -> None:
    """L3: a round reading what an earlier round read has its checksum, and stops the loop; its job is that one's twin.

    From 0 under a cap of 2, rounds r0-r2 read 0, 1 and 2, and r3 reads 2 again.
    """
    outcome, values, events = _run(loop_plan(looped(), ["0|c2"]), tmp_path)
    assert outcome.done
    assert outcome.loops == {"l": {(0,): LoopEnd(rounds=4, stopped="cycle")}}
    assert _keys(events, "l/r3/s") == _keys(events, "l/r2/s")
    assert _ended(events, "l/r3/s") == {(0,): "cache_hit"}
    assert values["k"] == {(0,): "t:2|c2"}


def test_loop_round_checksums_distinct_when_carry_changes(tmp_path: Path) -> None:
    """L4: rounds whose carried inputs differ have distinct checksums."""
    _, _, events = _run(loop_plan(looped(), ["0|u3"]), tmp_path)
    keys = [_keys(events, f"l/r{k}/s")[(0,)] for k in range(3)]
    assert None not in keys and len(set(keys)) == len(keys)


def test_carry_of_non_list_port_keys_by_content(tmp_path: Path) -> None:
    """A carried `json` port keys by its content: a round reading a value carried keys as one given it as an input.

    Record 0's first round gives `1|c1` from `0|c1`, which its second round reads as record 1's first round reads its
    start. Record 1's second round repeats its first, read once as a graph input and once carried, and stops its loop.
    """
    outcome, _, events = _run(loop_plan(looped(), ["0|c1", "1|c1"]), tmp_path)
    assert outcome.done
    assert _keys(events, "l/r1/s")[(0,)] == _keys(events, "l/r0/s")[(1,)]
    assert outcome.loops["l"] == {(0,): LoopEnd(rounds=3, stopped="cycle"), (1,): LoopEnd(rounds=2, stopped="cycle")}


def test_resume_replays_loop_rounds_from_store(tmp_path: Path) -> None:
    """L5: a resume serves the committed rounds and recomputes only the rest.

    The third round's `until` is absent for its environment until a review exists, so the first run stops there.
    """
    reviewed = tmp_path / "reviewed"
    store = tmp_path / "store"
    placed = loop_plan(looped(), [f"0|w3:{reviewed}"])
    with served(tmp_path / "pool", store=store) as (session, _):
        first = placed.run(session, store=store)
        assert first.wait(60).done
        [(_, given)] = list(first.results())
        assert isinstance(given, Output) and isinstance(absent := given.outputs["value"], Absent)
        assert (absent.cause_class, absent.cause) == ("environment", "awaiting-review")
        reviewed.touch()
        resumed = resume(placed.hash, execution=POOL_PROFILE, store=store, session=session)
        assert resumed.wait(60).done
        [(_, output)] = list(resumed.results())
    events = read_events(resumed.run_dir)
    last = max(e.ordinal for e in events)
    after = [e for e in events if e.ordinal == last]
    assert {n: _ended(after, n) for n in sorted(_round_nodes(after))} == {
        "l/r0/s": {(0,): "cache_hit"},
        "l/r1/s": {(0,): "cache_hit"},
        "l/r2/s": {(0,): "finished"},
    }
    assert isinstance(output, Output) and output.outputs["value"] == f"t:3|w3:{reviewed}"


def test_loop_rounds_have_distinct_event_ids(tmp_path: Path) -> None:
    """L6: round `k`'s node is `<loop>/r<k>/<node>` in events and in each activity; the loop's end is its own."""
    placed = loop_plan(looped(), ["0|u3"])
    outcome, _, events = _run(placed, tmp_path)
    assert outcome.done
    assert sorted((e.node, e.job.element) for e in events if e.job and e.kind == "finished") == [
        ("k", (0,)),
        ("l/r0/s", (0,)),
        ("l/r1/s", (0,)),
        ("l/r2/s", (0,)),
    ]
    entity = ProvStore()
    add_plan_entity(entity, placed.hash)
    run_dir = run_dir_of(placed.hash, session_root(tmp_path / "pool"))
    entity.write(run_dir)
    named: dict[str, int] = {}
    for activity in ProvStore.read(run_dir).activities():
        [association] = cast("list[dict[str, Any]]", activity.node()["prov:qualifiedAssociation"])
        node = association["prov:hadRole"]["senselab:nodeId"]
        named[node] = named.get(node, 0) + 1
    assert named == {"l/r0/s": 1, "l/r1/s": 1, "l/r2/s": 1, "k": 1, "l": 1}


def test_how_each_loop_ended_is_in_events_provenance_and_results(tmp_path: Path) -> None:
    """A record stopped at `max_rounds` and one that converged are told apart in events, provenance and `results()`."""
    ends = {(0,): LoopEnd(rounds=2, stopped="max-rounds"), (1,): LoopEnd(rounds=1, stopped="until")}
    store = tmp_path / "store"
    placed = loop_plan(looped(max_rounds=2), ["0|u9", "0|u1"])
    with served(tmp_path / "pool", store=store) as (session, _):
        ran = placed.run(session, store=store)
        assert ran.wait(60).done
        given = {record.id: output for record, output in ran.results()}
    assert {e.job.element: e.loop for e in ran.events() if e.kind == "loop" and e.job and e.node == "l"} == ends
    found = {}
    for activity in ProvStore.read(ran.run_dir).activities():
        node = cast("dict[str, Any]", activity.node())
        if "senselab:LoopEnd" in node["@type"]:
            [association] = node["prov:qualifiedAssociation"]
            assert association["prov:hadRole"]["senselab:nodeId"] == "l"
            element = tuple(node["senselab:element"]["@value"])
            found[element] = LoopEnd(rounds=node["senselab:rounds"], stopped=node["senselab:stopped"])
    assert found == ends
    assert {i: cast("Output", given[f"r{i}"]).loops for i in range(2)} == {i: {"l": ends[(i,)]} for i in range(2)}


CONVERGED_READ = {
    "nodes": [*looped()["nodes"], task("f", FLAGS)],
    "edges": [*looped()["edges"], {"source": "l.converged", "target": "f.flags", "kind": "collect", "position": 0}],
}
"""`f` reads the loop's own `converged` output."""


@pytest.mark.parametrize(
    ("change", "construct"),
    [(CONVERGED_READ, "l.converged"), ({"outputs": {"value": "l.value"}}, "l.value")],
    ids=["own-output-read", "graph-output"],
)
def test_loop_reads_the_run_does_not_make_are_refused_at_plan(change: dict[str, Any], construct: str) -> None:
    """A read of a loop's `rounds`, `converged` or `stopped`, and a graph output from a loop, are refused at plan."""
    with pytest.raises(NotRunYet, match=construct):
        loop_plan({**looped(), **change}, ["0|u1"])
