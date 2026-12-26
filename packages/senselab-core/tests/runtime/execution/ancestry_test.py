"""The recorded lineage of a stored result: `ancestry` over entries, and `Result.lineage` of a call."""

import sys
from collections.abc import Iterator, Mapping
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import DROPPED, HEAR, KEPT, MAYBE, SPLIT, TITLE, packaged_here
from lineage_fixture import EQUAL, lineage_plan, run_plan
from loops_fixture import loop_plan, looped
from routes_fixture import ONE_CASE, edge, route_plan, task
from senselab_core.runtime.call import TaskCall
from senselab_core.runtime.execution import portable
from senselab_core.runtime.execution.ancestry import (
    AbsentNode,
    EntryNode,
    Lineage,
    SourceNode,
    Stored,
    UnrecordedNode,
    ancestry,
)
from senselab_core.runtime.execution.calls import call
from senselab_core.runtime.execution.executor import EntryAddress, Producer, ResultRef
from senselab_core.runtime.execution.lineage import (
    READS_FORM,
    AbsentValueRead,
    InputRead,
    ReadRecord,
    ValueRead,
    lineage_digest,
)
from senselab_core.testing.pools import POOL_PROFILE, served

pytestmark = pytest.mark.contract


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _stored(ref: ResultRef) -> Stored:
    assert ref.entry is not None and ref.output_identity is not None and ref.lineage is not None
    return Stored(ref.entry, ref.output_identity, ref.lineage)


def _entries(found: Lineage) -> list[EntryNode]:
    return [n for n in found.nodes if isinstance(n, EntryNode)]


def test_the_chain_is_walked_to_its_sources_each_entry_once(tmp_path: Path) -> None:
    """Nodes are in order of first visit, depth first; a shared entry is one node and is read once."""
    placed = lineage_plan(*EQUAL, ["x"])
    outcome, store = run_plan(placed, tmp_path)
    refs = {n: outcome.results[n][0] for n in "tjb"}
    read: list[EntryAddress] = []

    class Counted:
        def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - the store's
            return getattr(store, name)

        def read(self, ref: Any, *args: Any, **kw: Any) -> Any:  # noqa: ANN401 - a pydra entry reference
            assert kw["outputs"] == ()
            read.append(EntryAddress(checksum=ref.cdir, fingerprint=ref.fingerprint))
            return store.read(ref, *args, **kw)

    found = ancestry(partial(portable.read_context, Counted()), _stored(refs["b"]))
    both, title, source, joined = found.nodes
    assert isinstance(both, EntryNode) and isinstance(title, EntryNode) and isinstance(joined, EntryNode)
    assert [n.stored for n in (both, title, joined)] == [_stored(refs[n]) for n in "btj"] and found.complete
    assert source == SourceNode(placed.manifest.rows[0].inputs["name"])
    assert [(e.port, e.output, e.item, e.node) for e in both.inputs] == [
        ("left", "value", None, 1),
        ("right", "value", None, 3),
    ]
    assert [e.node for e in title.inputs] == [2] and [e.node for e in joined.inputs] == [1]
    assert len(read) == 3
    assert title.call.task == TITLE.name and (title.run, title.node) == (f"plan:{placed.hash}", "t")
    assert title.attempt and title.started <= title.ended <= both.ended


def test_a_reused_entry_names_the_run_that_made_it(tmp_path: Path) -> None:
    """The lineage of a result served from an earlier run names that run, not the one it was served in."""
    results = tmp_path / "store"
    first = lineage_plan(*EQUAL, ["x"])
    run_plan(first, tmp_path / "first", results)
    nodes, edges = EQUAL
    longer = lineage_plan([*nodes, task("z", TITLE)], [*edges, edge("b.value", "z.title")], ["x"])
    outcome, store = run_plan(longer, tmp_path / "again", results)
    top, *made = _entries(ancestry(partial(portable.read_context, store), _stored(outcome.results["z"][0])))
    assert top.run == f"plan:{longer.hash}" and {n.run for n in made} == {f"plan:{first.hash}"}


def test_an_absent_ends_at_its_cause_or_follows_the_entry_that_stored_it(tmp_path: Path) -> None:
    """An `Absent` a job stored leads to that job's entry; one no job stored is a leaf with its cause."""
    edges = [edge("input.name", "t.maybe", "map"), edge("t.value", "k.kept")]
    placed = lineage_plan([task("t", MAYBE), task("k", KEPT)], edges, ["content"])
    outcome, store = run_plan(placed, tmp_path / "stored")
    kept, given = _entries(ancestry(partial(portable.read_context, store), _stored(outcome.results["k"][0])))
    assert given.stored == _stored(outcome.results["t"][0]) and kept.inputs[0].output == "value"
    outcome, store = run_plan(route_plan(ONE_CASE, [("no", "no")]), tmp_path / "route")
    _, leaf = ancestry(partial(portable.read_context, store), _stored(outcome.results["q"][0])).nodes
    assert leaf == AbsentNode("content", "not-routed")


def test_dropped_positions_and_items_are_shown(tmp_path: Path) -> None:
    """A node lists the positions its port dropped, and an edge the item of a list output it read."""
    nodes, edges = [task("t", MAYBE), task("d", DROPPED)], [edge("input.name", "t.maybe", "map")]
    placed = lineage_plan(nodes, [*edges, edge("t.value", "d.items", "gather")], ["x", "content"])
    outcome, store = run_plan(placed, tmp_path / "drop")
    [top, *_] = _entries(ancestry(partial(portable.read_context, store), _stored(outcome.results["d"][0])))
    assert top.dropped == {"items": (1,)} and len(top.inputs) == 1
    nodes = [task("s", SPLIT), task("h", HEAR)]
    edges = [edge("input.name", "s.spans", "map"), edge("s.segments", "h.audio", "map")]
    outcome, store = run_plan(lineage_plan(nodes, edges, ["b,c"]), tmp_path / "items")
    tops = [_entries(ancestry(partial(portable.read_context, store), _stored(r)))[0] for r in outcome.results["h"]]
    assert [[(e.output, e.item) for e in t.inputs] for t in tops] == [[("segments", 0)], [("segments", 1)]]


def test_a_loops_rounds_are_each_a_node(tmp_path: Path) -> None:
    """The reader of a loop's result leads through every round's entry back to the start."""
    outcome, store = run_plan(loop_plan(looped(), ["0|u3"]), tmp_path)
    found = ancestry(partial(portable.read_context, store), _stored(outcome.results["k"][0]))
    assert [n.call.task for n in _entries(found)] == [TITLE.name, *["elements_test.step"] * 3]
    assert isinstance(found.nodes[-1], SourceNode)


# What a hop finds, over planted contexts: the walk is given what reads one.
_CONTEXT = {
    "env_lock": "1" * 64,
    "platform": "linux",
    "wheel_set": "2" * 64,
    "numerics": {"precision": "none"},
    "decoder": None,
    "driver": {},
    "host": "h",
    "protocol": "p",
    "model_source": None,
    "env_license": None,
}


_CALL: dict[str, object] = {
    "task": "t",
    "task_version": "1",
    "backend": "b",
    "backend_version": "1",
    "model": None,
    "params": {},
    "backend_params": {},
}
Held = dict[EntryAddress, Mapping[str, Any]]


@pytest.fixture
def held() -> Held:
    """The planted contexts, by address."""
    return {}


def _address(name: str) -> EntryAddress:
    return EntryAddress(checksum="python-" + name.zfill(64), fingerprint=name.zfill(64))


def _read(given: Stored) -> ValueRead:
    producer = Producer(entry=given.entry, outputs=given.outputs, lineage=given.lineage, port="value")
    return ValueRead(port="p", producer=producer, port_identity="content:" + "6" * 64, port_hasher="7" * 64)


def _plant(held: Held, name: str, reads: tuple[ReadRecord, ...], digest: str | None = None) -> Stored:
    """Hold an entry `name` with `reads` in `held`, of lineage `digest` or its own; return how a reader names it."""
    entry, outputs = _address(name), "output:" + name.zfill(64)
    lineage = digest or lineage_digest(entry, reads)
    section = {
        **dict.fromkeys(portable.REQUIRED, {}),
        "plan": "3" * 64,
        "node": name,
        "element": [],
        "attempt": "a1",
        "started": "2026-01-01T00:00:00+00:00",
        "ended": "2026-01-01T00:00:01+00:00",
        "output": outputs,
        portable.CALL: _CALL,
        portable.READS: READS_FORM.dump_python(reads, mode="json"),
        portable.LINEAGE: lineage,
    }
    held[entry] = {**_CONTEXT, portable.JOB: section}
    return Stored(entry, outputs, lineage)


def _walk(held: Held, result: Stored) -> Lineage:
    """Return the lineage of `result` over `held`; any other entry is not stored."""

    def read(entry: EntryAddress) -> Mapping[str, Any]:
        if entry not in held:
            raise FileNotFoundError(entry.checksum)
        return held[entry]

    return ancestry(read, result)


def test_an_entry_that_is_not_stored_ends_the_path(held: Held) -> None:
    """A producer absent from the store is a leaf naming its address, and the lineage is not complete."""
    gone = Stored(_address("a"), "output:" + "a" * 64, "a" * 64)
    found = _walk(held, _plant(held, "b", (_read(gone),)))
    assert found.nodes[1:] == (UnrecordedNode("not-in-store", gone.entry),) and not found.complete


@pytest.mark.parametrize("changed", ["outputs", "lineage", "forged"])
def test_an_entry_that_is_not_the_one_named_is_replaced(held: Held, changed: str) -> None:
    """An entry of another output identity or lineage, or whose digest is not its reads', ends the path as replaced."""
    named = _plant(held, "a", (), "e" * 64 if changed == "forged" else None)
    if changed != "forged":
        named = Stored(**{**vars(named), changed: {"outputs": "output:" + "f" * 64, "lineage": "f" * 64}[changed]})
    found = _walk(held, _plant(held, "b", (_read(named),)))
    assert found.nodes[1:] == (UnrecordedNode("replaced", named.entry),) and not found.complete


def test_a_cycle_of_addresses_ends_as_replaced(held: Held) -> None:
    """Entry `a` made again from `b`, which read the first `a`: the older `a` is replaced, and the walk ends."""
    first = _plant(held, "a", ())
    second = _plant(held, "b", (_read(first),))
    again = _plant(held, "a", (_read(second),))
    found = _walk(held, again)
    assert [n.stored for n in _entries(found)] == [again, second]
    assert found.nodes[2:] == (UnrecordedNode("replaced", first.entry),)


@pytest.mark.parametrize("error", [PermissionError("no"), ValueError("not JSON"), LookupError("no context")])
def test_a_context_that_cannot_be_read_is_an_error(error: Exception) -> None:
    """Any failure to read a stored context other than its absence is raised, never a leaf."""

    def read(*_: object) -> Mapping[str, Any]:
        raise error

    with pytest.raises(type(error), match=str(error)):
        ancestry(read, Stored(_address("a"), "output:" + "a" * 64, "a" * 64))


def test_an_absent_of_an_unnamed_producer_is_unrecorded(held: Held) -> None:
    """A read that says its producer was not named ends as `producer-unnamed`."""
    read = AbsentValueRead(
        port="p",
        cause_class="content",
        cause="unfitted",
        port_identity="content:" + "6" * 64,
        port_hasher="7" * 64,
        unnamed=True,
    )
    assert _walk(held, _plant(held, "b", (read,))).nodes[1:] == (UnrecordedNode("producer-unnamed", None),)


def test_a_chain_longer_than_the_stack_is_walked(held: Held) -> None:
    """A chain of more entries than Python's recursion limit is walked to its source."""
    entries = sys.getrecursionlimit() + 1
    last = _plant(held, "0", (InputRead(port="p", port_identity="content:" + "6" * 64),))
    for i in range(1, entries):
        last = _plant(held, format(i, "x"), (_read(last),))
    found = _walk(held, last)
    assert len(found.nodes) == entries + 1 and isinstance(found.nodes[-1], SourceNode)


def test_a_result_gives_its_lineage(tmp_path: Path) -> None:
    """`Result.lineage` of a call names the call, the run that made it and the value given to it."""
    given = TaskCall.model_validate({"task": TITLE.name, "inputs": {"title": "x"}})
    with served(tmp_path / "pool") as (session, _):
        made = call(given, profile=POOL_PROFILE, session=session)
        again = call(given, profile=POOL_PROFILE, session=session)
    top, source = made.lineage().nodes
    assert isinstance(top, EntryNode) and top.stored.entry == made.entry and top.call.task == TITLE.name
    assert isinstance(source, SourceNode) and top.inputs[0].node == 1
    assert again.reused is not None and again.lineage() == made.lineage()
