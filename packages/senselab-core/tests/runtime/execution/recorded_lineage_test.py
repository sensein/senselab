"""What an entry and an activity record of what a job read: `reads`, and the `lineage` digest over the whole chain."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from content_keys_fixture import run_dir
from elements_fixture import DROPPED, HEAR, JOIN, KEPT, MAYBE, SPLIT, THRESHOLDED, TITLE, packaged_here
from lineage_fixture import EQUAL, lineage_plan, run_plan
from routes_fixture import ONE_CASE, edge, route_plan, routed, task
from senselab_core.kernel import prov
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import lineage, portable, reads
from senselab_core.runtime.execution.executor import EntryAddress, Producer, ResultRef
from senselab_core.runtime.execution.lineage import READS_FORM
from senselab_core.runtime.execution.nodes import port_input
from senselab_core.runtime.execution.provenance_check import activity_key
from senselab_core.runtime.execution.records import add_plan_entity
from senselab_core.runtime.planner import Plan, plan
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.pools import POOL_PROFILE
from senselab_core.vendor.pydra.compose.select import select
from senselab_core.vendor.pydra.engine.absent import Absent as PydraAbsent

WarmPool = pytest.importorskip("senselab_core.vendor.pydra.workers.pool.pool").WarmPool
pytestmark = pytest.mark.contract


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _section(store: Any, ref: ResultRef) -> Mapping[str, Any]:  # noqa: ANN401 - a PortableStore
    assert ref.entry is not None
    found: Mapping[str, Any] = portable.read_context(store, ref.entry)[portable.JOB]
    return found


def _reads(store: Any, ref: ResultRef) -> tuple[lineage.ReadRecord, ...]:  # noqa: ANN401 - a PortableStore
    return READS_FORM.validate_python(_section(store, ref)[portable.READS])


def _activities(placed: Plan, root: Path) -> list[prov.Record]:
    provenance = ProvStore()
    add_plan_entity(provenance, placed.hash)
    provenance.write(run_dir(placed, root))
    return ProvStore.read(run_dir(placed, root)).activities()


def _value(activity: prov.Record, attribute: str) -> Any:  # noqa: ANN401 - a JSON literal
    return prov.literal_value(activity.node()[attribute])


def test_two_entries_of_equal_bytes_are_each_recorded_by_their_own_address(tmp_path: Path) -> None:
    """A job reading equal bytes from two producers names each one's entry, by input port, and its lineage."""
    placed = lineage_plan(*EQUAL, ["x"])
    outcome, store = run_plan(placed, tmp_path)
    [title], [joined], [both] = (outcome.results[n] for n in "tjb")
    left, right = _reads(store, both)
    assert isinstance(left, lineage.ValueRead) and isinstance(right, lineage.ValueRead)
    assert (left.port_identity, left.port_hasher) == (right.port_identity, right.port_hasher)
    assert title.output_identity == joined.output_identity and title.entry != joined.entry
    for read, port, given in ((left, "left", title), (right, "right", joined)):
        assert (read.port, read.producer.entry, read.producer.lineage) == (port, given.entry, given.lineage)
        assert (read.producer.outputs, read.producer.port, read.producer.item) == (given.output_identity, "value", None)


def test_the_lineage_digest_is_over_the_entrys_address_and_its_reads(tmp_path: Path) -> None:
    """Every entry's `lineage` digests its own address and reads; a graph input is read by its bound identity."""
    placed = lineage_plan(*EQUAL, ["x"])
    outcome, store = run_plan(placed, tmp_path)
    for [ref] in outcome.results.values():
        assert ref.lineage == _section(store, ref)[portable.LINEAGE]
        assert ref.lineage == lineage.lineage_digest(ref.entry, _reads(store, ref))
    [title] = outcome.results["t"]
    name = placed.manifest.rows[0].inputs["name"]
    assert _reads(store, title) == (lineage.InputRead(port="title", port_identity=name),)


def test_a_change_two_hops_up_changes_the_lineage(tmp_path: Path) -> None:
    """The digest of an entry whose own reads are equal in content differs when an entry further up differs."""
    entry = EntryAddress(checksum="python-" + "1" * 64, fingerprint="2" * 64)
    ups = [EntryAddress(checksum="python-" + c * 64, fingerprint="2" * 64) for c in "34"]
    middle = [lineage.lineage_digest(up, ()) for up in ups]
    read = lineage.ValueRead(
        port="p",
        producer=Producer(entry=entry, outputs="output:" + "5" * 64, lineage=middle[0], port="value"),
        port_identity="content:" + "6" * 64,
        port_hasher="7" * 64,
    )
    other = read.model_copy(update={"producer": read.producer.model_copy(update={"lineage": middle[1]})})
    assert lineage.lineage_digest(entry, (read,)) != lineage.lineage_digest(entry, (other,))


def test_a_gather_and_an_element_name_position_and_item(tmp_path: Path) -> None:
    """A gathered port has one read per element in position order; a mapped element's read names its item."""
    nodes = [task("s", SPLIT), task("h", HEAR), task("j", JOIN)]
    edges = [
        edge("input.name", "s.spans", "map"),
        edge("s.segments", "h.audio", "map"),
        edge("h.value", "j.values", "gather"),
    ]
    placed = lineage_plan(nodes, edges, ["b,c"])
    outcome, store = run_plan(placed, tmp_path)
    [split], heard, [joined] = (outcome.results[n] for n in "shj")
    for index, ref in enumerate(heard):
        [read] = _reads(store, ref)
        assert isinstance(read, lineage.ValueRead)
        assert (read.producer.entry, read.producer.port, read.producer.item) == (split.entry, "segments", index)
    gathered = [r.producer.entry for r in _reads(store, joined) if isinstance(r, lineage.ValueRead)]
    assert gathered == [r.entry for r in heard]


ACCEPTED = {
    "plain": ([task("t", MAYBE), task("k", KEPT)], [edge("t.value", "k.kept")], "k"),
    "pipeline": (
        [
            task("t", MAYBE),
            {
                "id": "p",
                "kind": "pipeline",
                "graph": {
                    "inputs": {"kept": "json"},
                    "nodes": [task("k", KEPT)],
                    "edges": [edge("input.kept", "k.kept")],
                    "outputs": {"value": "k.value"},
                },
            },
        ],
        [edge("t.value", "p.kept")],
        "p/k",
    ),
    "propagated": (
        [task("t", MAYBE), task("m", TITLE), task("k", KEPT)],
        [edge("t.value", "m.title"), edge("m.value", "k.kept")],
        "k",
    ),
}


@pytest.mark.parametrize("shape", sorted(ACCEPTED))
def test_an_accepted_absent_names_the_entry_that_stored_it(tmp_path: Path, shape: str) -> None:
    """An accepted `Absent` a job stored is recorded with that entry, also through a pipeline or a propagating job."""
    nodes, edges, reader = ACCEPTED[shape]
    placed = lineage_plan(nodes, [edge("input.name", "t.maybe", "map"), *edges], ["content"])
    outcome, store = run_plan(placed, tmp_path)
    [given], [ref] = outcome.results["t"], outcome.results[reader]
    [read] = _reads(store, ref)
    assert isinstance(read, lineage.AbsentValueRead) and not read.unnamed
    assert (read.port, read.cause_class, read.cause) == ("kept", "content", "no-speech")
    assert read.producer == Producer(
        entry=given.entry, outputs=given.output_identity, lineage=given.lineage, port="value"
    )
    assert "source" not in _section(store, ref)[portable.READS][0]


def test_an_accepted_absent_through_a_route_names_the_entry_that_stored_it(tmp_path: Path) -> None:
    """A route's merge has no entry: its reader's record names the branch's job."""
    branch = {
        "inputs": {"title": "json"},
        "nodes": [task("a", MAYBE)],
        "edges": [edge("input.title", "a.maybe")],
        "outputs": {"value": "a.value"},
    }
    document = routed([{"id": "yes", "when": "g.ok", "graph": branch}], None, ("k", KEPT, "kept"))
    records = [
        Record(
            id="r",
            inputs={k: ValueInput(value=v) for k, v in (("first", "yes"), ("second", "no"), ("title", "content"))},
        )
    ]
    placed = plan(Graph.model_validate(document), RecordSet(records), config=RunConfig(), execution=POOL_PROFILE)
    outcome, store = run_plan(placed, tmp_path)
    [ref] = outcome.results["k"]
    [read] = _reads(store, ref)
    [given] = next(r for n, r in outcome.results.items() if n.endswith("/a"))
    assert isinstance(read, lineage.AbsentValueRead) and read.producer is not None
    assert read.producer.entry == given.entry


def test_an_absent_no_job_stored_names_no_entry(tmp_path: Path) -> None:
    """A not-routed `Absent` and one of a node absent at plan time are recorded with their cause and no producer."""
    outcome, store = run_plan(route_plan(ONE_CASE, [("no", "no")]), tmp_path / "route")
    [routed_read] = _reads(store, outcome.results["q"][0])
    nodes, edges = [task("t", THRESHOLDED), task("k", KEPT)], [edge("input.name", "t.level", "map")]
    unfitted = DatasetProfile(name="unfitted", fitted={"threshold": None})
    placed = lineage_plan(nodes, [*edges, edge("t.value", "k.kept")], ["x"], unfitted)
    outcome, store = run_plan(placed, tmp_path / "plan")
    [plan_read] = _reads(store, outcome.results["k"][0])
    for read, cause in ((routed_read, "not-routed"), (plan_read, "unfitted")):
        assert isinstance(read, lineage.AbsentValueRead)
        assert (read.cause, read.producer, read.unnamed) == (cause, None, False)


CAUSES = {"content": "no-speech", "environment": "resource-unavailable"}


def _dropped(store: Any, ref: ResultRef) -> list[lineage.DroppedRead]:  # noqa: ANN401 - a PortableStore
    return [r for r in _reads(store, ref) if isinstance(r, lineage.DroppedRead)]


def _output(ref: ResultRef, port: str = "value", item: int | None = None) -> Producer:
    """Return the output `port` of `ref`, as its readers name it."""
    assert ref.entry is not None and ref.output_identity is not None and ref.lineage is not None
    return Producer(entry=ref.entry, outputs=ref.output_identity, lineage=ref.lineage, port=port, item=item)


@pytest.mark.parametrize("names", [["content", "environment"], ["x", "content", "environment", "z", "content"]])
def test_a_dropped_member_is_recorded_with_its_position_cause_and_producer(tmp_path: Path, names: list[str]) -> None:
    """Each member a port dropped names its position in the list, its cause and the entry that stored it."""
    nodes, edges = [task("t", MAYBE), task("d", DROPPED)], [edge("input.name", "t.maybe", "map")]
    placed = lineage_plan(nodes, [*edges, edge("t.value", "d.items", "gather")], names)
    outcome, store = run_plan(placed, tmp_path)
    [ref] = outcome.results["d"]
    given = {r.job.element[0]: _output(r) for r in outcome.results["t"]}
    found = _reads(store, ref)
    kept = [r.producer for r in found if isinstance(r, lineage.ValueRead)]
    assert kept == [given[i] for i, n in enumerate(names) if n not in CAUSES]
    assert list(found[len(kept) :]) == [
        lineage.DroppedRead(port="items", position=i, cause_class=n, cause=CAUSES[n], producer=given[i])
        for i, n in enumerate(names)
        if n in CAUSES
    ]


def _collected(*sources: str) -> list[dict[str, Any]]:
    return [{**edge(s, "d.items", "collect"), "position": i} for i, s in enumerate(sources)]


def test_a_dropped_member_read_through_another_job_names_its_producer(tmp_path: Path) -> None:
    """A collected member and one through a job that propagated it both name the entry that stored the absence."""
    nodes = [task("t", MAYBE), task("m", TITLE), task("d", DROPPED)]
    edges = [edge("input.name", "t.maybe", "map"), edge("t.value", "m.title"), *_collected("t.value", "m.value")]
    outcome, store = run_plan(lineage_plan(nodes, edges, ["content"]), tmp_path / "collect")
    [given], [ref] = outcome.results["t"], outcome.results["d"]
    found = [(r.position, r.cause, r.producer) for r in _dropped(store, ref)]
    assert found == [(0, "no-speech", _output(given)), (1, "no-speech", _output(given))]


def test_an_input_keeps_its_place_in_the_lineage_after_a_dropped_member(tmp_path: Path) -> None:
    """The place of an input counts the member before it that the step dropped as absent."""
    nodes = [task("t", MAYBE), task("d", DROPPED)]
    edges = [
        edge("input.name", "t.maybe", "map"),
        edge("t.value", "d.items", "collect") | {"position": 0},
        edge("input.name", "d.items", "map") | {"position": 1},
    ]
    outcome, store = run_plan(lineage_plan(nodes, edges, ["content"]), tmp_path)
    found = _reads(store, outcome.results["d"][0])
    assert [(r.kind, r.position) for r in found if not isinstance(r, lineage.ValueRead)] == [
        ("input", 1),
        ("dropped", 0),
    ]


def test_a_dropped_member_no_job_stored_has_a_cause_and_no_producer(tmp_path: Path) -> None:
    """A member of a node absent when the plan was made is dropped with its cause; it is not `unnamed`."""
    nodes = [task("t", THRESHOLDED), task("u", TITLE), task("d", DROPPED)]
    edges = [edge("input.name", "t.level", "map"), edge("input.name", "u.title", "map")]
    unfitted = DatasetProfile(name="unfitted", fitted={"threshold": None})
    placed = lineage_plan(nodes, [*edges, *_collected("t.value", "u.value")], ["x"], unfitted)
    outcome, store = run_plan(placed, tmp_path)
    [read] = _dropped(store, outcome.results["d"][0])
    assert (read.position, read.cause, read.producer, read.unnamed) == (0, "unfitted", None, False)


def test_a_list_that_was_one_absence_is_recorded_as_dropped_whole(tmp_path: Path) -> None:
    """The items of a list that is absent are one dropped member with no position, of what made the list absent."""
    nodes = [task("t", MAYBE), task("s", SPLIT), task("h", HEAR), task("d", DROPPED)]
    edges = [
        edge("input.name", "t.maybe", "map"),
        edge("t.value", "s.spans"),
        edge("s.segments", "h.audio", "map"),
        edge("h.value", "d.items", "gather"),
    ]
    outcome, store = run_plan(lineage_plan(nodes, edges, ["content"]), tmp_path)
    [given], [ref] = outcome.results["t"], outcome.results["d"]
    [found] = _dropped(store, ref)
    assert (found.position, found.producer, found.unnamed) == (None, _output(given), False)


@pytest.mark.parametrize("found", [[], ["content:other"]], ids=["nothing", "another-cause"])
def test_a_dropped_member_that_is_not_found_upstream_is_unnamed(found: list[str]) -> None:
    """When what the job's edges hold is not what was dropped, the member says its producer is not known."""
    absent = PydraAbsent(cause="".join(found), source="t[0].value")
    merge = SimpleNamespace(
        task=select(1)(when_0=False, value_0=None),
        result=lambda: SimpleNamespace(get_output_field=lambda _: absent),
        _propagated_absent=None,
    )
    items = port_input("items")
    lazy = SimpleNamespace(_node=SimpleNamespace(name="r"), _field="out")
    node = SimpleNamespace(
        is_partial=False,
        node=SimpleNamespace(entries={}),
        _lazy_reads=lambda _: [(items, lazy, 0) for _ in found],
        _read_indices=lambda at: at,
        _read_elements=lambda at: [at],
        job=lambda _: merge,
    )
    job: Any = SimpleNamespace(name="d", state_index=None, _accepted_absent=[(items, 1, "content:unfitted")])
    frame = SimpleNamespace(graph=SimpleNamespace(node=lambda _: node), job=None, loop=None)
    graph: Any = SimpleNamespace(_frame_of=SimpleNamespace(get=lambda _: frame), _child=[])
    [read] = reads.dropped_reads(DROPPED, graph, job, {})
    assert (read.position, read.cause, read.producer, read.unnamed) == (1, "unfitted", None, True)


def test_an_execution_and_a_reuse_carry_their_jobs_reads_and_the_entrys_lineage(tmp_path: Path) -> None:
    """Both activities carry `senselab:reads` and `senselab:lineage`; a reuse names the run that made the entry."""
    placed, results = lineage_plan(*EQUAL, ["x"]), tmp_path / "store"
    first, store = run_plan(placed, tmp_path / "first", results)
    nodes, edges = EQUAL
    longer = lineage_plan([*nodes, task("z", TITLE)], [*edges, edge("b.value", "z.title")], ["x"])
    run_plan(longer, tmp_path / "again", results)
    [both] = first.results["b"]
    made = [a for a in _activities(placed, tmp_path / "first") if activity_key(a) == both.key_digest]
    served = [a for a in _activities(longer, tmp_path / "again") if activity_key(a) == both.key_digest]
    assert len(made) == len(served) == 1 and "senselab:Reuse" in served[0].types()
    for activity in (*made, *served):
        assert _value(activity, "senselab:reads") == _section(store, both)[portable.READS]
        assert _value(activity, "senselab:lineage") == both.lineage
    assert _value(served[0], "senselab:storedRun") == f"plan:{placed.hash}"
    assert "senselab:storedRun" not in made[0].node()


TWINS = (
    ([task("u", TITLE)], [edge("input.name", "u.title", "map")], ["x", "x"]),
    (
        [task("s", SPLIT), task("h", HEAR), task("u", TITLE)],
        [edge("input.name", "s.spans", "map"), edge("s.segments", "h.audio", "map"), edge("h.value", "u.title")],
        ["a,a"],
    ),
)
"""Graphs whose two `u` jobs have one key: they read one input, or two jobs' equal values."""


@pytest.mark.parametrize(("nodes", "edges", "names"), TWINS, ids=["one-input", "two-producers"])
def test_a_twin_is_served_the_entry_the_first_job_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nodes: list[Any], edges: list[Any], names: list[str]
) -> None:
    """A second job of one key is served the first's entry without being sent, whichever job gave what it read."""
    sent: list[str] = []
    submit = WarmPool.submit

    def counted(pool: Any, jobs: Any) -> Any:  # noqa: ANN401 - pydra's
        sent.extend(job.name for job in jobs)
        return submit(pool, jobs)

    monkeypatch.setattr(WarmPool, "submit", counted)
    outcome, _ = run_plan(lineage_plan(nodes, edges, names), tmp_path)
    first, second = outcome.results["u"]
    assert first.key_digest == second.key_digest and second.entry == first.entry
    assert sent.count("u") == 1


def test_a_context_is_of_an_entry_only_with_its_outputs_and_its_lineage(tmp_path: Path) -> None:
    """An entry of equal outputs made from another history is not the one named."""
    outcome, store = run_plan(lineage_plan([task("u", TITLE)], [edge("input.name", "u.title", "map")], ["x"]), tmp_path)
    [ref] = outcome.results["u"]
    context, other = portable.read_context(store, ref.entry), "0" * 64
    assert portable.records(context, ref.output_identity, ref.lineage)
    assert not portable.records(context, ref.output_identity, other)
    assert not portable.records(context, f"output:{other}", ref.lineage)


def test_what_a_job_reads_is_recorded_in_port_order() -> None:
    """`read_records` orders the ports by name, each followed by what it dropped, whatever order the inputs have."""
    identity = "content:" + "6" * 64
    call = SimpleNamespace(inputs={"b": identity, "a": identity})
    job: Any = SimpleNamespace(call=call, upstream={}, origins={}, values={"a": "x", "b": "x"})
    dropped = [lineage.DroppedRead(port="a", position=0, cause_class="content", cause="unfitted")]
    given = {p: lineage.InputRead(port=p, port_identity=identity) for p in "ab"}
    assert lineage.read_records(job, dropped, RunConfig().identity_policy) == (given["a"], *dropped, given["b"])


def test_the_entities_an_activity_used_are_what_it_read() -> None:
    """An output read, or the one that stored an absence, accepted or dropped, is used; a dropped cause alone is not."""
    entry = EntryAddress(checksum="python-" + "1" * 64, fingerprint="2" * 64)
    producer = Producer(entry=entry, outputs="output:" + "3" * 64, lineage="4" * 64, port="value")
    drop = lineage.DroppedRead(port="p", position=0, cause_class="content", cause="unfitted")
    stored = drop.model_copy(update={"producer": producer})
    given = lineage.InputRead(port="q", port_identity="content:" + "6" * 64)
    assert list(lineage.used((drop, stored, given))) == [("p", producer.outputs), ("q", given.port_identity)]


def test_an_entry_without_reads_or_lineage_is_not_served() -> None:
    """`reads` and `lineage` are among the sections an entry must hold to be served."""
    whole: dict[str, object] = dict.fromkeys(portable.REQUIRED, {})
    assert not portable.unrecorded({portable.JOB: whole})
    for key in (portable.READS, portable.LINEAGE):
        assert portable.unrecorded({portable.JOB: {k: v for k, v in whole.items() if k != key}})
