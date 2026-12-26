"""What an entry and an activity record of what a job read: `reads`, and the `lineage` digest over the whole chain."""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from content_keys_fixture import ran, run_dir
from elements_fixture import BOTH, DROPPED, HEAR, JOIN, KEPT, MAYBE, SPLIT, THRESHOLDED, TITLE, packaged_here
from routes_fixture import ONE_CASE, edge, route_plan, routed, task
from senselab_core.kernel import prov
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution import lineage, portable
from senselab_core.runtime.execution.executor import EntryAddress, Producer, ResultRef
from senselab_core.runtime.execution.lineage import READS_FORM
from senselab_core.runtime.execution.provenance_check import activity_key
from senselab_core.runtime.execution.records import add_plan_entity
from senselab_core.runtime.execution.run import bind_sources
from senselab_core.runtime.planner import Plan, plan
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.pools import POOL_PROFILE

pytestmark = pytest.mark.contract


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _plan(
    nodes: Sequence[dict[str, Any]],
    edges: Sequence[dict[str, Any]],
    names: Sequence[str],
    profile: DatasetProfile | None = None,
) -> Plan:
    document = {"inputs": {"name": "list[json]"}, "nodes": list(nodes), "edges": list(edges)}
    records = [Record(id=f"r{i}", inputs={"name": ValueInput(value=n)}) for i, n in enumerate(names)]
    return plan(
        Graph.model_validate(document),
        RecordSet(records),
        config=RunConfig(),
        dataset_profile=profile,
        execution=POOL_PROFILE,
    )


EQUAL = (
    [task("t", TITLE), task("j", JOIN), task("b", BOTH)],
    [
        edge("input.name", "t.title", "map"),
        {**edge("t.value", "j.values", "collect"), "position": 0},
        edge("t.value", "b.left"),
        edge("j.value", "b.right"),
    ],
)
"""`t` titles a record, `j` joins that one title, so `t` and `j` give equal bytes, and `b` reads both."""


def _run(placed: Plan, root: Path, results: Path | None = None) -> tuple[Any, Any]:
    outcome, store, _ = ran(placed, bind_sources(placed), root, results)
    assert outcome.done
    return outcome, store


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
    outcome, store = _run(_plan(*EQUAL, ["x"]), tmp_path)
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
    placed = _plan(*EQUAL, ["x"])
    outcome, store = _run(placed, tmp_path)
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
    outcome, store = _run(_plan(nodes, edges, ["b,c"]), tmp_path)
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
    outcome, store = _run(_plan(nodes, [edge("input.name", "t.maybe", "map"), *edges], ["content"]), tmp_path)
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
    outcome, store = _run(placed, tmp_path)
    [ref] = outcome.results["k"]
    [read] = _reads(store, ref)
    [given] = next(r for n, r in outcome.results.items() if n.endswith("/a"))
    assert isinstance(read, lineage.AbsentValueRead) and read.producer is not None
    assert read.producer.entry == given.entry


def test_an_absent_no_job_stored_names_no_entry(tmp_path: Path) -> None:
    """A not-routed `Absent` and one of a node absent at plan time are recorded with their cause and no producer."""
    outcome, store = _run(route_plan(ONE_CASE, [("no", "no")]), tmp_path / "route")
    [routed_read] = _reads(store, outcome.results["q"][0])
    nodes, edges = [task("t", THRESHOLDED), task("k", KEPT)], [edge("input.name", "t.level", "map")]
    unfitted = DatasetProfile(name="unfitted", fitted={"threshold": None})
    placed = _plan(nodes, [*edges, edge("t.value", "k.kept")], ["x"], unfitted)
    outcome, store = _run(placed, tmp_path / "plan")
    [plan_read] = _reads(store, outcome.results["k"][0])
    for read, cause in ((routed_read, "not-routed"), (plan_read, "unfitted")):
        assert isinstance(read, lineage.AbsentValueRead)
        assert (read.cause, read.producer, read.unnamed) == (cause, None, False)


def test_a_dropping_port_records_the_positions_dropped(tmp_path: Path) -> None:
    """A port that drops absent members records their positions in the list as it was gathered."""
    nodes, edges = [task("t", MAYBE), task("d", DROPPED)], [edge("input.name", "t.maybe", "map")]
    outcome, store = _run(_plan(nodes, [*edges, edge("t.value", "d.items", "gather")], ["x", "content", "z"]), tmp_path)
    [ref] = outcome.results["d"]
    first, last, dropped = _reads(store, ref)
    given = {r.job.element: r.entry for r in outcome.results["t"]}
    assert isinstance(first, lineage.ValueRead) and isinstance(last, lineage.ValueRead)
    assert (first.producer.entry, last.producer.entry) == (given[(0,)], given[(2,)])
    assert dropped == lineage.DroppedRead(port="items", positions=(1,))


def test_an_execution_and_a_reuse_carry_their_jobs_reads_and_the_entrys_lineage(tmp_path: Path) -> None:
    """Both activities carry `senselab:reads` and `senselab:lineage`; a reuse names the run that made the entry."""
    placed, results = _plan(*EQUAL, ["x"]), tmp_path / "store"
    first, store = _run(placed, tmp_path / "first", results)
    nodes, edges = EQUAL
    longer = _plan([*nodes, task("z", TITLE)], [*edges, edge("b.value", "z.title")], ["x"])
    _run(longer, tmp_path / "again", results)
    [both] = first.results["b"]
    made = [a for a in _activities(placed, tmp_path / "first") if activity_key(a) == both.key_digest]
    served = [a for a in _activities(longer, tmp_path / "again") if activity_key(a) == both.key_digest]
    assert len(made) == len(served) == 1 and "senselab:Reuse" in served[0].types()
    for activity in (*made, *served):
        assert _value(activity, "senselab:reads") == _section(store, both)[portable.READS]
        assert _value(activity, "senselab:lineage") == both.lineage
    assert _value(served[0], "senselab:storedRun") == f"plan:{placed.hash}"
    assert "senselab:storedRun" not in made[0].node()


def test_an_entry_without_reads_or_lineage_is_not_served() -> None:
    """`reads` and `lineage` are among the sections an entry must hold to be served."""
    whole: dict[str, object] = dict.fromkeys(portable.REQUIRED, {})
    assert not portable.unrecorded({portable.JOB: whole})
    for key in (portable.READS, portable.LINEAGE):
        assert portable.unrecorded({portable.JOB: {k: v for k, v in whole.items() if k != key}})
