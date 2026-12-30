"""An input that may be left out: in a call, a step, a list's split and a batch; its key, plan and record."""

from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from elements_fixture import BOTH, HEAR_ON, HEARD, JOIN, NOTED, REGISTRY, SPLIT, packaged_here
from runs_fixture import run_results, run_served
from senselab_core.kernel import prov
from senselab_core.kernel.declare import Registry
from senselab_core.kernel.graph import Edge, Graph, PipelineNode, TaskNode
from senselab_core.runtime.call import TaskCall, packaged
from senselab_core.runtime.datasets import RecordSet, from_mapping
from senselab_core.runtime.execution.ancestry import EntryNode
from senselab_core.runtime.execution.calls import call
from senselab_core.runtime.execution.results import Output
from senselab_core.runtime.manifests import RecordBinding
from senselab_core.runtime.planner import Plan, one_node_graph, plan
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing.pools import POOL_PROFILE, served

NOTES = {"r0": "x", "r2": "y"}
"""The records that give a note, of `r0`, `r1` and `r2`."""


@pytest.fixture(autouse=True)
def packaged_elements(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """The runtime reads the elements registry, its cache under `tmp_path`."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _without_notes() -> Registry:
    """The elements registry as it was before `NOTED` and `HEARD` had a note."""
    found = Registry()
    for spec in REGISTRY.tasks():
        inputs = {p: t for p, t in spec.inputs.items() if p not in spec.optional}
        found.add_task(spec.model_copy(update={"inputs": inputs, "optional": ()}))
        for backend in REGISTRY.backends(spec.name):
            found.add_backend(backend)
    return found


def _mapped(notes: dict[str, str], bind: dict[str, str] | None = None) -> Plan:
    """`NOTED` over three records of the values `v0`, `v1` and `v2`, with `notes` for some."""
    task = TaskCall.model_validate({"task": NOTED.name, "inputs": {}})
    rows = {f"r{i}": {"noted": f"v{i}"} | ({"note": n} if (n := notes.get(f"r{i}")) else {}) for i in range(3)}
    graph = one_node_graph(task, packaged().registry, every_port=True)
    return plan(graph, from_mapping(rows), bind=bind, execution=POOL_PROFILE)


@pytest.mark.contract
def test_records_with_and_without_the_input_run_together(tmp_path: Path) -> None:
    """Each record gives its value; one that leaves the note out is given None."""
    _, values, _ = run_served(_mapped(NOTES), tmp_path)
    assert values["call"] == {(0,): "v0/x", (1,): "v1/None", (2,): "v2/y"}


@pytest.mark.contract
def test_a_tool_that_gains_an_optional_input_keeps_its_stored_results(tmp_path: Path) -> None:
    """Results stored before the task had the input are served where it is left out, and there alone."""
    store = tmp_path / "store"
    with packaged_here(_without_notes()):
        run_served(_mapped({}), tmp_path / "before", store)
    _, values, events = run_served(_mapped(NOTES), tmp_path / "after", store)
    served = {e.job.element for e in events if e.job and e.kind == "cache_hit"}
    assert served == {(1,)} and values["call"][(0,)] == "v0/x"


@pytest.mark.contract
@pytest.mark.parametrize("note", ["x", None])
def test_a_step_split_over_a_list_reads_the_input_or_none(tmp_path: Path, note: str | None) -> None:
    """Every element of each record's list is run with the note given for all, or with None."""
    graph = Graph(
        inputs={"spans": "list[json]", "note": "json"},
        optional=("note",),
        nodes=(
            TaskNode(id="split", task=SPLIT.name, task_version="1"),
            TaskNode(id="hear", task=HEARD.name, task_version="1"),
        ),
        edges=(
            Edge(source="input.spans", target="split.spans", kind="map"),
            Edge(source="split.segments", target="hear.heard", kind="map"),
            Edge(source="input.note", target="hear.note"),
        ),
    )
    records = from_mapping({"r0": {"spans": "a,b"}, "r1": {"spans": "a,c"}})
    placed = plan(graph, records, inputs={} if note is None else {"note": note}, execution=POOL_PROFILE)
    _, values, _ = run_served(placed, tmp_path)
    notes = {element: str(value).split("/")[1] for element, value in values["hear"].items()}
    assert notes == dict.fromkeys([(0, 0), (0, 1), (1, 0), (1, 1)], str(note))


@pytest.mark.contract
def test_a_result_and_its_record_name_the_input_not_given(tmp_path: Path) -> None:
    """Each record's `Output` and each activity, made or served, names the inputs it was not given."""
    with served(tmp_path / "pool", store=tmp_path / "store") as (session, _):
        for _ in range(2):
            run = _mapped(NOTES).run(session, store=tmp_path / "store")
            assert run.wait(60).done
            gave = [held for _, held in run.results()]
            assert [held.not_given for held in gave if isinstance(held, Output)] == [(), ("note",), ()]
        recorded = [a.node() for a in ProvStore.read(run.run_dir).activities()]
    assert [prov.literal_value(n["senselab:notGiven"]) for n in recorded if "senselab:notGiven" in n] == [
        ["note"],
        ["note"],
    ]


@pytest.mark.contract
@pytest.mark.parametrize("given", [{}, {"note": None}])
def test_a_call_may_leave_the_input_out_or_give_none(tmp_path: Path, given: dict[str, None]) -> None:
    """A call without the input, or with None for it, is one call, whose result names it."""
    with served(tmp_path / "pool", store=tmp_path / "store") as (session, _):
        task = TaskCall.model_validate({"task": NOTED.name, "inputs": {"noted": "v", **given}})
        found = call(task, profile=POOL_PROFILE, session=session)
        other = call(
            task.model_copy(update={"inputs": {"noted": "v", "note": "x"}}), profile=POOL_PROFILE, session=session
        )
    assert (found.outputs, found.not_given) == ({"value": "v/None"}, ("note",))
    assert (other.outputs, other.not_given) == ({"value": "v/x"}, ()) and other.checksum != found.checksum


@pytest.mark.contract
def test_a_pipeline_step_without_the_input_is_given_none(tmp_path: Path) -> None:
    """An optional port of a nested pipeline may be left unbound, and its step is given None."""
    inner = Graph(
        inputs={"noted": "json", "note": "json"},
        optional=("note",),
        nodes=(TaskNode(id="say", task=NOTED.name, task_version="1"),),
        edges=(Edge(source="input.noted", target="say.noted"), Edge(source="input.note", target="say.note")),
        outputs={"value": "say.value"},
    )
    outer = Graph(
        inputs={"noted": "list[json]"},
        nodes=(PipelineNode(id="inner", kind="pipeline", graph=inner),),
        edges=(Edge(source="input.noted", target="inner.noted", kind="map"),),
        outputs={"value": "inner.value"},
    )
    results = run_results(plan(outer, from_mapping({"r0": {"noted": "v"}}), execution=POOL_PROFILE), tmp_path)
    assert results.outputs("value") == {"r0": "v/None"}


@pytest.mark.contract
def test_a_plan_counts_the_records_that_give_the_input(caplog: pytest.LogCaptureFixture) -> None:
    """A plan says for how many records an optional input is given and names those without it, before it runs."""
    line = "optional input 'note': given for 2 of 3 records; not for r1"
    placed = _mapped(NOTES)
    assert placed.not_given == {"note": ("r1",)}
    assert line in placed.explain().splitlines() and line in caplog.text


@pytest.mark.contract
def test_a_plan_over_no_records_counts_no_input() -> None:
    """The plan says that there are no records, and not that none of them gives the input."""
    graph = one_node_graph(TaskCall.model_validate({"task": NOTED.name, "inputs": {}}), packaged().registry)
    said = plan(graph, RecordSet([]), execution=POOL_PROFILE).explain()
    assert "records: none" in said and "optional input" not in said


@pytest.mark.contract
def test_an_input_of_the_records_is_not_left_out_unseen() -> None:
    """Records that give an input the graph reads once for all are refused, not planned without it."""
    graph = one_node_graph(TaskCall.model_validate({"task": NOTED.name, "inputs": {}}), packaged().registry)
    records = from_mapping({"r0": {"noted": "v", "note": "x"}})
    with pytest.raises(RecordBinding, match="note.*record 'r0' gives its own"):
        plan(graph, records, execution=POOL_PROFILE)


@pytest.mark.contract
def test_a_bind_to_an_input_no_record_has_is_refused() -> None:
    """A name given for an optional input that no record has is an error, not an input left out."""
    with pytest.raises(ValueError, match="'nota', which no record has"):
        _mapped(NOTES, {"note": "nota"})


def _noted(optional: tuple[str, ...]) -> Graph:
    """`NOTED` once per record, its note one of the record's inputs, declared as `optional` says."""
    return Graph(
        inputs={"noted": "list[json]", "note": "list[json]"},
        optional=optional,
        nodes=(TaskNode(id="say", task=NOTED.name, task_version="1"),),
        edges=tuple(Edge(source=f"input.{p}", target=f"say.{p}", kind="map") for p in ("noted", "note")),
        outputs={"value": "say.value"},
    )


@pytest.mark.contract
def test_a_required_input_a_record_lacks_is_refused_whatever_the_step_allows() -> None:
    """The graph declares the note required, so a record without it stops the plan, though `NOTED` may do without."""
    records = from_mapping({"r0": {"noted": "v", "note": "x"}, "r1": {"noted": "w"}})
    with pytest.raises(ValueError, match="no input 'note' in 1 of 2 records, first 'r1'"):
        plan(_noted(()), records, execution=POOL_PROFILE)


@pytest.mark.contract
def test_an_optional_input_no_record_gives_is_warned_of_beside_one_nothing_reads(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A misspelled name leaves the input out of every record; one warning names both names."""
    records = from_mapping({"r0": {"noted": "v", "nota": "x"}, "r1": {"noted": "w", "nota": "y"}})
    plan(_noted(("note",)), records, execution=POOL_PROFILE)
    said = [r.getMessage() for r in caplog.records if "nothing reads" in r.getMessage()]
    assert said == ["optional input 'note' was given by no record; the records hold 'nota', which nothing reads"]


@pytest.mark.contract
def test_an_optional_input_no_record_gives_is_not_warned_of_alone(caplog: pytest.LogCaptureFixture) -> None:
    """Records that hold only what is read may all leave the input out."""
    plan(_noted(("note",)), from_mapping({"r0": {"noted": "v"}}), execution=POOL_PROFILE)
    assert "was given by no record" not in caplog.text


@pytest.mark.contract
def test_each_item_of_a_step_reads_its_records_note_or_none(tmp_path: Path) -> None:
    """A step run per item beside an input that each record gives or leaves out, and reads one item on two ports."""
    graph = Graph(
        inputs={"spans": "list[json]", "note": "list[json]"},
        optional=("note",),
        nodes=(
            TaskNode(id="split", task=SPLIT.name, task_version="1"),
            TaskNode(id="hear", task=HEARD.name, task_version="1"),
            TaskNode(id="same", task=BOTH.name, task_version="1"),
        ),
        edges=(
            Edge(source="input.spans", target="split.spans", kind="map"),
            Edge(source="split.segments", target="hear.heard", kind="map"),
            Edge(source="input.note", target="hear.note", kind="map"),
            Edge(source="hear.value", target="same.left"),
            Edge(source="hear.value", target="same.right"),
        ),
    )
    records = from_mapping({"r0": {"spans": "a,b", "note": "x"}, "r1": {"spans": "a,c"}})
    placed = plan(graph, records, execution=POOL_PROFILE)
    _, values, _ = run_served(placed, tmp_path)
    notes = {element: str(value).split("/")[1] for element, value in values["hear"].items()}
    assert notes == {(0, 0): "x", (0, 1): "x", (1, 0): "None", (1, 1): "None"}
    assert all(values["same"][e] == f"{value}&{value}" for e, value in values["hear"].items())


@pytest.mark.contract
def test_the_lineage_of_an_item_read_twice_names_it_at_both_ports(tmp_path: Path) -> None:
    """A step reading one item of a list on two ports reads that item at each, and no other item."""
    graph = Graph(
        inputs={"spans": "list[json]"},
        nodes=(
            TaskNode(id="split", task=SPLIT.name, task_version="1"),
            TaskNode(id="hear", task=HEAR_ON.name, task_version="1"),
            TaskNode(id="join", task=JOIN.name, task_version="1"),
        ),
        edges=(
            Edge(source="input.spans", target="split.spans", kind="map"),
            Edge(source="split.segments", target="hear.audio", kind="map"),
            Edge(source="split.segments", target="hear.on", kind="map"),
            Edge(source="hear.value", target="join.values", kind="gather"),
        ),
        outputs={"all": "join.value"},
    )
    placed = plan(graph, from_mapping({"r0": {"spans": "a,b"}}), execution=POOL_PROFILE)
    found = run_results(placed, tmp_path).lineage("all", "r0")
    heard = [n for n in found.nodes if isinstance(n, EntryNode) and n.node == "hear"]
    read = sorted(sorted((e.port, e.item, cast(EntryNode, found.nodes[e.node]).node) for e in n.inputs) for n in heard)
    assert read == [[("audio", i, "split"), ("on", i, "split")] for i in (0, 1)]
