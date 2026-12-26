"""A list given to a `list[T]` input: bound member by member, keyed as the gather of its members, rebound from disk."""

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy
import pytest
import soundfile
from elements_fixture import FLAGS, JOIN, TITLE, packaged_here
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.identity import gather_identity
from senselab_core.kernel.results import Embedding
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import DECODER, open_audio
from senselab_core.runtime.call import NotAList, TaskCall, bind_input, bind_shared, packaged
from senselab_core.runtime.datasets import from_mapping
from senselab_core.runtime.execution.absence import AbsentNotAccepted
from senselab_core.runtime.execution.calls import call
from senselab_core.runtime.execution.job import Job, held_decoder, stale, used
from senselab_core.runtime.execution.outputs import held_form, held_value
from senselab_core.runtime.execution.results import Output
from senselab_core.runtime.execution.run import bind_sources, load_plan, prepare, start
from senselab_core.runtime.planner import one_node_graph, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import WIRE_INPUTS
from senselab_core.testing.pools import POOL_PROFILE, served

NAMES = ("x", "y")
TITLES = [f"t:{name}" for name in NAMES]
"""What `TITLE` gives of `NAMES`, which a pipeline gathers into `JOIN`."""


@pytest.fixture(autouse=True)
def packaged_elements(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """The runtime reads the elements registry, its cache under `tmp_path`."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _join(values: object) -> TaskCall:
    return TaskCall.model_validate({"task": JOIN.name, "inputs": {"values": values}})


def _embeddings(count: int = 2) -> list[Embedding]:
    return [Embedding(vector=numpy.arange(3, dtype=numpy.float32) + i, space="s") for i in range(count)]


@pytest.mark.contract
def test_a_direct_call_is_served_the_result_a_pipeline_gathered(tmp_path: Path) -> None:
    """The pipeline's gather over records and a direct call on what it gathered are one job, stored once."""
    graph = Graph(
        inputs={"title": "list[json]"},
        nodes=(TaskNode(id="t", task=TITLE.name, task_version="1"), TaskNode(id="j", task=JOIN.name, task_version="1")),
        edges=(
            Edge(source="input.title", target="t.title", kind="map"),
            Edge(source="t.value", target="j.values", kind="gather"),
        ),
        outputs={"value": "j.value"},
    )
    records = from_mapping({f"r{i}": {"title": name} for i, name in enumerate(NAMES)})
    with served(tmp_path / "pool") as (session, _):
        run = start(plan(graph, records, execution=POOL_PROFILE), session)
        run.wait()
        [key] = {e.key for e in run.events() if e.node == "j" and e.kind == "finished"}
        found = call(_join(TITLES), profile=POOL_PROFILE, session=session)
    assert found.checksum == key and found.reused is not None and found.outputs == {"value": "+".join(TITLES)}


@pytest.mark.contract
def test_a_list_per_record_runs_from_the_sources_a_run_directory_holds(tmp_path: Path) -> None:
    """A run of lists given as JSON is bound again from disk; each record's list is one job."""
    rows = {"p2": ["c"], "p1": ["a", "b"]}
    placed = plan(
        one_node_graph(_join([]), packaged().registry, every_port=True),
        from_mapping({p: {"values": v} for p, v in rows.items()}),
        execution=POOL_PROFILE,
    )
    prepare(placed, tmp_path / "run", tmp_path / "store", tmp_path / "pool")
    assert bind_sources(load_plan(tmp_path / "run")) == {
        gather_identity([input_identity(v) for v in held]): held for held in rows.values()
    }
    with served(tmp_path / "served") as (session, _):
        run = start(placed, session)
        run.wait()
        joined = [(r.id, o.outputs["value"]) for r, o in run.results() if isinstance(o, Output)]
    assert joined == [("p1", "a+b"), ("p2", "c")]


@pytest.mark.logic
def test_a_broadcast_list_given_as_json_keeps_its_identity() -> None:
    """A JSON list broadcast into a pipeline is one value, as before; a list of kernel values is bound by member."""
    forms = [{**wire_form(e), "vector": e.vector.tolist()} for e in _embeddings()]
    identity, held, _ = bind_shared("members", "list[Embedding]", forms)
    assert identity == input_identity(forms) and held is forms
    assert bind_shared("members", "list[Embedding]", _embeddings())[0] == gather_identity(
        [input_identity(e) for e in _embeddings()]
    )


@pytest.mark.logic
def test_a_plan_binds_its_broadcast_and_mapped_lists_again() -> None:
    """Rebinding a plan's sources gives each list, broadcast or one per record, JSON or in memory, as planned."""
    graph = Graph(
        inputs={"all": "list[json]", "each": "list[list[json]]"},
        nodes=(TaskNode(id="a", task=JOIN.name, task_version="1"), TaskNode(id="b", task=JOIN.name, task_version="1")),
        edges=(
            Edge(source="input.all", target="a.values"),
            Edge(source="input.each", target="b.values", kind="map"),
        ),
    )
    for shared in (["v", "w"], []):
        placed = plan(
            graph,
            from_mapping({"p": {"each": ["x", "y"]}, "q": {"each": _embeddings()}}),
            inputs={"all": shared},
            execution=ExecutionProfile.packaged(),
        )
        assert input_identity(shared) in bind_sources(placed)
        assert len(bind_sources(placed)) == len({i for r in placed.manifest.rows for i in r.inputs.values()})


@pytest.mark.logic
@pytest.mark.parametrize(
    ("given", "said"),
    [([], "an empty list"), (_embeddings(1)[0], "one Embedding"), ("a.wav", "one str"), ([1], "int at position 0")],
    ids=["empty", "one", "path", "type"],
)
def test_a_list_input_takes_a_list_of_its_type(given: object, said: str) -> None:
    """Anything but a list of at least one member of the type names the input, what it takes and what it got."""
    with pytest.raises(NotAList, match=f"input 'members' takes a list of Embedding, got {said}; give a list"):
        bind_input("members", "list[Embedding]", given)


@pytest.mark.logic
@pytest.mark.parametrize("port_type", ["list[Embedding]", "list[Timed]"])
def test_a_member_given_as_its_wire_form_is_its_kernel_value(port_type: str) -> None:
    """Members given as wire forms, of a protocol port and an `Absent` too, are bound as the values they hold."""
    absent = Absent(cause_class="content", cause="no-speech")
    forms = [*cast("list[dict[str, Any]]", WIRE_INPUTS[port_type]("a", "m")), wire_form(absent)]
    identity, held, _ = bind_input("m", port_type, forms)
    values = [from_wire_form(f) for f in forms]
    assert identity == bind_input("m", port_type, values)[0]
    assert [type(v) for v in cast("list[object]", held)] == [type(v) for v in values]


@pytest.mark.contract
def test_an_absent_member_is_accepted_or_refused_as_the_port_says(tmp_path: Path) -> None:
    """A port that accepts an `Absent` reads it in its place; any other port refuses the list before a job runs."""
    absent = Absent(cause_class="content", cause="no-speech")
    with served(tmp_path / "pool") as (session, _):
        flags = TaskCall.model_validate({"task": FLAGS.name, "inputs": {"flags": [True, absent]}})
        assert call(flags, profile=POOL_PROFILE, session=session).outputs == {"value": "True+absent:no-speech"}
        with pytest.raises(AbsentNotAccepted, match=f"{JOIN.name} input 'values' holds Absent"):
            call(_join(["a", absent]), profile=POOL_PROFILE, session=session)


@pytest.mark.logic
@pytest.mark.parametrize("value", [_embeddings(), [Absent(cause_class="content", cause="no-speech")], ["a", 1], "a"])
def test_a_held_input_reads_back_as_the_value(value: object) -> None:
    """A held list keeps each member's type; a JSON value is itself."""
    back = held_value(held_form(value))
    assert type(back) is type(value) and input_identity(back) == input_identity(value)
    if isinstance(back, list) and isinstance(value, list):
        assert [type(m) for m in back] == [type(m) for m in value]


@pytest.mark.logic
def test_a_job_checks_and_records_each_file_of_a_list(tmp_path: Path) -> None:
    """The files of a held list are read by their decoder, recorded one by one and refused when one has changed."""
    paths = [tmp_path / f"{i}.wav" for i in range(2)]
    for i, path in enumerate(paths):
        soundfile.write(path, numpy.full(80, i / 4, dtype=numpy.float32), 8000)
    held = [open_audio(p) for p in paths]
    identities = [input_identity(v) for v in held]
    job = cast(
        Job,
        SimpleNamespace(
            values={"clips": held}, upstream={}, call=SimpleNamespace(inputs={"clips": gather_identity(identities)})
        ),
    )
    assert held_decoder([held]) == DECODER and stale(job) is None
    assert used(job) == tuple(("clips", identity) for identity in identities)
    soundfile.write(paths[1], numpy.zeros(160, dtype=numpy.float32), 8000)
    fault: Any = stale(job)
    assert fault is not None and fault.type == "StaleSource"
