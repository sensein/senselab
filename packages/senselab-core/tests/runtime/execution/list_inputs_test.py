"""A list given to a `list[T]` input: bound member by member, keyed as the gather of its members, rebound from disk."""

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy
import pytest
import soundfile
from elements_fixture import FLAGS, HEAR, JOIN, KEPT, MAYBE, NESTED, TITLE, packaged_here
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.identity import gather_identity
from senselab_core.kernel.results import Embedding
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.audio_io import DECODER, open_audio
from senselab_core.runtime.call import InputMismatch, RunConfig, TaskCall, bind_input, bind_shared, packaged
from senselab_core.runtime.datasets import from_mapping, sourced_manifest
from senselab_core.runtime.execution.calls import call
from senselab_core.runtime.execution.job import Job, held_decoder, stale
from senselab_core.runtime.execution.lineage import read_records, used
from senselab_core.runtime.execution.outputs import held_form, held_value
from senselab_core.runtime.execution.results import Output
from senselab_core.runtime.execution.run import bind_sources, load_plan, prepare, start
from senselab_core.runtime.planner import one_node_graph, plan
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.pools import POOL_PROFILE, served
from senselab_core.testing.wire_inputs import WIRE_INPUTS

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
    [
        ([], "an empty list"),
        (_embeddings(1)[0], "one Embedding"),
        ("a.wav", "one str"),
        ({1, 2}, "one set"),
        ([_embeddings(2), _embeddings(1)], "a list at position 0, and takes one level of list"),
    ],
    ids=["empty", "one", "path", "set", "nested"],
)
def test_a_list_input_takes_a_list_of_its_type(given: object, said: str) -> None:
    """Anything but a list of at least one member of the type names the input, what it takes and what it got."""
    with pytest.raises(InputMismatch, match=f"input 'members' takes a list of Embedding, got {said}; give a list"):
        bind_input("members", "list[Embedding]", given)


@pytest.mark.logic
def test_a_port_of_a_protocol_names_the_types_it_takes() -> None:
    """A caller has an `Embedding` or `EmbeddingRows` to give, and nothing of the protocol's own name."""
    taken = "Embedding, EmbeddingRows or ReducedEmbeddings"
    with pytest.raises(InputMismatch, match=f"takes a value of type {taken}, got int"):
        bind_input("members", "list[Embedded]", [1])
    with pytest.raises(InputMismatch, match=f"takes a list of {taken}, got one int"):
        bind_input("members", "list[Embedded]", 1)


@pytest.mark.logic
@pytest.mark.parametrize(
    ("given", "said"),
    [
        (1, "takes a value of type Embedding, got int"),
        ("a.wav", "is a Embedding, which is not read from a path; pass the value"),
        ({"vector": [1.0]}, "is not a wire form of type Embedding: space: Field required"),
    ],
    ids=["type", "path", "malformed"],
)
def test_a_value_that_is_not_what_its_port_takes_is_named_by_record_and_port(given: object, said: str) -> None:
    """A record's one value, or a list's member at its position, is refused by record, port and what the port takes."""
    good = _embeddings(1)
    for port, kind, first, value, named in (
        ("e", "Embedding", good[0], given, "e"),
        ("es", "list[Embedding]", good, [given], "es[0]"),
    ):
        with pytest.raises(InputMismatch) as refused:
            sourced_manifest(from_mapping({"p01": {port: first}, "p02": {port: value}}), {port: kind})
        assert str(refused.value) == f"record 'p02': input {named!r} {said}"


@pytest.mark.logic
def test_a_list_of_lists_is_bound_list_by_list() -> None:
    """Each inner list is a member of its own: how values are divided among lists is part of the identity."""
    a, b, c = "abc"
    kind = "list[list[json]]"
    assert bind_input("lists", kind, [[a, b], [c]])[1] == [[a, b], [c]]
    divided = [[[a, b], [c]], [[a], [b, c]], [[a, b, c]]]
    assert len({bind_input("lists", kind, lists)[0] for lists in divided}) == len(divided)
    with pytest.raises(ValueError, match="'lists' is a list\\[list\\[json\\]\\]; a call or .map gives one level"):
        call(TaskCall.model_validate({"task": NESTED.name, "inputs": {"lists": [[a, b], [c]]}}), profile=POOL_PROFILE)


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
        said = (
            "'values' got an absent value at position 1 \\(content: no-speech\\), which it does not take; leave it out"
        )
        with pytest.raises(InputMismatch, match=f"task '{JOIN.name}': input {said}"):
            call(_join(["a", absent]), profile=POOL_PROFILE, session=session)
        graph = one_node_graph(_join([]), packaged().registry, every_port=True)
        rows = from_mapping({"p01": {"values": ["a"]}, "p02": {"values": ["a", wire_form(absent)]}})
        with pytest.raises(InputMismatch, match=f"record 'p02': input {said}"):
            plan(graph, rows, execution=POOL_PROFILE)
    kept = TaskCall.model_validate({"task": KEPT.name, "inputs": {"kept": 0}})
    plan(
        one_node_graph(kept.model_copy(update={"inputs": {}}), packaged().registry, every_port=True),
        from_mapping({"p01": {"kept": absent}}),
        execution=POOL_PROFILE,
    )
    heard = TaskCall.model_validate({"task": HEAR.name, "inputs": {"audio": 0}})
    with pytest.raises(InputMismatch, match="record 'p01': input 'audio' got an absent value .*; leave its record out"):
        plan(
            one_node_graph(heard.model_copy(update={"inputs": {}}), packaged().registry, every_port=True),
            from_mapping({"p01": {"audio": absent}}),
            execution=POOL_PROFILE,
        )


@pytest.mark.contract
def test_an_accepted_absent_value_is_keyed_as_the_one_a_pipeline_gives(tmp_path: Path) -> None:
    """An `Absent` given directly, whatever its source, has the key of one an upstream node gave."""
    graph = Graph(
        inputs={"maybe": "list[json]"},
        nodes=(TaskNode(id="m", task=MAYBE.name, task_version="1"), TaskNode(id="k", task=KEPT.name, task_version="1")),
        edges=(
            Edge(source="input.maybe", target="m.maybe", kind="map"),
            Edge(source="m.value", target="k.kept"),
        ),
        outputs={"value": "k.value"},
    )
    with served(tmp_path / "pool") as (session, _):
        run = start(plan(graph, from_mapping({"r": {"maybe": "content"}}), execution=POOL_PROFILE), session)
        run.wait()
        [key] = {e.key for e in run.events() if e.node == "k" and e.kind == "finished"}
        for source in (None, "m(0)"):
            absent = Absent(cause_class="content", cause="no-speech", source=source)
            kept = TaskCall.model_validate({"task": KEPT.name, "inputs": {"kept": absent}})
            found = call(kept, profile=POOL_PROFILE, session=session)
            assert found.checksum == key and found.reused is not None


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
            values={"clips": held},
            upstream={},
            members={},
            origins={},
            call=SimpleNamespace(inputs={"clips": gather_identity(identities)}),
        ),
    )
    assert held_decoder([held]) == DECODER and stale(job) is None
    assert tuple(used(read_records(job, (), RunConfig().identity_policy))) == tuple(
        ("clips", identity) for identity in identities
    )
    soundfile.write(paths[1], numpy.zeros(160, dtype=numpy.float32), 8000)
    member = cast(Job, SimpleNamespace(values={}, members=dict(zip(identities, held, strict=True))))
    for reads in (job, member):
        fault: Any = stale(reads)
        assert fault is not None and fault.type == "StaleSource"
