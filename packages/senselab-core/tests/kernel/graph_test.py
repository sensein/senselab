"""The graph document: its checks against a registry, its order, its JSON round trip, digest and published schema."""

import importlib.util
import json
import sys
import types
import typing
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from pydantic import ValidationError
from senselab_core.kernel.declare import Registry, TaskParams, TaskSpec, kernel_types, task
from senselab_core.kernel.graph import (
    LOOP_OUTPUTS,
    Edge,
    Graph,
    GraphFormatRetired,
    LeafEdge,
    LoopStop,
    UnknownGraphKind,
    branches,
    collected,
    grouping_issues,
    mapped_nodes,
    node_splits,
    order,
    validate,
    walk,
)
from senselab_core.kernel.graph_form import canonical, graph_digest, graph_schema, read_graph
from senselab_core.kernel.identity import gather_identity
from senselab_core.kernel.leaves import hoisted_nodes, leaf_graph
from senselab_core.kernel.rounds import at_round, edges_into, round_of
from senselab_core.kernel.signals import Audio

ROOT = Path(__file__).resolve().parents[4]
_spec = importlib.util.spec_from_file_location("generate_graph_schema", ROOT / "scripts" / "generate_graph_schema.py")
assert _spec and _spec.loader
generator = importlib.util.module_from_spec(_spec)
sys.modules["generate_graph_schema"] = generator
_spec.loader.exec_module(generator)


def _registry() -> Registry:
    registry = Registry()
    for name, inputs, outputs in (
        ("speech.diarize", {"audio": "Audio"}, {"segments": "Intervals"}),
        ("speech.embed", {"audio": "Audio"}, {"embedding": "Embedding"}),
        ("speech.pool", {"embeddings": "list[Embedding]"}, {"embedding": "Embedding"}),
        ("speech.pool_lists", {"lists": "list[list[Embedding]]"}, {"embedding": "Embedding"}),
        ("signal.describe", {"series": "RegularSeries"}, {"note": "Annotation"}),
        ("speech.fit_space", {"first": "Audio", "second": "Audio"}, {"events": "Events"}),
        ("speech.score", {"audio": "Audio", "pool": "list[Embedding]"}, {"note": "Annotation"}),
        ("speech.chunk", {"audio": "Audio"}, {"clips": "list[Audio]"}),
        ("speech.has_speech", {"audio": "Audio"}, {"ok": "bool"}),
        ("speech.converged", {"embedding": "Embedding"}, {"done": "bool"}),
        ("speech.refine", {"embedding": "Embedding", "audio": "Audio"}, {"embedding": "Embedding"}),
        ("speech.to_text", {"audio": "Audio"}, {"note": "Annotation"}),
        ("signal.plain_resample", {"series": "RegularSeries"}, {"series": "RegularSeries"}),
    ):
        registry.add_task(
            TaskSpec(name=name, version="1", kind="transform", inputs=inputs, outputs=outputs, params=TaskParams)
        )
    for name, inputs, outputs, like in (
        ("signal.resample", {"series": "RegularSeries"}, {"series": "RegularSeries"}, {"series": "series"}),
        (
            "signal.crop",
            {"series": "RegularSeries", "spans": "Intervals"},
            {"clips": "list[RegularSeries]"},
            {"clips": "series"},
        ),
    ):
        registry.add_task(
            TaskSpec(
                name=name, version="1", kind="transform", inputs=inputs, outputs=outputs, params=TaskParams, like=like
            )
        )
    return registry


def _node(node_id: str, task: str, version: str = "1") -> dict[str, Any]:
    return {"id": node_id, "task": task, "task_version": version}


def _graph(
    inputs: dict[str, str], nodes: list[dict[str, Any]], edges: list[tuple[str, str, str]], **more: object
) -> Graph:
    return Graph.model_validate(
        {
            **more,
            "inputs": inputs,
            "nodes": nodes,
            "edges": [{"source": s, "target": t, "kind": k} for s, t, k in edges],
        }
    )


def _collect(source: str, target: str, position: int) -> dict[str, Any]:
    return {"source": source, "target": target, "kind": "collect", "position": position}


def _codes(graph: Graph) -> list[tuple[str, str | None, str | None]]:
    return [(i.code, i.node, i.port) for i in validate(graph, _registry())]


@pytest.mark.logic
def test_list_into_item_port_without_map_is_unmapped_list() -> None:
    """A `list[Audio]` wired plainly into an `Audio` port is `unmapped_list`; the same edge as `map` is valid."""
    plain = _graph({"clips": "list[Audio]"}, [_node("e", "speech.embed")], [("input.clips", "e.audio", "plain")])
    assert _codes(plain) == [("unmapped_list", "e", "audio")]
    mapped = _graph({"clips": "list[Audio]"}, [_node("e", "speech.embed")], [("input.clips", "e.audio", "map")])
    assert _codes(mapped) == []


@pytest.mark.logic
def test_map_then_gather_is_valid_and_gather_needs_a_map() -> None:
    """A mapped node's output gathers into a `list[T]` port; a gather from an unmapped node is refused."""
    nodes = [_node("e", "speech.embed"), _node("p", "speech.pool")]
    gathered = _graph(
        {"clips": "list[Audio]"}, nodes, [("input.clips", "e.audio", "map"), ("e.embedding", "p.embeddings", "gather")]
    )
    assert _codes(gathered) == []
    unmapped = _graph(
        {"clip": "Audio"}, nodes, [("input.clip", "e.audio", "plain"), ("e.embedding", "p.embeddings", "gather")]
    )
    assert _codes(unmapped) == [("gather_without_map", "p", "embeddings")]
    not_a_list = _graph({"clip": "Audio"}, [_node("e", "speech.embed")], [("input.clip", "e.audio", "map")])
    assert _codes(not_a_list) == [("type_mismatch", "e", "audio")]


@pytest.mark.logic
def test_a_gather_into_a_mapped_node_is_gather_into_split() -> None:
    """A gather into a node still split over what it gathers is `gather_into_split`; into an unsplit node, valid."""
    edges = [("input.clips", "e.audio", "map"), ("e.embedding", "s.pool", "gather")]
    nested = _graph(
        {"clips": "list[Audio]"},
        [_node("e", "speech.embed"), _node("s", "speech.score")],
        [*edges, ("input.clips", "s.audio", "map")],
    )
    assert _codes(nested) == [("gather_into_split", "s", "pool")]
    through_plain = _graph(
        {"clips": "list[Audio]"},
        [_node("e", "speech.embed"), _node("d", "speech.diarize"), _node("s", "speech.score")],
        [*edges, ("input.clips", "d.audio", "map"), ("d.segments", "s.audio", "plain")],
    )
    assert ("gather_into_split", "s", "pool") in _codes(through_plain)
    once = _graph(
        {"clips": "list[Audio]", "clip": "Audio"},
        [_node("e", "speech.embed"), _node("s", "speech.score")],
        [*edges, ("input.clip", "s.audio", "plain")],
    )
    assert _codes(once) == []


@pytest.mark.logic
def test_map_over_list_output_validates() -> None:
    """A map over a node's list output is a split over it, whether that node runs once or once per record."""
    nodes = [_node("c", "speech.chunk"), _node("e", "speech.embed"), _node("p", "speech.pool")]
    once = _graph({"clip": "Audio"}, nodes[:2], [("input.clip", "c.audio", "plain"), ("c.clips", "e.audio", "map")])
    assert _codes(once) == []
    per_record = _graph(
        {"clips": "list[Audio]"},
        nodes,
        [("input.clips", "c.audio", "map"), ("c.clips", "e.audio", "map"), ("e.embedding", "p.embeddings", "gather")],
    )
    assert _codes(per_record) == []
    two_sources = _graph(
        {"clip": "Audio"},
        [_node("c", "speech.chunk"), _node("d", "speech.chunk"), _node("s", "speech.fit_space")],
        [
            ("input.clip", "c.audio", "plain"),
            ("input.clip", "d.audio", "plain"),
            ("c.clips", "s.first", "map"),
            ("d.clips", "s.second", "map"),
        ],
    )
    assert _codes(two_sources) == [("nested_fan_out", "s", "second")]


@pytest.mark.logic
def test_ports_types_tasks_and_bindings_are_checked() -> None:
    """Unknown tasks, versions and ports, a mismatched type and an unbound input are each reported once."""
    graph = Graph.model_validate(
        {
            "inputs": {"clip": "Audio"},
            "nodes": [_node("a", "speech.missing"), _node("d", "speech.diarize", "2"), _node("e", "speech.embed")],
            "edges": [
                {"source": "input.clip", "target": "d.audio"},
                {"source": "d.segments", "target": "e.audio"},
                {"source": "input.other", "target": "a.x"},
            ],
            "outputs": {"spk": "d.speakers", "seg": "d.segments"},
        }
    )
    assert _codes(graph) == [
        ("unknown_task", "a", None),
        ("version_mismatch", "d", None),
        ("type_mismatch", "e", "audio"),
        ("unknown_port", None, "other"),
        ("unknown_port", "d", "speakers"),
    ]
    unbound = _graph({}, [_node("e", "speech.embed")], [])
    assert _codes(unbound) == [("unbound_input", "e", "audio")]


def _floored() -> Registry:
    registry = _registry()
    note = {"inputs": {"series": "Audio", "floor": "Audio"}, "optional": ("floor",), "outputs": {"note": "Annotation"}}
    registry.add_task(TaskSpec(name="signal.floored", version="1", kind="transform", params=TaskParams, **note))
    return registry


@pytest.mark.logic
def test_an_input_is_optional_only_as_the_graph_declares() -> None:
    """The declaration names inputs, is in the document only when it names one, and an optional port needs no edge."""
    ports = {"series": "Audio", "floor": "Audio"}
    edges = [(f"input.{p}", f"f.{p}", "plain") for p in ports]
    declared = _graph(ports, [_node("f", "signal.floored")], edges, optional=("floor",))
    required = _graph(ports, [_node("f", "signal.floored")], edges)
    assert validate(declared, _floored()) == [] == validate(required, _floored())
    assert (declared.optional, required.optional) == (("floor",), ())
    assert "optional" not in canonical(required) and canonical(declared)["optional"] == ["floor"]
    assert read_graph(declared.model_dump_json()) == declared
    assert validate(_graph({"series": "Audio"}, [_node("f", "signal.floored")], edges[:1]), _floored()) == []
    with pytest.raises(ValueError, match="'ground', which is not a graph input"):
        _graph(ports, [_node("f", "signal.floored")], edges, optional=("ground",))


@pytest.mark.logic
@pytest.mark.parametrize(
    "edges",
    [
        [("input.x", "f.series", "plain")],
        [("input.x", "f.floor", "plain"), ("input.x", "f.series", "plain")],
    ],
    ids=["required port", "both ports"],
)
def test_an_optional_input_that_a_port_needs_is_refused(edges: list[tuple[str, str, str]]) -> None:
    """The issue names the input, the step and the port."""
    graph = _graph({"x": "Audio"}, [_node("f", "signal.floored")], edges, optional=("x",))
    [issue] = validate(graph, _floored())
    assert (issue.code, issue.node, issue.port) == ("optional_input_needed", "f", "series")
    assert all(word in issue.message for word in ("'x'", "'f'", "'series'"))


@pytest.mark.logic
def test_an_optional_input_is_no_member_of_a_list() -> None:
    """A list holds no None, so no input that may be left out is one of its members, mapped or not."""
    for kind, inputs in (("collect", "Embedding"), ("map", "list[Embedding]")):
        edge = Edge(source="input.x", target="p.embeddings", kind=kind, position=0)
        graph = Graph(inputs={"x": inputs}, optional=("x",), nodes=(_node("p", "speech.pool"),), edges=(edge,))
        assert [(i.code, i.node, i.port) for i in validate(graph, _registry())] == [
            ("optional_input_needed", "p", "embeddings")
        ], kind


@pytest.mark.logic
def test_a_nested_pipeline_declares_its_optional_inputs() -> None:
    """A port of a nested graph may be left unbound, or fed by an optional input, only as that graph declares it."""
    ports = {"series": "Audio", "floor": "Audio"}
    edges = [(f"input.{p}", f"f.{p}", "plain") for p in ports]
    for declared in ((), ("floor",)):
        inner = _graph(ports, [_node("f", "signal.floored")], edges, optional=declared)
        held = {"id": "p", "kind": "pipeline", "graph": inner.model_dump(mode="json")}
        unbound = _graph({"series": "Audio"}, [held], [("input.series", "p.series", "plain")])
        fed = _graph(ports, [held], [(f"input.{n}", f"p.{n}", "plain") for n in ports], optional=("floor",))
        refused = [] if declared else [("unbound_input", "p", "floor")]
        assert [(i.code, i.node, i.port) for i in validate(unbound, _floored())] == refused
        refused = [] if declared else [("optional_input_needed", "p", "floor")]
        assert [(i.code, i.node, i.port) for i in validate(fed, _floored())] == refused
    wrong = _graph(ports, [_node("f", "signal.floored")], edges, optional=("series",))
    held = {"id": "p", "kind": "pipeline", "graph": wrong.model_dump(mode="json")}
    [issue] = validate(_graph({"series": "Audio"}, [held], [("input.series", "p.series", "plain")]), _floored())[:1]
    assert (issue.code, issue.node, issue.port) == ("optional_input_needed", "p/f", "series")


@pytest.mark.logic
def test_a_protocol_port_takes_an_implementing_type() -> None:
    """An `Audio` source satisfies a `RegularSeries` port; an `Embedding` does not."""
    audio = _graph({"clip": "Audio"}, [_node("s", "signal.describe")], [("input.clip", "s.series", "plain")])
    assert _codes(audio) == []
    embedding = _graph({"v": "Embedding"}, [_node("s", "signal.describe")], [("input.v", "s.series", "plain")])
    assert _codes(embedding) == [("type_mismatch", "s", "series")]


@pytest.mark.logic
def test_cycle_reported_with_nodes() -> None:
    """Each node of a cycle is reported with the cycle's nodes; `order` refuses the graph."""
    nodes = [_node("x", "speech.diarize"), _node("b", "speech.embed"), _node("a", "speech.pool")]
    graph = _graph(
        {"clips": "list[Audio]"},
        nodes,
        [
            ("input.clips", "x.audio", "map"),
            ("a.embedding", "b.audio", "plain"),
            ("b.embedding", "a.embeddings", "gather"),
        ],
    )
    cycles = [i for i in validate(graph, _registry()) if i.code == "cycle"]
    assert [i.node for i in cycles] == ["a", "b"]
    assert all("['a', 'b']" in i.message for i in cycles)
    with pytest.raises(ValueError, match=r"cycles \[\['a', 'b'\]\]"):
        order(graph)


@pytest.mark.logic
def test_order_is_lexical_among_ready() -> None:
    """Among the nodes whose inputs are ready, the lexically smallest id runs first, whatever the declaration order."""
    nodes = [_node(i, "speech.embed") for i in ("z", "m", "c", "a")]
    graph = _graph({}, nodes, [("z.embedding", "c.audio", "plain"), ("m.embedding", "a.audio", "plain")])
    assert order(graph) == ("m", "a", "z", "c")
    assert order(_graph({}, nodes, [])) == ("a", "c", "m", "z")


@pytest.mark.logic
def test_graph_round_trips_json() -> None:
    """A graph with params, backend params, a model and outputs survives its JSON form unchanged."""
    graph = Graph.model_validate(
        {
            "inputs": {"clips": "list[Audio]"},
            "nodes": [
                {
                    **_node("e", "speech.embed"),
                    "params": {"window": 2, "names": ["a", "b"], "nested": {"k": None}},
                    "backend_params": {"speechbrain": {"batch": 4}},
                    "model": "speechbrain/spkrec@main",
                }
            ],
            "edges": [{"source": "input.clips", "target": "e.audio", "kind": "map"}],
            "outputs": {"embedding": "e.embedding"},
        }
    )
    back = Graph.model_validate_json(graph.model_dump_json())
    assert back == graph and back.model_dump() == graph.model_dump()
    assert json.loads(graph.model_dump_json())["format"] == "graph@2.1"
    assert graph_digest(back) == graph_digest(graph)


@pytest.mark.logic
def test_graph_digest_ignores_key_order() -> None:
    """Key order and node or edge declaration order leave the digest alone; a changed param does not."""
    first = {
        "nodes": [{**_node("a", "speech.embed"), "params": {"x": 1, "y": 2}}, _node("b", "speech.embed")],
        "edges": [{"source": "a.embedding", "target": "b.audio"}],
    }
    second = {
        "edges": [{"target": "b.audio", "source": "a.embedding"}],
        "nodes": [_node("b", "speech.embed"), {"params": {"y": 2, "x": 1}, **_node("a", "speech.embed")}],
    }
    assert graph_digest(Graph.model_validate(first)) == graph_digest(Graph.model_validate(second))
    changed = {
        **first,
        "nodes": [{**_node("a", "speech.embed"), "params": {"x": 2, "y": 2}}, _node("b", "speech.embed")],
    }
    assert graph_digest(Graph.model_validate(changed)) != graph_digest(Graph.model_validate(first))


@pytest.mark.logic
def test_a_list_port_is_mapped_over_a_list_of_lists() -> None:
    """A `list[list[T]]` input maps one list per record into a `list[T]` port; its members' type is checked."""
    edges = [("input.groups", "p.embeddings", "map")]
    nodes = [_node("p", "speech.pool")]
    assert _codes(_graph({"groups": "list[list[Embedding]]"}, nodes, edges)) == []
    assert _codes(_graph({"groups": "list[list[Audio]]"}, nodes, edges)) == [("type_mismatch", "p", "embeddings")]
    assert ("type_mismatch", None, "groups") in _codes(_graph({"groups": "list[list[Bogus]]"}, [], []))


@pytest.mark.logic
@pytest.mark.parametrize(
    "document",
    [
        {"nodes": [_node("a", "t"), _node("a", "t")]},
        {"nodes": [_node("input", "t")]},
        {"edges": [{"source": "a.x", "target": "input.y"}]},
        {"edges": [{"source": "a.x", "target": "b.y"}, {"source": "c.x", "target": "b.y"}]},
        {"edges": [{"source": "a.x", "target": "b.y", "kind": "route"}]},
        {"edges": [{"source": "a.x", "target": "b.y", "kind": "collect"}]},
        {"edges": [{"source": "a.x", "target": "b.y", "position": 0}]},
        {"edges": [_collect("a.x", "b.y", 0), _collect("c.x", "b.y", 2)]},
        {"edges": [_collect("a.x", "b.y", 0), {"source": "c.x", "target": "b.y"}]},
        {"inputs": {"x": "list[list[list[Audio]]]"}},
        {"inputs": {"a.b": "Audio"}},
        {"outputs": {"a.b": "e.v"}},
        {"inputs": {"x": "Audio"}, "input_absent": {"y": "accept"}},
        {"inputs": {"x": "Audio"}, "input_absent": {"x": "fill"}},
        {"inputs": {"x": "Audio"}, "input_absent": {"x": "propagate"}},
        {"inputs": {"x": "Audio"}, "input_absent": {"x": "drop"}},
        {"nodes": [{"id": "p", "kind": "pipeline"}]},
        {"nodes": [{"id": "r", "kind": "route", "cases": []}]},
        {"nodes": [{"id": "l", "kind": "loop", "body": {}, "until": "done", "carry": {"a": "b"}, "max_rounds": 0}]},
        {"nodes": [{"id": "t", "kind": "route", "task": "x", "task_version": "1", "cases": []}]},
        {"format": "graph@3.0"},
    ],
)
def test_malformed_documents_are_refused(document: dict[str, Any]) -> None:
    """Repeated or reserved ids, an edge into an input, a shared port, a bad kind, position, mode or major: refused."""
    with pytest.raises(ValidationError):
        Graph.model_validate(document)


@pytest.mark.contract
def test_published_graph_schema_has_no_drift(tmp_path: Path) -> None:
    """The committed schema is what the generator writes now; an edit to it, or its absence, is drift."""
    assert generator.main(["--check"]) == 0
    edited = tmp_path / "graph.schema.json"
    edited.write_text(generator.OUTPUT.read_text().replace('"Graph"', '"Other"'))
    assert generator.main(["--check", "--output", str(edited)]) == 1
    assert generator.main(["--check", "--output", str(tmp_path / "missing.json")]) == 1


@pytest.mark.contract
def test_graph_schema_validates_2020_12() -> None:
    """The schema is valid 2020-12, accepts a graph's JSON form and refuses a document without a `graph@2` format."""
    schema = graph_schema()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    jsonschema.Draft202012Validator.check_schema(schema)
    checker = jsonschema.Draft202012Validator(schema)
    graph = _graph({"clips": "list[Audio]"}, [_node("e", "speech.embed")], [("input.clips", "e.audio", "map")])
    assert checker.is_valid(json.loads(graph.model_dump_json()))
    assert checker.is_valid({"format": "graph@2.7", "later_field": 1})
    assert not checker.is_valid({"format": "graph@1.0"})
    assert not checker.is_valid({"nodes": []})
    assert not checker.is_valid({"format": "graph@2.0", "inputs": {"a.b": "Audio"}})
    assert not checker.is_valid({"format": "graph@2.0", "edges": [{"source": "a.x", "target": "b.y", "kind": "loop"}]})


@pytest.mark.logic
def test_graph_digest_leaves_format_out_and_refuses_a_later_minor() -> None:
    """The canonical form carries no `format`; a later-minor graph, whose extra fields were dropped, has no digest."""
    content = {"nodes": [_node("a", "speech.embed")]}
    current = Graph.model_validate({"format": "graph@2.0", **content})
    later = Graph.model_validate({"format": "graph@2.3", "added_in_2_3": {"x": 1}, **content})
    assert "format" not in canonical(current) and canonical(later) == canonical(current)
    assert graph_digest(current) == graph_digest(Graph.model_validate(content))
    with pytest.raises(ValueError, match=r"graph@2\.3"):
        graph_digest(later)
    nested = {"nodes": [{"id": "p", "kind": "pipeline", "graph": {"format": "graph@2.3", "added": 1, **content}}]}
    with pytest.raises(ValueError, match=r"graph@2\.3"):
        graph_digest(Graph.model_validate(nested))


@pytest.mark.logic
def test_an_input_type_must_name_a_port_type() -> None:
    """A graph input whose type, or list element type, names no kernel or declared port type is a `type_mismatch`."""
    graph = _graph({"x": "Bogus", "ys": "list[Bogus]", "ok": "list[Audio]"}, [], [])
    assert _codes(graph) == [("type_mismatch", None, "x"), ("type_mismatch", None, "ys")]


@pytest.mark.logic
def test_two_record_lists_map_into_one_node() -> None:
    """Two `map` edges from graph inputs into one node are valid: the record lists zip per record."""
    nodes = [_node("s", "speech.fit_space")]
    graph = _graph(
        {"a": "list[Audio]", "b": "list[Audio]"}, nodes, [("input.a", "s.first", "map"), ("input.b", "s.second", "map")]
    )
    assert _codes(graph) == []


@pytest.mark.logic
def test_a_graph_is_not_a_port_type() -> None:
    """A graph is a document, not a port value: no port may name it, and a task declaring one is refused."""
    assert "Graph" not in kernel_types()

    class Planner:
        inputs = {"graph": Graph}
        outputs: dict[str, type] = {}

    with pytest.raises(TypeError, match="not kernel value types"):
        task(name="t.plan", version="1", kind="transform")(Planner)


def _inner(task: str, port: str, output: str, node: str = "n") -> dict[str, Any]:
    """A one-node nested graph: `node` runs `task`, its `port` an `Audio` graph input and its `output` as `out`."""
    return {
        "inputs": {port: "Audio"},
        "nodes": [_node(node, task)],
        "edges": [{"source": f"input.{port}", "target": f"{node}.{port}"}],
        "outputs": {"out": f"{node}.{output}"},
    }


def _route(cases: list[tuple[str, dict[str, Any]]], otherwise: dict[str, Any] | None = None) -> dict[str, Any]:
    branches = [{"id": w.replace(".", "_"), "when": w, "graph": g} for w, g in cases]
    return {"id": "r", "kind": "route", "cases": branches, "otherwise": otherwise}


def _loop(**fields: Any) -> dict[str, Any]:  # noqa: ANN401 - the loop node's fields as JSON
    body = {
        "inputs": {"embedding": "Embedding", "audio": "Audio"},
        "nodes": [_node("f", "speech.refine"), _node("c", "speech.converged")],
        "edges": [
            {"source": "input.embedding", "target": "f.embedding"},
            {"source": "input.audio", "target": "f.audio"},
            {"source": "f.embedding", "target": "c.embedding"},
        ],
        "outputs": {"embedding": "f.embedding", "done": "c.done"},
    }
    return {"id": "l", "kind": "loop", "body": body, "until": "done", "carry": {"embedding": "embedding"}, **fields}


def _looped(
    loop: dict[str, Any], outputs: dict[str, str] | None = None, extra: list[dict[str, Any]] | None = None
) -> Graph:
    extra = extra or []
    return Graph.model_validate(
        {
            "inputs": {"clip": "Audio"},
            "nodes": [_node("e", "speech.embed"), loop, *extra],
            "edges": [
                {"source": "input.clip", "target": "e.audio"},
                {"source": "e.embedding", "target": "l.embedding"},
                {"source": "input.clip", "target": "l.audio"},
                *({"source": "input.clip", "target": f"{n['id']}.audio"} for n in extra),
            ],
            "outputs": outputs or {"embedding": "l.embedding"},
        }
    )


def _routed(route: dict[str, Any], outputs: dict[str, str] | None = None) -> Graph:
    return Graph.model_validate(
        {
            "inputs": {"clip": "Audio"},
            "nodes": [_node("v", "speech.has_speech"), _node("w", "speech.has_speech"), route],
            "edges": [
                {"source": "input.clip", "target": "v.audio"},
                {"source": "input.clip", "target": "w.audio"},
                {"source": "input.clip", "target": "r.audio"},
            ],
            "outputs": outputs or {"out": "r.out"},
        }
    )


def _text(node: str = "n") -> dict[str, Any]:
    return _inner("speech.to_text", "audio", "note", node)


def _examples() -> dict[str, Graph]:
    """One graph per construct of the format, each valid against `_registry`."""
    collect = Graph.model_validate(
        {
            "inputs": {"clip": "Audio"},
            "nodes": [_node("a", "speech.embed"), _node("b", "speech.embed"), _node("p", "speech.pool")],
            "edges": [
                {"source": "input.clip", "target": "a.audio"},
                {"source": "input.clip", "target": "b.audio"},
                _collect("b.embedding", "p.embeddings", 0),
                _collect("a.embedding", "p.embeddings", 1),
            ],
            "outputs": {"pooled": "p.embedding"},
        }
    )
    grouped = Graph.model_validate(
        {
            "inputs": {"clips": "list[Audio]"},
            "input_absent": {"clips": "drop"},
            "nodes": [_node("e", "speech.embed"), {**_node("p", "speech.pool"), "over": "session"}],
            "edges": [
                {"source": "input.clips", "target": "e.audio", "kind": "map"},
                {"source": "e.embedding", "target": "p.embeddings"},
            ],
            "outputs": {"pooled": "p.embedding"},
        }
    )
    pipeline = Graph.model_validate(
        {
            "inputs": {"clip": "Audio"},
            "nodes": [{"id": "p", "kind": "pipeline", "graph": _inner("speech.embed", "audio", "embedding")}],
            "edges": [{"source": "input.clip", "target": "p.audio"}],
            "outputs": {"embedding": "p.out"},
        }
    )
    route = _routed(_route([("v.ok", _text()), ("w.ok", _text("m"))], otherwise=_text("o")))
    loop = _looped(_loop(max_rounds=8), {"embedding": "l.embedding", "rounds": "l.rounds", "stopped": "l.stopped"})
    deep = Graph.model_validate(
        {
            "inputs": {"clip": "Audio"},
            "nodes": [_node("e", "speech.embed"), {"id": "p", "kind": "pipeline", "graph": _loop()["body"]}],
            "edges": [
                {"source": "input.clip", "target": "e.audio"},
                {"source": "e.embedding", "target": "p.embedding"},
                {"source": "input.clip", "target": "p.audio"},
            ],
            "outputs": {"done": "p.done"},
        }
    )
    return {"collect": collect, "grouped": grouped, "pipeline": pipeline, "route": route, "loop": loop, "deep": deep}


@pytest.mark.logic
def test_graph_1_refused_naming_migration() -> None:
    """A `graph@1` document is refused by `read_graph` with a typed error naming `graph@2.1`, and by the model."""
    document = {"format": "graph@1.0", "nodes": [_node("e", "speech.embed")]}
    for given in (document, json.dumps(document)):
        with pytest.raises(GraphFormatRetired, match=r"graph@1\.0 is retired.*graph@2\.1") as raised:
            read_graph(given)
        assert raised.value.found == "graph@1.0"
    with pytest.raises(ValidationError, match=r"graph@2\.1"):
        Graph.model_validate(document)
    current = {**document, "format": "graph@2.0"}
    assert read_graph(current) == read_graph(json.dumps(current)) == Graph.model_validate(current)


@pytest.mark.logic
@pytest.mark.parametrize("name", ["collect", "grouped", "pipeline", "route", "loop", "deep"])
def test_nested_graph_round_trips_lossless(name: str) -> None:
    """Every construct validates and survives its JSON form unchanged, nested graphs included."""
    graph = _examples()[name]
    assert validate(graph, _registry()) == []
    back = Graph.model_validate_json(graph.model_dump_json())
    assert back == graph and back.model_dump(mode="json") == graph.model_dump(mode="json")
    assert graph_digest(back) == graph_digest(graph)


@pytest.mark.logic
@pytest.mark.parametrize("name", ["pipeline", "route", "loop"])
def test_nested_graphs_are_sealed_values(name: str) -> None:
    """A graph nested at any depth, read from JSON, is a sealed value: it hashes, compares and copies."""
    graph = Graph.model_validate_json(_examples()[name].model_dump_json())
    nested = [g for _, n in walk(graph) for g in branches(n)]
    assert nested
    for inner in nested:
        assert hash(inner) == hash(inner.model_copy()) and inner == Graph.model_validate(inner.model_dump())


@pytest.mark.logic
def test_nested_node_paths_join_ids_per_level() -> None:
    """`walk` names a nested node `<outer>/<inner>`; ids repeat across levels but not across one route's branches."""
    assert [p for p, _ in walk(_examples()["pipeline"])] == ["p", "p/n"]
    assert [p for p, _ in walk(_examples()["loop"])] == ["e", "l", "l/f", "l/c"]
    assert [p for p, _ in walk(_examples()["route"])] == ["v", "w", "r", "r/v_ok/n", "r/w_ok/m", "r/otherwise/o"]
    same_ids = _routed(_route([("v.ok", _text()), ("w.ok", _text())], otherwise=_text()))
    assert [p for p, _ in walk(same_ids)][3:] == ["r/v_ok/n", "r/w_ok/n", "r/otherwise/n"]
    assert validate(same_ids, _registry()) == []
    with pytest.raises(ValidationError, match="case ids"):
        _routed(_route([("v.ok", _text()), ("v.ok", _text())]))
    with pytest.raises(ValidationError, match="otherwise"):
        _routed({**_route([("v.ok", _text())]), "cases": [{"id": "otherwise", "when": "v.ok", "graph": _text()}]})


@pytest.mark.logic
def test_route_cases_must_declare_equal_outputs() -> None:
    """Cases and `otherwise` that differ in output names or types are `route_outputs_differ`; a gate must be bool."""
    diarized = _inner("speech.diarize", "audio", "segments", "d")
    renamed = {**_text("m"), "outputs": {"text": "m.note"}}
    differ = _routed(_route([("v.ok", _text()), ("w.ok", diarized)], otherwise=renamed))
    assert _codes(differ) == [("route_outputs_differ", "r", None), ("route_outputs_differ", "r", None)]
    assert _codes(_routed(_route([("input.clip", _text())]))) == [("type_mismatch", "r", None)]
    assert _codes(_routed(_route([("v.ok", _text())]))) == []


@pytest.mark.logic
def test_route_first_true_case_order_is_kept() -> None:
    """Case order survives JSON and enters the digest: the first true case wins, so swapping cases is a change."""
    other = _text("m")
    forward = _routed(_route([("v.ok", _text()), ("w.ok", other)]))
    backward = _routed(_route([("w.ok", other), ("v.ok", _text())]))
    back = Graph.model_validate_json(forward.model_dump_json())
    assert [c.when for c in back.nodes[2].cases] == ["v.ok", "w.ok"]  # type: ignore[union-attr]
    assert graph_digest(forward) != graph_digest(backward)
    assert order(forward) == ("v", "w", "r")


@pytest.mark.logic
def test_renaming_a_route_case_changes_the_digest() -> None:
    """A case id names the case's nodes' paths, so it is part of the graph's identity."""
    route = _examples()["route"]
    document = route.model_dump(mode="json")
    document["nodes"][2]["cases"][0]["id"] = "renamed"
    assert graph_digest(Graph.model_validate(document)) != graph_digest(route)


@pytest.mark.logic
def test_loop_until_must_be_bool_output() -> None:
    """`until` naming a non-bool body output, or no output, is `until_not_bool`; a bool output is valid."""
    assert _codes(_looped(_loop())) == []
    assert _codes(_looped(_loop(until="embedding"))) == [("until_not_bool", "l", "embedding")]
    assert _codes(_looped(_loop(until="missing"))) == [("until_not_bool", "l", "missing")]


@pytest.mark.logic
def test_loop_carry_names_ports() -> None:
    """A carry naming a port the body lacks is `carry_unknown_port`; a carried output of another type is a mismatch."""
    assert _codes(_looped(_loop(carry={"vector": "embedding"}))) == [("carry_unknown_port", "l", "vector")]
    assert _codes(_looped(_loop(carry={"embedding": "nothing"}))) == [("carry_unknown_port", "l", "embedding")]
    assert _codes(_looped(_loop(carry={"audio": "embedding"}))) == [("type_mismatch", "l", "audio")]
    with pytest.raises(ValidationError, match="rounds"):
        _looped(_loop(body={**_loop()["body"], "outputs": {"rounds": "f.embedding", "done": "c.done"}}))


@pytest.mark.logic
def test_loop_stopped_is_a_reason() -> None:
    """A loop adds `rounds`, `converged` and `stopped`, the last one of pydra's four stop reasons, not a bool."""
    assert typing.get_args(LoopStop) == ("until", "max-rounds", "cycle", "absent")
    assert dict(LOOP_OUTPUTS) == {"rounds": "int", "converged": "bool", "stopped": "LoopStop"}
    reported = _looped(_loop(), {"rounds": "l.rounds", "converged": "l.converged", "stopped": "l.stopped"})
    assert _codes(reported) == []
    gated = _looped(_loop(), extra=[_route([("l.stopped", _text())])])
    assert _codes(gated) == [("type_mismatch", "r", None)]
    assert _codes(_looped(_loop(), extra=[_route([("l.converged", _text())])])) == []


@pytest.mark.logic
def test_nested_digest_changes_with_inner_params() -> None:
    """A param of a node inside a pipeline, a route case or a loop body changes the outer graph's digest."""
    for name, path in (("pipeline", ("graph",)), ("route", ("cases", 0, "graph")), ("loop", ("body",))):
        graph = _examples()[name]
        document = graph.model_dump(mode="json")
        inner: Any = next(n for n in document["nodes"] if n["kind"] != "task")
        for step in path:
            inner = inner[step]
        inner["nodes"][0]["params"] = {"window": 3}
        assert graph_digest(Graph.model_validate(document)) != graph_digest(graph), name


@pytest.mark.contract
def test_schema_validates_every_example() -> None:
    """The published schema accepts every example's JSON form and refuses a route without cases."""
    checker = jsonschema.Draft202012Validator(graph_schema())
    for name, graph in _examples().items():
        assert [e.message for e in checker.iter_errors(json.loads(graph.model_dump_json()))] == [], name
    broken = json.loads(_examples()["route"].model_dump_json())
    broken["nodes"][2]["cases"] = []
    assert not checker.is_valid(broken)
    assert not checker.is_valid({"format": "graph@2.0", "nodes": [{"id": "p", "kind": "pipeline"}]})


@pytest.mark.logic
def test_collect_orders_by_position() -> None:
    """A port fed by `collect` edges takes their sources in position order, whatever the declaration order."""
    graph = _examples()["collect"]
    assert collected(graph, "p.embeddings") == ("b.embedding", "a.embedding")
    assert collected(graph, "a.audio") == ()
    edges = [{"source": "input.clip", "target": "a.audio"}, _collect("input.clip", "p.embeddings", 0)]
    wrong = Graph.model_validate({**graph.model_dump(mode="json"), "edges": edges})
    assert ("type_mismatch", "p", "embeddings") in _codes(wrong)


@pytest.mark.logic
def test_collect_identity_changes_with_order() -> None:
    """A collected input is `gather_identity` over its sources in position order, so swapping positions moves it."""
    graph = _examples()["collect"]
    identities = {"a.embedding": "content:" + "a" * 64, "b.embedding": "content:" + "b" * 64}
    forward = gather_identity([identities[s] for s in collected(graph, "p.embeddings")])
    document = graph.model_dump(mode="json")
    document["edges"] = [
        e if e["kind"] != "collect" else {**e, "position": 1 - e["position"]} for e in document["edges"]
    ]
    swapped = Graph.model_validate(document)
    assert forward != gather_identity([identities[s] for s in collected(swapped, "p.embeddings")])
    assert graph_digest(swapped) != graph_digest(graph)


@pytest.mark.logic
def test_two_plain_edges_into_one_port_refused() -> None:
    """Several edges may share a port only when every one has a position."""
    edges = [{"source": "a.embedding", "target": "p.embeddings"}, {"source": "b.embedding", "target": "p.embeddings"}]
    with pytest.raises(ValidationError, match="only edges with a position share a port"):
        Graph.model_validate({"edges": edges})


@pytest.mark.logic
def test_a_map_edge_with_a_position_shares_a_port_with_collect_edges() -> None:
    """The positions of a port are `0..n-1` over both kinds of edge, and an element is a member of the list."""
    mapped = {"source": "input.clips", "target": "p.embeddings", "kind": "map"}
    whole_value = _collect("input.all", "p.embeddings", 0)
    document = {
        "inputs": {"clips": "list[Embedding]", "all": "Embedding"},
        "nodes": [_node("p", "speech.pool")],
        "edges": [{**mapped, "position": 1}, whole_value],
    }
    graph = Graph.model_validate(document)
    assert _codes(graph) == [] and collected(graph, "p.embeddings") == ("input.all", "map input.clips")
    for position in (0, 2):
        with pytest.raises(ValidationError, match="have positions"):
            Graph.model_validate({**document, "edges": [{**mapped, "position": position}, whole_value]})
    with pytest.raises(ValidationError, match="only edges with a position share a port"):
        Graph.model_validate({**document, "edges": [mapped, whole_value]})
    whole = {**document, "inputs": {"clips": "Embedding", "all": "Embedding"}}
    assert ("type_mismatch", "p", "embeddings") in _codes(Graph.model_validate(whole))


@pytest.mark.logic
def test_only_collect_and_map_edges_have_a_position() -> None:
    """A plain or gather edge with a position, and a collect edge without one, are refused."""
    for kind, position in (("plain", 0), ("gather", 0), ("collect", None)):
        with pytest.raises(ValidationError, match="a collect edge has a position"):
            Edge(source="a.x", target="b.y", kind=kind, position=position)


@pytest.mark.logic
def test_resample_of_audio_feeds_audio_port() -> None:
    """An output declared `like` its input takes the type wired in: a resampled `Audio` feeds an `Audio` port."""
    for task_name, expected in (("signal.resample", []), ("signal.plain_resample", [("type_mismatch", "e", "audio")])):
        graph = _graph(
            {"clip": "Audio"},
            [_node("r", task_name), _node("e", "speech.embed")],
            [("input.clip", "r.series", "plain"), ("r.series", "e.audio", "plain")],
        )
        assert _codes(graph) == expected, task_name


@pytest.mark.logic
def test_crop_of_audio_maps_into_speech_to_text() -> None:
    """A `list[like]` output of an `Audio` is a `list[Audio]`, so a map over it feeds an `Audio` port per element."""
    graph = _graph(
        {"clips": "list[Audio]", "spans": "list[Intervals]"},
        [_node("c", "signal.crop"), _node("t", "speech.to_text"), _node("r", "signal.resample")],
        [
            ("input.clips", "r.series", "map"),
            ("r.series", "c.series", "plain"),
            ("input.spans", "c.spans", "map"),
            ("c.clips", "t.audio", "map"),
        ],
    )
    assert _codes(graph) == []


@pytest.mark.logic
def test_a_task_declares_a_bool_output() -> None:
    """A task class may declare a `bool` port, the type a route gate and a loop's `until` read."""

    class Gate:
        inputs = {"audio": Audio}
        outputs = {"ok": bool}

    assert task(name="t.gate", version="1", kind="transform")(Gate).spec.outputs == {"ok": "bool"}  # type: ignore[attr-defined]


@pytest.mark.logic
def test_like_must_name_an_input_of_the_output_type() -> None:
    """A `like` naming no input, or an input whose type is not the output's or its element's, is refused."""
    base: dict[str, Any] = {"name": "t.x", "version": "1", "kind": "transform", "params": TaskParams}
    with pytest.raises(ValidationError, match="like"):
        TaskSpec(**base, inputs={"a": "Audio"}, outputs={"b": "Audio"}, like={"b": "z"})
    with pytest.raises(ValidationError, match="like"):
        TaskSpec(**base, inputs={"a": "Intervals"}, outputs={"b": "Audio"}, like={"b": "a"})


@pytest.mark.logic
def test_like_may_name_a_list_input_whose_element_is_the_output() -> None:
    """A `like` output may be the element type of a `list[T]` input, and no other type."""
    base: dict[str, Any] = {"name": "t.x", "version": "1", "kind": "transform", "params": TaskParams}
    spec = TaskSpec(**base, inputs={"a": "list[Timed]"}, outputs={"b": "Timed"}, like={"b": "a"})
    assert dict(spec.like) == {"b": "a"}
    with pytest.raises(ValidationError, match="like"):
        TaskSpec(**base, inputs={"a": "list[Timed]"}, outputs={"b": "Audio"}, like={"b": "a"})


@pytest.mark.logic
def test_over_groups_records_and_unknown_key_is_reported() -> None:
    """An `over` node takes its record-bound inputs as a list per group; a key the dataset lacks is reported."""
    graph = _examples()["grouped"]
    assert grouping_issues(graph, ("session", "subject")) == []
    assert [(i.code, i.node) for i in grouping_issues(graph, ("subject",))] == [("unknown_grouping_key", "p")]
    document = graph.model_dump(mode="json")
    document["nodes"][1] = {**_node("p", "speech.embed"), "over": "session"}
    document["edges"][1] = {"source": "input.clips", "target": "p.audio", "kind": "map"}
    document["outputs"] = {}
    assert _codes(Graph.model_validate(document)) == [("type_mismatch", "p", "audio")]


def _pipeline(inner: dict[str, Any], edges: list[tuple[str, str, str]], inputs: dict[str, str]) -> Graph:
    return Graph.model_validate(
        {
            "inputs": inputs,
            "nodes": [{"id": "p", "kind": "pipeline", "graph": inner}],
            "edges": [{"source": s, "target": t, "kind": k} for s, t, k in edges],
        }
    )


@pytest.mark.logic
def test_a_loop_carries_at_least_one_port() -> None:
    """A loop with an empty or missing `carry` is refused: pydra's by-name default is never taken."""
    with pytest.raises(ValidationError, match="carries at least one"):
        _looped(_loop(carry={}))
    without = _loop()
    del without["carry"]
    with pytest.raises(ValidationError):
        _looped(without)


@pytest.mark.logic
def test_a_nested_graph_splits_per_mapped_input_and_does_not_group() -> None:
    """Inside a nested graph two mapped inputs cross; one input mapped into two ports zips; `over` is refused."""
    inner: dict[str, Any] = {
        "inputs": {"a": "list[Audio]", "b": "list[Audio]"},
        "nodes": [_node("s", "speech.fit_space"), _node("p", "speech.pool"), _node("e", "speech.embed")],
        "edges": [
            {"source": "input.a", "target": "s.first", "kind": "map"},
            {"source": "input.b", "target": "s.second", "kind": "map"},
            {"source": "input.a", "target": "e.audio", "kind": "map"},
            {"source": "e.embedding", "target": "p.embeddings", "kind": "gather"},
        ],
        "outputs": {"pooled": "p.embedding"},
    }
    edges = [("input.a", "p.a", "plain"), ("input.b", "p.b", "plain")]
    graph = _pipeline(inner, edges, {"a": "list[Audio]", "b": "list[Audio]"})
    assert _codes(graph) == [("nested_fan_out", "p/s", "second")]
    zipped = {**inner, "edges": [*inner["edges"][:1], {"source": "input.a", "target": "s.second", "kind": "map"}]}
    zipped["edges"] += inner["edges"][2:]
    assert _codes(_pipeline(zipped, edges, {"a": "list[Audio]", "b": "list[Audio]"})) == []
    grouped = {**inner, "nodes": [*inner["nodes"][:2], {**_node("e", "speech.embed"), "over": "session"}]}
    for container in (
        {"id": "x", "kind": "pipeline", "graph": grouped},
        {"id": "x", "kind": "loop", "body": grouped, "until": "u", "carry": {"a": "pooled"}},
        {"id": "x", "kind": "route", "cases": [{"id": "c", "when": "v.ok", "graph": grouped}]},
        {"id": "x", "kind": "route", "cases": [{"id": "c", "when": "v.ok", "graph": _text()}], "otherwise": grouped},
    ):
        with pytest.raises(ValidationError, match="only the root graph groups"):
            Graph.model_validate({"nodes": [container]})


@pytest.mark.logic
def test_a_nested_graph_output_from_a_split_node_is_split_nested_output() -> None:
    """A nested graph returns only unsplit outputs: an output of a node mapped over an inner input is refused."""
    inner = {
        "inputs": {"a": "list[Audio]"},
        "nodes": [_node("e", "speech.embed")],
        "edges": [{"source": "input.a", "target": "e.audio", "kind": "map"}],
        "outputs": {"v": "e.embedding"},
    }
    assert _codes(_pipeline(inner, [("input.a", "p.a", "plain")], {"a": "list[Audio]"})) == [
        ("split_nested_output", "p/e", "embedding")
    ]


@pytest.mark.logic
def test_group_result_reaches_each_record_of_the_group() -> None:
    """An `over` node's output feeds a per-record node (each record reads its group's); into another group it is not."""
    nodes = [
        _node("e", "speech.embed"),
        {**_node("g", "speech.pool"), "over": "session"},
        _node("s", "speech.refine"),
    ]
    edges = [
        ("input.clips", "e.audio", "map"),
        ("e.embedding", "g.embeddings", "plain"),
        ("g.embedding", "s.embedding", "plain"),
        ("input.clips", "s.audio", "map"),
    ]
    graph = _graph({"clips": "list[Audio]"}, nodes, edges)
    assert _codes(graph) == []
    assert mapped_nodes(graph) == {"e", "g", "s"}
    coarser = _graph(
        {"clips": "list[Audio]"},
        [*nodes[:2], {**_node("h", "speech.converged"), "over": "participant"}],
        [*edges[:2], ("g.embedding", "h.embedding", "plain")],
    )
    assert _codes(coarser) == [("group_mismatch", "h", "embedding")]


@pytest.mark.logic
def test_an_over_node_fed_per_element_is_over_fed_per_element() -> None:
    """An `over` node fed by a node split below the records is refused; fed per record it gathers per group."""
    nodes = [_node("c", "speech.chunk"), _node("e", "speech.embed"), {**_node("g", "speech.pool"), "over": "session"}]
    edges = [("input.clips", "c.audio", "map"), ("c.clips", "e.audio", "map"), ("e.embedding", "g.embeddings", "plain")]
    assert ("over_fed_per_element", "g", "embeddings") in _codes(_graph({"clips": "list[Audio]"}, nodes, edges))


_WINDOWED = [_node("c", "speech.chunk"), _node("e", "speech.embed"), {**_node("g", "speech.pool"), "over": "session"}]
"""Each record chunked into clips, each clip embedded, and `g` pooling over sessions."""
_PER_CLIP = [("input.clips", "c.audio", "map"), ("c.clips", "e.audio", "map")]


@pytest.mark.logic
def test_a_gather_of_record_elements_into_an_over_node_is_one_flat_list_per_group() -> None:
    """A gather into an `over` node from a node split over (record, element) delivers one `list[T]` per group."""
    flat = _graph({"clips": "list[Audio]"}, _WINDOWED, [*_PER_CLIP, ("e.embedding", "g.embeddings", "gather")])
    assert _codes(flat) == []
    assert node_splits(flat)["g"] == ("over:session",)
    nested = [*_WINDOWED[:2], {**_node("g", "speech.pool_lists"), "over": "session"}]
    lists = _graph({"clips": "list[Audio]"}, nested, [*_PER_CLIP, ("e.embedding", "g.lists", "gather")])
    assert _codes(lists) == [("type_mismatch", "g", "lists")]


@pytest.mark.logic
@pytest.mark.parametrize(
    ("nodes", "edges", "issue"),
    [
        pytest.param(
            [_node("e", "speech.embed"), {**_node("g", "speech.pool"), "over": "session"}],
            [("input.clips", "e.audio", "map"), ("e.embedding", "g.embeddings", "gather")],
            ("over_without_records", "g", None),
            id="gather_of_records_alone",
        ),
        pytest.param(
            [
                _node("e", "speech.embed"),
                {**_node("s", "speech.pool"), "over": "session"},
                {**_node("g", "speech.pool"), "over": "session"},
            ],
            [
                ("input.clips", "e.audio", "map"),
                ("e.embedding", "s.embeddings", "plain"),
                ("s.embedding", "g.embeddings", "gather"),
            ],
            ("over_without_records", "g", None),
            id="gather_of_a_group_alone",
        ),
        pytest.param(
            [*_WINDOWED[:2], _node("d", "speech.chunk"), _node("f", "speech.embed"), _WINDOWED[2]],
            [*_PER_CLIP, ("c.clips", "d.audio", "map"), ("d.clips", "f.audio", "map")]
            + [("f.embedding", "g.embeddings", "gather")],
            ("over_fed_per_element", "g", "embeddings"),
            id="two_elements_deep",
        ),
        pytest.param(
            _WINDOWED,
            [*_PER_CLIP, ("e.embedding", "g.embeddings", "plain")],
            ("over_fed_per_element", "g", "embeddings"),
            id="plain_edge",
        ),
    ],
)
def test_an_over_node_not_read_per_record_or_per_group_is_refused(
    nodes: list[dict[str, Any]], edges: list[tuple[str, str, str]], issue: tuple[str, str, str | None]
) -> None:
    """An `over` node read below (record, element), or reached by no per-record or per-group read, is refused."""
    assert issue in _codes(_graph({"clips": "list[Audio]"}, nodes, edges))


@pytest.mark.logic
def test_route_branches_agree_on_input_types_and_modes() -> None:
    """Branches declaring one input with another type or absence mode are `route_inputs_differ`."""
    accepting = {**_text("m"), "input_absent": {"audio": "accept"}}
    assert _codes(_routed(_route([("v.ok", _text()), ("w.ok", accepting)]))) == [("route_inputs_differ", "r", "audio")]
    retyped = {**_text("m"), "inputs": {"audio": "RegularSeries"}}
    codes = _codes(_routed(_route([("v.ok", _text()), ("w.ok", retyped)])))
    assert ("route_inputs_differ", "r", "audio") in codes


@pytest.mark.logic
def test_canonical_form_omits_defaults_so_an_added_defaulted_field_keeps_the_digest() -> None:
    """No field at its default reaches the canonical form, so a later field with a default changes no digest."""

    class Wider(Graph):
        note: str = ""

    route = _examples()["route"]
    form = canonical(route)
    route_node = next(n for n in form["nodes"] if n["kind"] == "route")
    assert "input_absent" not in form and "outputs" in form
    assert all("over" not in n and "model" not in n and "params" not in n for n in form["nodes"])
    assert "position" not in json.dumps(canonical(_examples()["route"]))
    assert {"id", "kind", "cases", "otherwise"} == set(route_node)
    wider = Wider.model_validate(route.model_dump(mode="json"))
    assert canonical(wider) == canonical(route)
    assert canonical(Wider.model_validate({**route.model_dump(mode="json"), "note": "x"})) != canonical(route)


@pytest.mark.logic
@pytest.mark.parametrize("name", ["collect", "grouped", "pipeline", "route", "loop", "deep"])
def test_digest_ignores_declaration_order_at_every_level(name: str) -> None:
    """Reversing nodes and edges at every level, nested graphs included, leaves the digest alone."""

    def reversed_graph(graph: dict[str, Any]) -> dict[str, Any]:
        nodes = []
        for given in reversed(graph.get("nodes", [])):
            node = dict(given)
            for key in ("graph", "body", "otherwise"):
                if node.get(key):
                    node[key] = reversed_graph(node[key])
            if "cases" in node:
                node["cases"] = [{**c, "graph": reversed_graph(c["graph"])} for c in node["cases"]]
            nodes.append(node)
        return {**graph, "nodes": nodes, "edges": list(reversed(graph.get("edges", [])))}

    graph = _examples()[name]
    assert graph_digest(Graph.model_validate(reversed_graph(graph.model_dump(mode="json")))) == graph_digest(graph)


@pytest.mark.logic
def test_an_unknown_node_or_edge_kind_is_refused_naming_the_minor() -> None:
    """A node or edge kind a later minor may add is refused by `read_graph` as unknown, at any level."""
    with pytest.raises(UnknownGraphKind, match=r"graph@2\.4 names a node kind 'zip'") as raised:
        read_graph({"format": "graph@2.4", "nodes": [{"id": "a", "kind": "zip"}]})
    assert (raised.value.kind, raised.value.found) == ("zip", "graph@2.4")
    edge = {"source": "input.a", "target": "n.a", "kind": "zip"}
    nested = {"nodes": [{"id": "p", "kind": "pipeline", "graph": {"edges": [edge]}}]}
    with pytest.raises(UnknownGraphKind, match="an edge kind 'zip'"):
        read_graph(nested)


@pytest.mark.contract
def test_loop_outputs_and_stop_reasons_are_pydras() -> None:
    """`LOOP_OUTPUTS` are pydra's loop output names, and every reason pydra's `decide` gives is a `LoopStop`."""
    loop = pytest.importorskip("senselab_core.vendor.pydra.engine.loop")
    absent = pytest.importorskip("senselab_core.vendor.pydra.engine.absent")

    assert tuple(LOOP_OUTPUTS) == tuple(loop.LOOP_OUTPUTS)

    def state(index: object, seen: set[str], rounds: int, max_rounds: int | None) -> Any:  # noqa: ANN401 - a LoopState
        return types.SimpleNamespace(
            spec=types.SimpleNamespace(index=index, max_rounds=max_rounds), seen=seen, rounds=rounds
        )

    reasons = {
        loop.decide(state(None, set(), 1, None), absent.Absent.__new__(absent.Absent), "c"),
        loop.decide(state(None, set(), 1, None), True, "c"),
        loop.decide(state(None, {"c"}, 2, None), False, "c"),
        loop.decide(state(None, set(), 3, 3), False, "c"),
    }
    assert reasons == set(typing.get_args(LoopStop))


_INNER: dict[str, Any] = {
    "inputs": {"x": "json"},
    "nodes": [_node("a", "t"), _node("b", "t")],
    "edges": [{"source": "input.x", "target": "a.x"}, {"source": "a.y", "target": "b.x"}],
    "outputs": {"y": "b.y"},
}


@pytest.mark.logic
def test_leaf_graph_inlines_a_pipeline_at_paths() -> None:
    """A pipeline's nodes are at `<pipeline>/<id>`; edges join through its ports, keeping the outer edge's kind."""
    graph = Graph.model_validate(
        {
            "inputs": {"x": "list[json]"},
            "nodes": [{"id": "p", "kind": "pipeline", "graph": _INNER}, _node("c", "t")],
            "edges": [{"source": "input.x", "target": "p.x", "kind": "map"}, {"source": "p.y", "target": "c.x"}],
            "outputs": {"y": "c.y"},
        }
    )
    flat = leaf_graph(graph)
    assert [n.id for n in flat.nodes] == ["p/a", "p/b", "c"]
    assert {(e.source, e.target, e.kind) for e in flat.edges} == {
        ("input.x", "p/a.x", "map"),
        ("p/a.y", "p/b.x", "plain"),
        ("p/b.y", "c.x", "plain"),
    }
    assert order(flat) == ("p/a", "p/b", "c") and mapped_nodes(flat) == {"p/a", "p/b", "c"}
    assert dict(flat.outputs) == {"y": "c.y"}


@pytest.mark.logic
def test_leaf_graph_inlines_a_loop_and_feeds_its_later_rounds_from_the_carry() -> None:
    """A loop body's nodes are at `<loop>/<id>`, fed as round one; a later round's carried port reads the last."""
    flat = leaf_graph(_looped(_loop(), {"e": "e.embedding"}))
    assert [n.id for n in flat.nodes] == ["e", "l/f", "l/c"]
    assert dict(flat.loops) == {"l": (LeafEdge("l/f.embedding", "l/f.embedding"),)}
    assert round_of(flat, "l/r2/f") == ("l/f", 2) and round_of(flat, "l/f") == ("l/f", None)
    assert at_round("l/f", 2) == "l/r2/f"
    first = {(e.source, e.target) for e in edges_into(flat, "l/r0/f")}
    later = {(e.source, e.target) for e in edges_into(flat, "l/r1/f")}
    assert first == {("e.embedding", "l/f.embedding"), ("input.clip", "l/f.audio")}
    assert later == {("l/f.embedding", "l/f.embedding"), ("input.clip", "l/f.audio")}


@pytest.mark.logic
@pytest.mark.parametrize(
    "outputs", [{"rounds": "l.rounds"}, {"embedding": "l.embedding"}], ids=["own-output", "body-output"]
)
def test_leaf_graph_refuses_a_loop_output_as_a_graph_output(outputs: dict[str, str]) -> None:
    """A graph output from a loop, its own or its body's, is refused: the run reads a loop's output into a task."""
    with pytest.raises(ValueError, match="loop"):
        leaf_graph(_looped(_loop(), outputs))


@pytest.mark.logic
def test_hoisted_nodes_are_split_less_than_their_pipeline() -> None:
    """A pipeline mapped per element holds a node reading only its per-record input: that node is split less."""
    inner = {
        "inputs": {"x": "json", "z": "json"},
        "nodes": [_node("a", "t"), _node("b", "t")],
        "edges": [{"source": "input.x", "target": "a.x"}, {"source": "input.z", "target": "b.x"}],
        "outputs": {"y": "b.y"},
    }
    graph = Graph.model_validate(
        {
            "inputs": {"x": "list[json]"},
            "nodes": [_node("s", "t"), {"id": "p", "kind": "pipeline", "graph": inner}],
            "edges": [
                {"source": "input.x", "target": "s.x", "kind": "map"},
                {"source": "input.x", "target": "p.x", "kind": "map"},
                {"source": "s.y", "target": "p.z", "kind": "map"},
            ],
        }
    )
    assert hoisted_nodes(graph) == {"p": ("a",)}
    per_record = [*graph.edges[:2], graph.edges[1].model_copy(update={"target": "p.z"})]
    assert hoisted_nodes(graph.model_copy(update={"edges": tuple(per_record)})) == {"p": ()}


@pytest.mark.logic
def test_leaf_graph_inlines_pipelines_to_any_depth() -> None:
    """A node of a pipeline in a pipeline is at its whole path, fed by what feeds the pipelines around it."""
    outer = _INNER
    for name in ("q", "p"):
        pipeline = {"id": name, "kind": "pipeline", "graph": outer}
        outer = {
            "inputs": {"x": "json"},
            "nodes": [pipeline],
            "edges": [{"source": "input.x", "target": f"{name}.x"}],
            "outputs": {"y": f"{name}.y"},
        }
    leaves = leaf_graph(Graph.model_validate(outer))
    assert [n.id for n in leaves.nodes] == ["p/q/a", "p/q/b"]
    assert {(e.source, e.target) for e in leaves.edges} == {("input.x", "p/q/a.x"), ("p/q/a.y", "p/q/b.x")}
    assert dict(leaves.outputs) == {"y": "p/q/b.y"}


@pytest.mark.logic
@pytest.mark.parametrize(
    "inner",
    [
        {**_INNER, "edges": [{"source": "input.x", "target": "a.x", "kind": "map"}, _INNER["edges"][1]]},
        {**_INNER, "outputs": {"y": "input.x"}},
    ],
    ids=["map-from-input", "input-passed-through"],
)
def test_leaf_graph_refuses_what_it_does_not_inline(inner: dict[str, Any]) -> None:
    """A pipeline mapping its own input, or passing it through, is refused, typed."""
    graph = Graph.model_validate(
        {
            "inputs": {"x": "json"},
            "nodes": [{"id": "p", "kind": "pipeline", "graph": inner}],
            "edges": [{"source": "input.x", "target": "p.x"}],
        }
    )
    with pytest.raises(ValueError, match="pipeline|not inlined"):
        leaf_graph(graph)
