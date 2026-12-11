"""A graph document read (`read_graph`), its canonical JSON form, its digest and the JSON Schema of `graph@2`."""

import json
from collections.abc import Iterator, Mapping
from typing import Any, get_args

from senselab_worker.digest import identity_digest

from senselab_core.kernel.declare import SCHEMA_DIALECT
from senselab_core.kernel.formats import GRAPH_FORMAT, RETIRED_GRAPH_FORMATS, FormatVerdict, check, later_minor
from senselab_core.kernel.graph import (
    EdgeKind,
    Graph,
    GraphFormatRetired,
    LoopNode,
    Node,
    NodeKind,
    PipelineNode,
    RouteNode,
    UnknownGraphKind,
    branches,
    walk,
)


def _check_kinds(document: Mapping[str, Any], found: str) -> None:
    """Refuse a node or edge kind this reader does not know, at every level of a graph's JSON mapping."""
    for edge in document.get("edges") or ():
        if isinstance(edge, Mapping) and edge.get("kind", "plain") not in get_args(EdgeKind):
            raise UnknownGraphKind("an edge", str(edge.get("kind")), found)
    for node in document.get("nodes") or ():
        if not isinstance(node, Mapping):
            continue
        if node.get("kind", "task") not in get_args(NodeKind):
            raise UnknownGraphKind("a node", str(node.get("kind")), found)
        inner = [node.get("graph"), node.get("body"), node.get("otherwise")]
        inner += [c.get("graph") for c in node.get("cases") or () if isinstance(c, Mapping)]
        for graph in inner:
            if isinstance(graph, Mapping):
                _check_kinds(graph, found)


def read_graph(document: str | Mapping[str, Any]) -> Graph:
    """Return the graph in `document`, its JSON text or JSON mapping.

    Raises:
        GraphFormatRetired: it declares a retired format.
        UnknownGraphKind: it names a node or edge kind this reader does not know.
        pydantic.ValidationError: it is not a `graph@2` document.
    """
    data = json.loads(document) if isinstance(document, str) else document
    found = data.get("format") if isinstance(data, Mapping) else None
    if check(GRAPH_FORMAT, found, RETIRED_GRAPH_FORMATS) is FormatVerdict.RETIRED:
        raise GraphFormatRetired(str(found))
    if isinstance(data, Mapping):
        _check_kinds(data, str(found or GRAPH_FORMAT))
    return Graph.model_validate(data)


GRAPH_DIGEST_TAG = "graph@2"
"""The identity tag of a graph's canonical JSON."""


def _graphs(graph: Graph) -> Iterator[Graph]:
    yield graph
    for _, node in walk(graph):
        yield from branches(node)


def _canonical_node(node: Node) -> dict[str, Any]:
    form: dict[str, Any] = {**node.model_dump(mode="json", exclude_defaults=True), "kind": node.kind}
    if isinstance(node, PipelineNode):
        form["graph"] = canonical(node.graph)
    elif isinstance(node, RouteNode):
        form["cases"] = [{"id": c.id, "when": c.when, "graph": canonical(c.graph)} for c in node.cases]
        if node.otherwise is not None:
            form["otherwise"] = canonical(node.otherwise)
    elif isinstance(node, LoopNode):
        form["body"] = canonical(node.body)
    return form


def canonical(graph: Graph) -> dict[str, Any]:
    """Return the graph's JSON form without `format` and without any field at its default, at every level.

    Nodes keep `kind` and are sorted by id; edges are sorted by source, target, kind and position; a route's cases
    keep their order.
    """
    form: dict[str, Any] = graph.model_dump(mode="json", exclude={"format", "nodes", "edges"}, exclude_defaults=True)
    if graph.nodes:
        form["nodes"] = sorted((_canonical_node(n) for n in graph.nodes), key=lambda n: n["id"])
    if graph.edges:
        edges = sorted(
            graph.edges, key=lambda e: (e.source, e.target, e.kind, -1 if e.position is None else e.position)
        )
        form["edges"] = [e.model_dump(mode="json", exclude_defaults=True) for e in edges]
    return form


def graph_digest(graph: Graph) -> str:
    """Return `identity_digest("graph@2", canonical(graph))`.

    Raises:
        ValueError: if the graph, or a graph nested in it, declares a later minor than `graph@2.0`, whose fields this
            reader may not hold.
    """
    for g in _graphs(graph):
        if later_minor(GRAPH_FORMAT, g.format):
            raise ValueError(
                f"a {g.format} graph has fields a {GRAPH_FORMAT} reader does not hold; it has no digest here"
            )
    return identity_digest(GRAPH_DIGEST_TAG, canonical(graph))


def _open_objects(node: object) -> None:
    if isinstance(node, dict):
        if node.get("additionalProperties") is False and "properties" in node:
            del node["additionalProperties"]
        for child in node.values():
            _open_objects(child)
    elif isinstance(node, list):
        for child in node:
            _open_objects(child)


def graph_schema() -> dict[str, Any]:
    """Return the JSON Schema (2020-12) of a `graph@2` document; `format` is required and any minor of `graph@2`.

    A later minor may add fields at any level, so no object of the schema refuses an unknown property. A nested
    graph is the same schema with `format` optional.
    """
    schema = Graph.model_json_schema(ref_template="#/$defs/{model}")
    _open_objects(schema)
    defs = schema.pop("$defs")
    nested = defs["Graph"]
    name, major = GRAPH_FORMAT.split(".")[0].split("@")
    nested["properties"]["format"] = {"type": "string", "pattern": rf"^{name}@{major}\.\d+$"}
    for ports in ("inputs", "outputs"):
        nested["properties"][ports]["additionalProperties"] = False
    root = json.loads(json.dumps(nested))
    root["properties"]["format"]["description"] = (
        f"Required in a published document; a reader given none reads the document as {GRAPH_FORMAT}."
    )
    root["required"] = sorted({"format", *root.get("required", ())})
    return {"$schema": SCHEMA_DIALECT, "x-senselab-format": GRAPH_FORMAT, **root, "$defs": defs}
