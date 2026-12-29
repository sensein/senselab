"""What the splits of a graph mean for the nodes of its pipelines and for a dataset's entities."""

from collections.abc import Collection

from senselab_core.kernel.graph import (
    PATH_SEPARATOR,
    Graph,
    GraphIssue,
    PipelineNode,
    leaf_graph,
    node_splits,
    order,
    walk,
)


def hoisted_nodes(graph: Graph) -> dict[str, tuple[str, ...]]:
    """Return, per pipeline node of the root graph `graph`, its inner nodes split less than it, in order.

    An inner node is split less when its splits inlined (`leaf_graph`) do not extend the pipeline's own; it runs beside
    the pipeline, once per its own element.

    Raises:
        ValueError: as `leaf_graph`.
    """
    flat, axes = node_splits(leaf_graph(graph)), node_splits(graph)
    found = {}
    for node in graph.nodes:
        if isinstance(node, PipelineNode):
            outer = axes[node.id]
            prefix = node.id + PATH_SEPARATOR
            found[node.id] = tuple(n for n in order(node.graph) if flat[prefix + n][: len(outer)] != outer)
    return found


def grouping_issues(graph: Graph, entities: Collection[str]) -> list[GraphIssue]:
    """Return an `unknown_grouping_key` issue for each node, at any level, whose `over` is not one of `entities`."""
    return [
        GraphIssue(
            code="unknown_grouping_key",
            node=path,
            port=None,
            message=f"node {path!r} groups over {node.over!r}; the dataset's entities are {sorted(entities)}",
        )
        for path, node in walk(graph)
        if node.over is not None and node.over not in entities
    ]
