"""A loop round's node paths over a `LeafGraph`: round `k` of loop body leaf `<loop>/<node>` is `<loop>/r<k>/<node>`."""

import re

from senselab_core.kernel.graph import PATH_SEPARATOR, LeafEdge, LeafGraph, split

ROUND = re.compile(r"^r(0|[1-9][0-9]*)$")
"""A loop round's path segment, `r<k>`: pydra's name of the round's node."""


def round_of(graph: LeafGraph, path: str) -> tuple[str, int | None]:
    """Return the leaf of `path` and its loop round: `<loop>/r<k>/<node>` is leaf `<loop>/<node>` in round `k`."""
    loop, _, rest = path.partition(PATH_SEPARATOR)
    segment, _, inner = rest.partition(PATH_SEPARATOR)
    if loop in graph.loops and inner and ROUND.match(segment):
        return f"{loop}{PATH_SEPARATOR}{inner}", int(segment[1:])
    return path, None


def loop_round(graph: LeafGraph, path: str) -> int | None:
    """Return the round a loop's own path (`<loop>`, its first) or a round's (`<loop>/r<k>`) is; None for another."""
    loop, _, segment = path.partition(PATH_SEPARATOR)
    if loop not in graph.loops or (segment and not ROUND.match(segment)):
        return None
    return int(segment[1:]) if segment else 0


def at_round(leaf: str, k: int) -> str:
    """Return the path of loop body leaf `leaf` (`<loop>/<node>`) in round `k`: `<loop>/r<k>/<node>`."""
    loop, _, inner = leaf.partition(PATH_SEPARATOR)
    return f"{loop}{PATH_SEPARATOR}r{k}{PATH_SEPARATOR}{inner}"


def edges_into(graph: LeafGraph, path: str) -> list[LeafEdge]:
    """Return the edges into node `path`, a leaf or a loop round's: after the first round, its carried edges."""
    leaf, k = round_of(graph, path)
    edges = [e for e in graph.edges if split(e.target)[0] == leaf]
    if not k:
        return edges
    carried = [e for e in graph.loops[leaf.split(PATH_SEPARATOR, 1)[0]] if split(e.target)[0] == leaf]
    ports = {split(e.target)[1] for e in carried}
    return [e for e in edges if split(e.target)[1] not in ports] + carried
