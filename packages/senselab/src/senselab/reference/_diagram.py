"""The diagram of a pipeline, drawn from its graph with a plain name for each step."""

from collections.abc import Mapping

from senselab_core.kernel.graph import Graph

EACH = "for each piece"
"""What the arrow to a step that runs once per element of a list says."""


def _places(graph: Graph) -> list[str]:
    """Return what a diagram of `graph` names: its inputs, steps, and outputs, in the order they run."""
    return [
        *(f"input.{port}" for port in graph.inputs),
        *(node.id for node in graph.nodes),
        *(f"output.{port}" for port in graph.outputs),
    ]


def _needed(arrows: dict[tuple[str, str], str]) -> dict[tuple[str, str], str]:
    """Return `arrows` without each that a longer way joins, as from A to C beside A to B to C."""
    after: dict[str, set[str]] = {}
    for start, end in arrows:
        after.setdefault(start, set()).add(end)

    def reaches(start: str, goal: str) -> bool:
        return any(step == goal or reaches(step, goal) for step in after.get(start, ()))

    return {
        (start, end): said
        for (start, end), said in arrows.items()
        if not any(reaches(step, end) for step in after[start] if step != end)
    }


def flowchart(graph: Graph, names: Mapping[str, str], title: str) -> str:
    """Return `graph` as a Mermaid flowchart titled `title`, each input, step, and output called as `names` says.

    Places of one name are one box, and inputs and outputs are rounded. An arrow joins two boxes once, and is left out
    where a longer way joins them: the pipeline's listing has every wire.

    Raises:
        ValueError: `names` lacks a place of the graph, has one the graph does not have, or has a double quote.
    """
    places = _places(graph)
    if set(places) != set(names):
        raise ValueError(
            f"the diagram of {title} has no name for {sorted(set(places) - set(names))} "
            f"and names {sorted(set(names) - set(places))}, which the pipeline does not have"
        )
    if quoted := [name for name in names.values() if '"' in name]:
        raise ValueError(f"the diagram of {title} has a double quote in {quoted}")
    box = {name: f"s{n}" for n, name in enumerate(dict.fromkeys(names[p] for p in places))}
    ends = {names[p] for p in places if p.startswith(("input.", "output."))}
    drawn = [f'  {key}(["{name}"])' if name in ends else f'  {key}["{name}"]' for name, key in box.items()]

    def of(reference: object) -> str:
        text = str(reference)
        return box[names[text if text.startswith("input.") else text.split(".", 1)[0]]]

    arrows: dict[tuple[str, str], str] = {}
    for edge in graph.edges:
        if (joined := (of(edge.source), of(edge.target))) and joined[0] != joined[1]:
            arrows[joined] = f"|{EACH}|" if edge.kind == "map" else arrows.get(joined, "")
    arrows |= {(of(source), box[names[f"output.{port}"]]): "" for port, source in graph.outputs.items()}
    lines = [f"  {start} -->{said} {end}" for (start, end), said in _needed(arrows).items()]
    return "\n".join(["flowchart TB", f"  accTitle: The steps of {title}", *drawn, *lines])
