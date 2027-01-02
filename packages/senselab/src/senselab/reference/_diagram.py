"""The diagrams of a pipeline: of its graph, and of the provenance of one run, with a plain name for each step."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from senselab_core.kernel.graph import Graph
from senselab_core.runtime.execution.ancestry import EntryNode, SourceNode, UnrecordedNode
from senselab_core.runtime.execution.results import Output, ResultSet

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

    def of(reference: object) -> str:
        text = str(reference)
        return box[names[text if text.startswith("input.") else text.split(".", 1)[0]]]

    arrows: dict[tuple[str, str], str] = {}
    for edge in graph.edges:
        if (joined := (of(edge.source), of(edge.target))) and joined[0] != joined[1]:
            arrows[joined] = f"|{EACH}|" if edge.kind == "map" else arrows.get(joined, "")
    arrows |= {(of(source), box[names[f"output.{port}"]]): "" for port, source in graph.outputs.items()}
    return _drawn(f"The steps of {title}", box, _ends(names, places), arrows)


def _ends(names: Mapping[str, str], places: Sequence[str]) -> set[str]:
    """Return the names of the inputs and outputs among `places`."""
    return {names[p] for p in places if p.startswith(("input.", "output."))}


def _drawn(
    title: str,
    box: Mapping[str, str],
    ends: set[str],
    arrows: dict[tuple[str, str], str],
    under: Mapping[str, Sequence[str]] | None = None,
) -> str:
    """Return the flowchart of the boxes `box`, name to key, those in `ends` rounded, with `under` a name its lines."""
    drawn = []
    for name, key in box.items():
        said = "<br/>".join([name, *(under or {}).get(name, ())])
        drawn.append(f'  {key}(["{said}"])' if name in ends else f'  {key}["{said}"]')
    lines = [f"  {start} -->{said} {end}" for (start, end), said in _needed(arrows).items()]
    return "\n".join(["flowchart TB", f"  accTitle: {title}", *drawn, *lines])


_INPUT = re.compile(r"input '(\w+)' of record .*", re.DOTALL)
"""How a lineage names an input of the run."""


def provenance(results: ResultSet) -> dict[str, Any]:
    """Return how the outputs of a run came to be, from its lineage, in a form JSON holds.

    `steps` has, by the id of a step in the pipeline, its `task`, its `model` or None, and `runs`, how often it ran.
    `arrows` are pairs of places, as `flowchart` names them: what gave a value, and what read it or is that output.

    Raises:
        ValueError: some of what was read is not recorded.
    """
    ran: dict[str, set[tuple[int, ...]]] = {}
    steps: dict[str, dict[str, Any]] = {}
    arrows: dict[tuple[str, str], None] = {}
    made = [(name, record.id) for record, given in results if isinstance(given, Output) for name in given.outputs]
    for output, record_id in [*made, *((name, None) for name in results.shared)]:
        nodes = results.lineage(output, record_id).nodes
        places: list[str | None] = []
        for node in nodes:
            if isinstance(node, UnrecordedNode):
                raise ValueError(f"what made {output!r} is not all recorded: {node.reason}")
            given_as = _INPUT.fullmatch(node.name or "") if isinstance(node, SourceNode) else None
            if isinstance(node, EntryNode):
                places.append(None if node.asked is None else node.asked[0])
            else:
                places.append(given_as and f"input.{given_as[1]}")
        for place, node in zip(places, nodes, strict=True):
            if place is None or not isinstance(node, EntryNode) or node.asked is None:
                continue
            ran.setdefault(place, set()).add(node.asked[1])
            model = node.call.model
            steps[place] = {"task": node.call.task, "model": None if model is None else model.id}
            arrows |= {(start, place): None for e in node.inputs if (start := places[e.node]) is not None}
        if places[0] is not None:
            arrows[places[0], f"output.{output}"] = None
    return {
        "steps": {place: {**step, "runs": len(ran[place])} for place, step in steps.items()},
        "arrows": [list(arrow) for arrow in arrows],
    }


def ran_flowchart(made: Mapping[str, Any], names: Mapping[str, str], title: str) -> str:
    """Return `made`, as `provenance` gives it, as a Mermaid flowchart with the boxes `flowchart` draws for `names`.

    A box has the tools that ran under its name, each with its model and how often it ran. A step that did not run
    has no box.

    Raises:
        ValueError: `names` lacks a place of the run.
    """
    pairs = [(str(start), str(end)) for start, end in made["arrows"]]
    present = {place for pair in pairs for place in pair} | set(made["steps"])
    if missing := sorted(present - set(names)):
        raise ValueError(f"the diagram of a run of {title} has no name for {missing}")
    places = [place for place in names if place in present]
    box = {name: f"s{n}" for n, name in enumerate(dict.fromkeys(names[p] for p in places))}
    under: dict[str, list[str]] = {}
    for place in places:
        if (step := made["steps"].get(place)) is None:
            continue
        times = "" if (runs := int(step["runs"])) == 1 else f", {runs} times"
        lines = [f"<small>{_named(str(step['task']))}{times}</small>"]
        if step["model"] is not None:
            lines.append(f"<small>{_named(str(step['model']))}</small>")
        said = under.setdefault(names[place], [])
        said += [line for line in lines if line not in said]
    order = {place: n for n, place in enumerate(names)}
    pairs.sort(key=lambda pair: (order[pair[1]], order[pair[0]]))
    arrows = {(box[names[a]], box[names[b]]): "" for a, b in pairs if names[a] != names[b]}
    return _drawn(f"What one run of {title} did", box, _ends(names, places), arrows, under)


def _named(model: str) -> str:
    """Return the last part of a model's id or a task's name, without what would end a label."""
    return re.sub(r"[^\w.+-]", "", model.rstrip("/").rsplit("/", 1)[-1])
