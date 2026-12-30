"""Pipelines in pipelines, and inputs in lists: each form gives the values and keys of the same steps written flat."""

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from elements_fixture import BOTH, COUNTED, GATE, HEAR, JOIN, LISTED, PARTS, STEP, TAG, TITLE, packaged_here
from routes_fixture import branch, edge, task
from runs_fixture import run_served
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Graph
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.planner import plan
from senselab_core.testing.pools import POOL_PROFILE

pytestmark = pytest.mark.contract

SPANS = ["b,c", "", "d,e,f"]
"""Each record's list: two items, none, and three."""
ANSWERS = ["yes,no", "", "no,no"]
"""Each record's list: two items, one empty text, and two equal items that another record holds too."""


@pytest.fixture(autouse=True)
def packaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The plans read the element tasks' registry; the cache is here."""
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    with packaged_here():
        yield


def _edges(*wires: str) -> list[dict[str, Any]]:
    """Return the edges `source kind target` of `wires`, `collect` ones in the order of each port."""
    found: list[dict[str, Any]] = []
    for source, kind, target in map(str.split, wires):
        taken = sum(e["target"] == target for e in found)
        found.append(edge(source, target, kind) | ({"position": taken} if kind == "collect" else {}))
    return found


def _pipeline(name: str, inputs: Mapping[str, str], nodes: Sequence[Any], wires: Sequence[str], out: str) -> Any:  # noqa: ANN401 - a graph document
    graph = {"inputs": inputs, "nodes": nodes, "edges": _edges(*wires), "outputs": {"value": out}}
    return {"id": name, "kind": "pipeline", "graph": graph}


TWO = ["input.i plain b.left", "input.a plain b.right"]
"""The wires of a pipeline whose step `b` reads its inputs `i` and `a`."""


def _run(nodes: Sequence[Any], wires: Sequence[str], rows: Sequence[str], root: Path) -> tuple[Any, Any]:
    """Run the nodes over records whose `x` is each of `rows`; return each node's values and keys, by element."""
    graph = Graph.model_validate({"inputs": {"x": "list[json]"}, "nodes": nodes, "edges": _edges(*wires)})
    records = RecordSet([Record(id=f"r{i}", inputs={"x": ValueInput(value=x)}) for i, x in enumerate(rows)])
    outcome, values, _ = run_served(plan(graph, records, config=RunConfig(), execution=POOL_PROFILE), root)
    assert outcome.done, outcome
    return values, {n: {r.job.element: r.key_digest for r in refs} for n, refs in outcome.results.items()}


ITEM = _pipeline(
    "q",
    {"item": "Audio", "about": "json"},
    [task("h", HEAR), task("k", TAG), task("b", BOTH)],
    [
        "input.item plain h.audio",
        "input.item plain k.segment",
        "input.about plain k.label",
        "h.value plain b.left",
        "k.value plain b.right",
    ],
    "b.value",
)
"""One item of a list, read by two steps, beside a value for all items."""
SHAPES: dict[str, tuple[Any, Any, Any, Any]] = {
    "three-deep": (
        [
            _pipeline(
                "p",
                {"x": "json"},
                [
                    _pipeline(
                        "q",
                        {"x": "json"},
                        [_pipeline("r", {"x": "json"}, [task("t", TITLE)], ["input.x plain t.title"], "t.value")],
                        ["input.x plain r.x"],
                        "r.value",
                    ),
                    task("u", BOTH),
                ],
                ["input.x plain q.x", "q.value plain u.left", "input.x plain u.right"],
                "u.value",
            )
        ],
        ["input.x map p.x"],
        [task("t", TITLE), task("u", BOTH)],
        ["input.x map t.title", "t.value plain u.left", "input.x map u.right"],
    ),
    "items-in-a-pipeline": (
        [
            _pipeline(
                "p",
                {"x": "json"},
                [task("c", COUNTED), ITEM, task("j", LISTED)],
                [
                    "input.x plain c.counted",
                    "c.segments map q.item",
                    "c.value plain q.about",
                    "q.value gather j.values",
                    "c.value plain j.label",
                ],
                "j.value",
            )
        ],
        ["input.x map p.x"],
        [task("c", COUNTED), task("h", HEAR), task("k", TAG), task("b", BOTH), task("j", LISTED)],
        [
            "input.x map c.counted",
            "c.segments map h.audio",
            "c.segments map k.segment",
            "c.value plain k.label",
            "h.value plain b.left",
            "k.value plain b.right",
            "b.value gather j.values",
            "c.value plain j.label",
        ],
    ),
}
"""Each form as nested nodes and wires, then the same steps flat."""


@pytest.mark.parametrize("shape", list(SHAPES))
def test_a_nested_form_gives_what_its_steps_give_flat(shape: str, tmp_path: Path) -> None:
    """Every step has the values and keys it has in one graph, record by record and item by item."""
    nodes, wires, flat_nodes, flat_wires = SHAPES[shape]
    values, keys = _run(nodes, wires, SPANS, tmp_path / "nested")
    flat_values, flat_keys = _run(flat_nodes, flat_wires, SPANS, tmp_path / "flat")
    assert {n.rsplit("/", 1)[-1]: v for n, v in values.items()} == flat_values
    assert {n.rsplit("/", 1)[-1]: k for n, k in keys.items()} == flat_keys


def _per_item(name: str, nodes: Sequence[Any], wires: Sequence[str], *for_all: str, before: Sequence[Any] = ()) -> Any:  # noqa: ANN401 - nodes and wires
    """Return the nodes and wires that run pipeline `q` of `nodes` on each part of a record, and gather its results.

    `for_all` are the wires of what `q` takes beside its item `i`, and `before` the nodes they start at.
    """
    inputs = {"i": "json", **({"a": "json"} if for_all else {})}
    held = [task("c", PARTS), *before, _pipeline("q", inputs, nodes, wires, name), task("j", JOIN)]
    return held, ["input.x plain c.parts", "c.answers map q.i", *for_all, "q.value gather j.values"]


PER_ITEM: dict[str, tuple[Any, list[str]]] = {
    "one-item-on-two-ports": (
        _per_item("b.value", [task("b", BOTH)], ["input.i plain b.left", "input.i plain b.right"]),
        ["yes&yes+no&no", "&", "no&no+no&no"],
    ),
    "one-item-twice-in-a-list": (
        _per_item(
            "l.value",
            [task("t", TITLE), task("l", JOIN)],
            [
                "input.i plain t.title",
                "input.i collect l.values",
                "t.value collect l.values",
                "input.i collect l.values",
            ],
        ),
        ["yes+t:yes+yes+no+t:no+no", "+t:+", "no+t:no+no+no+t:no+no"],
    ),
    "a-value-for-all-in-a-list": (
        _per_item(
            "l.value",
            [task("t", TITLE), task("l", JOIN)],
            ["input.i plain t.title", "t.value collect l.values", "input.a collect l.values"],
            "input.x plain s.title",
            "s.value plain q.a",
            before=[task("s", TITLE)],
        ),
        ["t:yes+t:yes,no+t:no+t:yes,no", "t:+t:", "t:no+t:no,no+t:no+t:no,no"],
    ),
    "a-step-for-all-beside-steps-per-item": (
        _per_item(
            "k.value",
            [task("t", TITLE), task("h", BOTH), task("k", BOTH)],
            [
                "input.a plain t.title",
                "input.i plain h.left",
                "t.value plain h.right",
                "input.a plain k.left",
                "h.value plain k.right",
            ],
            "input.x plain q.a",
        ),
        ["yes,no&yes&t:yes,no+yes,no&no&t:yes,no", "&&t:", "no,no&no&t:no,no+no,no&no&t:no,no"],
    ),
}
"""What pipeline `q` does with an item, and what each record of `ANSWERS` gives."""


@pytest.mark.parametrize("held", ["at-the-root", "in-a-pipeline"])
@pytest.mark.parametrize("shape", list(PER_ITEM))
def test_an_item_is_paired_with_itself_and_with_what_all_items_take(shape: str, held: str, tmp_path: Path) -> None:
    """A pipeline per item reads its item on several ports or in a list, beside a value for all items."""
    (nodes, wires), expected = PER_ITEM[shape]
    if held == "in-a-pipeline":
        nodes, wires = [_pipeline("p", {"x": "json"}, nodes, wires, "j.value")], ["input.x map p.x"]
    else:
        wires = [w.replace("input.x plain", "input.x map") for w in wires]
    values, _ = _run(nodes, wires, ANSWERS, tmp_path / "store")
    [joined] = [v for n, v in values.items() if n.rsplit("/", 1)[-1] == "j"]
    assert joined == {(i,): v for i, v in enumerate(expected)}


def test_a_list_made_and_gathered_in_a_pipeline_pairs_with_its_input(tmp_path: Path) -> None:
    """A second step on each item of a list made in the pipeline takes the pipeline's own input for all items."""
    nodes = [task("c", PARTS), task("t", TITLE), task("u", BOTH), task("j", JOIN)]
    wires = [
        "input.i plain c.parts",
        "c.answers map t.title",
        "t.value plain u.left",
        "input.i plain u.right",
        "u.value gather j.values",
    ]
    values, _ = _run([_pipeline("q", {"i": "json"}, nodes, wires, "j.value")], ["input.x map q.i"], ANSWERS, tmp_path)
    assert values["q/j"] == {(0,): "t:yes&yes,no+t:no&yes,no", (1,): "t:&", (2,): "t:no&no,no+t:no&no,no"}


def test_a_second_round_over_the_items_reads_what_the_first_gathered(tmp_path: Path) -> None:
    """Items are read, gathered, read again beside what was gathered, and gathered once more, an empty list too."""
    nodes = [task("c", COUNTED), task("h", HEAR), task("j", JOIN), task("t", TAG), task("u", TITLE), task("l", JOIN)]
    wires = [
        "input.x map c.counted",
        "c.segments map h.audio",
        "h.value gather j.values",
        "c.segments map t.segment",
        "j.value plain t.label",
        "t.value plain u.title",
        "u.value gather l.values",
    ]
    values, _ = _run(nodes, wires, SPANS, tmp_path)
    heard = values["j"]
    assert heard[(1,)] == values["l"][(1,)] == ""
    for row in (0, 2):
        items = heard[(row,)].split("+")
        assert values["l"][(row,)] == "+".join(f"t:{heard[(row,)]}/{item}" for item in items)


def _route(yes: Any) -> dict[str, Any]:  # noqa: ANN401 - a graph document
    """Return route `r` on `g.ok`: `yes`, or else `o`."""
    cases = [{"id": "yes", "when": "g.ok", "graph": yes}]
    return {"id": "r", "kind": "route", "cases": cases, "otherwise": branch("o", TITLE, "title")}


ROUTED = ["input.x map g.answer", "input.x map r.title"]


def test_a_step_after_a_route_runs_beside_another_step(tmp_path: Path) -> None:
    """A node reads a step after a route and a step outside it, record by record."""
    nodes = [task("g", GATE), _route(branch("a", TITLE, "title")), task("k", TITLE), task("s", TITLE), task("b", BOTH)]
    wires = [*ROUTED, "r.value plain k.title", "input.x map s.title", "k.value plain b.left", "s.value plain b.right"]
    values, _ = _run(nodes, wires, ["yes", "no"], tmp_path)
    assert values["b"] == {(0,): "t:t:yes&t:yes", (1,): "t:t:no&t:no"}


def test_a_pipeline_reads_a_route_and_a_route_holds_a_pipeline(tmp_path: Path) -> None:
    """The output of a route's pipeline is an input of the pipeline after it, beside another."""
    steps = ["input.y plain a.title", "a.value plain z.title"]
    two = _pipeline(
        "w",
        {"y": "json"},
        [task("a", TITLE), task("z", TITLE)],
        steps,
        "z.value",
    )
    held = _pipeline("_", {"title": "json"}, [two], ["input.title plain w.y"], "w.value")["graph"]
    after = _pipeline("q", {"i": "json", "a": "json"}, [task("b", BOTH)], TWO, "b.value")
    nodes, wires = [task("g", GATE), _route(held), after], [*ROUTED, "r.value plain q.i", "input.x map q.a"]
    values, _ = _run(nodes, wires, ["yes", "no"], tmp_path)
    assert values["q/b"] == {(0,): "t:t:yes&yes", (1,): "t:no&no"}


def test_a_loop_holds_a_pipeline(tmp_path: Path) -> None:
    """A loop's body is a pipeline that holds one: each round runs its steps, as the body written flat does."""
    inner = _pipeline("w", {"step": "json"}, [task("s", STEP)], ["input.step plain s.step"], "s.value")
    inner["graph"]["outputs"]["done"] = "s.done"
    body = _pipeline("_", {"step": "json"}, [inner], ["input.step plain w.step"], "w.value")["graph"]
    body["outputs"]["done"] = "w.done"
    flat = _pipeline("_", {"step": "json"}, [task("s", STEP)], ["input.step plain s.step"], "s.value")["graph"]
    flat["outputs"]["done"] = "s.done"
    ends = []
    for name, held in {"nested": body, "flat": flat}.items():
        loop = {"id": "l", "kind": "loop", "body": held, "until": "done", "carry": {"step": "value"}}
        values, keys = _run(
            [loop, task("k", TITLE)], ["input.x map l.step", "l.value plain k.title"], ["0|u3", "0|u1"], tmp_path / name
        )
        ends.append((values["k"], keys["k"]))
    assert ends[0] == ends[1]


def test_items_of_two_lists_are_not_paired() -> None:
    """A pipeline given an item of each of two lists is refused, and the message names both lists."""
    pair = _pipeline("q", {"i": "json", "a": "json"}, [task("b", BOTH)], TWO, "b.value")
    wires = ["input.x map c.parts", "input.x map d.parts", "c.answers map q.i", "d.answers map q.a"]
    graph = Graph.model_validate(
        {"inputs": {"x": "list[json]"}, "nodes": [task("c", PARTS), task("d", PARTS), pair], "edges": _edges(*wires)}
    )
    records = RecordSet([Record(id="r", inputs={"x": ValueInput(value="a,b")})])
    with pytest.raises(ValueError, match=r"d\.answers.*c\.answers"):
        plan(graph, records, config=RunConfig(), execution=POOL_PROFILE)
