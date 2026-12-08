"""The element shapes senselab compiles, run through the vendored pydra's `GraphRunner` by an external driver.

Records are a `rec` node split over rows; `items` gives each record a list of a different length, so an element
split over it is a partial node keyed `(row, item)`. A probe pydra satisfies passes; one it lacks is a strict xfail
naming its gap.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydra_probe_fixture import Driven, drive
from senselab_core.runtime.execution.runner import SenselabStore
from senselab_core.vendor.pydra.compose import python, workflow
from senselab_core.vendor.pydra.engine.state import PydraStateError

pytestmark = [pytest.mark.contract, pytest.mark.filterwarnings("ignore::UserWarning")]

ROWS = [0, 1]
LENGTHS = {0: 2, 1: 3}
"""The items of each record: unequal, so only a partial node can index them."""
STATE_ERROR = f"{PydraStateError.__module__}.{PydraStateError.__qualname__}"
"""How an entry names a state refusal."""


def _row(row: int) -> int:
    return row


def _items(row: int) -> list[int]:
    return [10 * row + i for i in range(LENGTHS[row])]


def _side(row: int) -> int:
    return 1000 * (row + 1)


def _inc(v: int) -> int:
    return v + 1


def _add(v: int, s: int) -> int:
    return v + s


def _gathered(xs: list[int]) -> list[int]:
    return list(xs)


def _shifted(xs: list[int], s: int) -> list[int]:
    return [x + s for x in xs]


Row = python.define(_row, version="1", name="Row")
Items = python.define(_items, version="1", name="Items")
Side = python.define(_side, version="1", name="Side")
Inc = python.define(_inc, version="1", name="Inc")
Add = python.define(_add, version="1", name="Add")
Gathered = python.define(_gathered, version="1", name="Gathered")
Shifted = python.define(_shifted, version="1", name="Shifted")


def _expected() -> dict[tuple[int, int], int]:
    """Each item by its element `(row, item)`."""
    return {(r, i): v for r in ROWS for i, v in enumerate(_items(r))}


def _run(tmp_path: Path, build: Callable[..., Any]) -> Driven:
    """Drive a workflow of `rec`, `items`, `side`, the element node `e`, and `z = build(nodes)`."""

    def shape(rows: list[int]) -> Any:  # noqa: ANN401 - a lazy output
        rec = workflow.add(Row().split(row=rows), name="rec")
        items = workflow.add(Items(row=rec.out), name="items")
        side = workflow.add(Side(row=rec.out), name="side")
        e = workflow.add(Inc().split("v", v=items.out), name="e")
        z = workflow.add(build(rec=rec, items=items, side=side, e=e), name="z")
        return z.out

    return drive(workflow.define(shape, version="1", outputs=["out"], name="Shape")(rows=ROWS), _store(tmp_path))


def _store(tmp_path: Path) -> SenselabStore:
    return SenselabStore(tmp_path / "records")


def _z(driven: Driven) -> dict[Any, Any]:
    """Each `z` element's value, after raising any state refusal the runner recorded as `PydraStateError`."""
    refusals = [e.message for e in driven.graph.entries if e.exception_type == STATE_ERROR]
    if refusals:
        raise PydraStateError(refusals[0])
    assert not driven.graph.entries
    return {k: o.out for k, o in driven.outputs("z").items()}


def _gather(rows: list[int]) -> Any:  # noqa: ANN401 - a lazy output
    rec = workflow.add(Row().split(row=rows), name="rec")
    items = workflow.add(Items(row=rec.out), name="items")
    b = workflow.add(Inc().split("v", v=items.out).combine("v"), name="b")
    g = workflow.add(Gathered(xs=b.out), name="g")
    return g.out


def _siblings(rows: list[int]) -> Any:  # noqa: ANN401 - a lazy output
    rec = workflow.add(Row().split(row=rows), name="rec")
    items = workflow.add(Items(row=rec.out), name="items")
    b = workflow.add(Inc().split("v", v=items.out), name="b")
    e = workflow.add(Inc().split("v", v=items.out), name="e")
    z = workflow.add(Add(v=b.out, s=e.out).split(("_b", "_e")), name="z")
    return z.out


def test_gather_over_elements_is_per_record_in_item_order(tmp_path: Path) -> None:
    """A gather of an element split combined over its element field holds each record's items in item order."""
    gathered = drive(workflow.define(_gather, version="1", outputs=["out"], name="Gather")(rows=ROWS), _store(tmp_path))
    assert not gathered.graph.entries
    assert {k: o.out for k, o in gathered.outputs("g").items()} == {(r,): [v + 1 for v in _items(r)] for r in ROWS}
    assert gathered.reads[("g", (1,))] == {"xs": [("b", (1, i)) for i in range(LENGTHS[1])]}


def _side_reads(driven: Driven) -> dict[Any, list[tuple[str, Any]]]:
    """What each `z` element read through its input `s`."""
    return {k[1]: r["s"] for k, r in driven.reads.items() if k[0] == "z"}


@pytest.mark.xfail(strict=True, raises=PydraStateError, reason="G-23: no splitter pairs a per-record node by key")
def test_element_split_with_record_bound_side_input(tmp_path: Path) -> None:
    """An element split paired with a per-record node reads that node's value for its own record."""
    driven = _run(tmp_path, lambda items, side, **_: Add(s=side.out).split(("_side", "v"), v=items.out))
    assert _z(driven) == {(r, i): v + _side(r) for (r, i), v in _expected().items()}
    assert _side_reads(driven) == {(r, i): [("side", r)] for r, i in _expected()}


@pytest.mark.xfail(strict=True, raises=PydraStateError, reason="G-23: no splitter pairs the records node by key")
def test_element_split_reads_its_record(tmp_path: Path) -> None:
    """An element split paired with the records node it descends from reads its own record."""
    driven = _run(tmp_path, lambda rec, items, **_: Add(s=rec.out).split(("_rec", "v"), v=items.out))
    assert _z(driven) == {(r, i): v + r for (r, i), v in _expected().items()}
    assert _side_reads(driven) == {(r, i): [("rec", r)] for r, i in _expected()}


@pytest.mark.xfail(strict=True, raises=PydraStateError, reason="G-24: no splitter pairs a per-element input by key")
def test_plain_input_from_per_element_node_into_element_split(tmp_path: Path) -> None:
    """An element split zipped with a per-element node's state pairs element `(row, item)` with its same element."""
    driven = _run(tmp_path, lambda items, e, **_: Add(s=e.out).split(("_e", "v"), v=items.out))
    assert _z(driven) == {(r, i): 2 * v + 1 for (r, i), v in _expected().items()}
    assert _side_reads(driven) == {k: [("e", k)] for k in _expected()}


@pytest.mark.xfail(strict=True, raises=PydraStateError, reason="G-24: the zip of two element nodes is refused")
def test_sibling_element_nodes_zip_by_element(tmp_path: Path) -> None:
    """A node zipping two element nodes of one split has one element per item, each pairing the same item."""
    driven = drive(
        workflow.define(_siblings, version="1", outputs=["out"], name="Siblings")(rows=ROWS), _store(tmp_path)
    )
    assert _z(driven) == {k: 2 * (v + 1) for k, v in _expected().items()}
    assert {k[1]: r for k, r in driven.reads.items() if k[0] == "z"} == {
        k: {"v": [("b", k)], "s": [("e", k)]} for k in _expected()
    }


def _with_record_node(reader: Callable[..., Any]) -> Any:  # noqa: ANN401 - a pydra workflow class
    """A workflow whose `z = reader(e, g, side)`: the element node, its per-record gather and a per-record node."""

    def construct(rows: list[int]) -> Any:  # noqa: ANN401 - a lazy output
        rec = workflow.add(Row().split(row=rows), name="rec")
        items = workflow.add(Items(row=rec.out), name="items")
        side = workflow.add(Side(row=rec.out), name="side")
        e = workflow.add(Inc().split("v", v=items.out), name="e")
        g = workflow.add(Inc().split("v", v=items.out).combine("v"), name="g")
        z = workflow.add(reader(e=e, g=g, side=side), name="z")
        return z.out

    return workflow.define(construct, version="1", outputs=["out"], name="WithRecordNode")


@pytest.mark.xfail(strict=True, raises=PydraStateError, reason="G-24: an element node and a record node do not zip")
def test_element_node_reads_its_record_node(tmp_path: Path) -> None:
    """An element node's state zipped with a per-record node pairs each element with its own record's value."""
    reader = _with_record_node(lambda e, side, **_: Add(v=e.out, s=side.out).split(("_e", "_side")))
    driven = drive(reader(rows=ROWS), _store(tmp_path))
    assert _z(driven) == {(r, i): v + 1 + _side(r) for (r, i), v in _expected().items()}
    assert _side_reads(driven) == {(r, i): [("side", r)] for r, i in _expected()}


@pytest.mark.xfail(strict=True, raises=PydraStateError, reason="G-24: a gather and a record node do not zip")
def test_gather_and_record_node_pair_per_record(tmp_path: Path) -> None:
    """A per-record gather zipped with a per-record node pairs each record's group with that record's value."""
    reader = _with_record_node(lambda g, side, **_: Shifted(xs=g.out, s=side.out).split(("_g", "_side")))
    driven = drive(reader(rows=ROWS), _store(tmp_path))
    assert _z(driven) == {(r,): [v + 1 + _side(r) for v in _items(r)] for r in ROWS}
    assert _side_reads(driven) == {(r,): [("side", r)] for r in ROWS}
