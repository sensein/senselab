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

pytestmark = [pytest.mark.contract, pytest.mark.filterwarnings("ignore::UserWarning")]

ROWS = [0, 1]
LENGTHS = {0: 2, 1: 3}
"""The items of each record: unequal, so only a partial node can index them."""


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


Row = python.define(_row, version="1", name="Row")
Items = python.define(_items, version="1", name="Items")
Side = python.define(_side, version="1", name="Side")
Inc = python.define(_inc, version="1", name="Inc")
Add = python.define(_add, version="1", name="Add")
Gathered = python.define(_gathered, version="1", name="Gathered")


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


def _z(driven: Driven) -> dict[Any, int]:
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
    z = workflow.add(Add(v=b.out, s=e.out), name="z")
    return z.out


def test_gather_over_elements_is_per_record_in_item_order(tmp_path: Path) -> None:
    """A gather of an element split combined over its element field holds each record's items in item order."""
    gathered = drive(workflow.define(_gather, version="1", outputs=["out"], name="Gather")(rows=ROWS), _store(tmp_path))
    assert not gathered.graph.entries
    assert {k: o.out for k, o in gathered.outputs("g").items()} == {(r,): [v + 1 for v in _items(r)] for r in ROWS}
    assert gathered.reads[("g", (1,))] == {"xs": [("b", (1, i)) for i in range(LENGTHS[1])]}


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G-23: a partial node refuses a per-record side input")
def test_element_split_with_record_bound_side_input(tmp_path: Path) -> None:
    """Each element of an element split also reads its own record's value of a per-record node."""
    driven = _run(tmp_path, lambda items, side, **_: Add(s=side.out).split("v", v=items.out))
    assert not driven.graph.entries
    assert _z(driven) == {(r, i): v + _side(r) for (r, i), v in _expected().items()}


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G-23: a partial node refuses its records node as input")
def test_element_split_reads_its_record(tmp_path: Path) -> None:
    """Each element of an element split also reads the record node it descends from."""
    driven = _run(tmp_path, lambda rec, items, **_: Add(s=rec.out).split("v", v=items.out))
    assert not driven.graph.entries
    assert _z(driven) == {(r, i): v + r for (r, i), v in _expected().items()}


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G-24: a per-element input into an element split")
def test_plain_input_from_per_element_node_into_element_split(tmp_path: Path) -> None:
    """An element split reading a per-element node pairs element `(row, item)` with that node's same element."""
    driven = _run(tmp_path, lambda items, e, **_: Add(s=e.out).split("v", v=items.out))
    assert not driven.graph.entries
    assert _z(driven) == {(r, i): 2 * v + 1 for (r, i), v in _expected().items()}


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G-24: sibling element nodes combine as a product")
def test_sibling_element_nodes_zip_not_product(tmp_path: Path) -> None:
    """A node reading two element nodes of one split has one element per item, each pairing the same item."""
    driven = drive(
        workflow.define(_siblings, version="1", outputs=["out"], name="Siblings")(rows=ROWS), _store(tmp_path)
    )
    assert not driven.graph.entries
    assert len(driven.outputs("z")) == len(_expected())
