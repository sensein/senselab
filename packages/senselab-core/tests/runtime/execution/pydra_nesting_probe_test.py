"""Nested workflows over an in-memory store (`SenselabStore`), run through the vendored pydra's `GraphRunner`.

A probe pydra satisfies passes; one it lacks is a strict xfail naming its gap.
"""

from pathlib import Path
from typing import Any

import attrs
import pytest
from pydra_probe_fixture import Driven, drive
from senselab_core.runtime.execution.runner import SenselabStore
from senselab_core.vendor.pydra.compose import python, workflow
from senselab_core.vendor.pydra.engine.job import Job
from senselab_core.vendor.pydra.engine.runner import JobErrorEntry, Unrunnable

pytestmark = [pytest.mark.contract, pytest.mark.filterwarnings("ignore::UserWarning")]

FAILING = 13
"""The one input `Inc` refuses."""


def _inc(v: int) -> int:
    if v == FAILING:
        raise ValueError(f"refused {v}")
    return v + 1


Inc = python.define(_inc, version="1", name="Inc")


def _inner(x: int) -> Any:  # noqa: ANN401 - a lazy output
    n = workflow.add(Inc(v=x), name="n")
    return n.out


Inner = workflow.define(_inner, version="1", name="Inner")


def _outer(x: int, xs: list[int]) -> Any:  # noqa: ANN401 - lazy outputs
    p = workflow.add(Inner(x=x), name="p")
    q = workflow.add(Inner(x=x), name="q")
    m = workflow.add(Inner().split(x=xs), name="m")
    return p.out, q.out, m.out


Outer = workflow.define(_outer, version="1", outputs=["p", "q", "m"], name="Outer")
"""`Inner` used twice on `x`, and mapped over `xs`."""


def _downstream(xs: list[int]) -> Any:  # noqa: ANN401 - lazy outputs
    m = workflow.add(Inner().split(x=xs), name="m")
    after = workflow.add(Inc(v=m.out), name="after")
    return m.out, after.out


Downstream = workflow.define(_downstream, version="1", outputs=["m", "after"], name="Downstream")
"""`Inner` mapped over `xs`, each element read by a further `Inc`."""


def _store(tmp_path: Path, name: str = "records") -> SenselabStore:
    return SenselabStore(tmp_path / name)


def _failing(tmp_path: Path) -> Driven:
    return drive(Downstream(xs=[5, FAILING, 7]), _store(tmp_path))


def test_nested_node_keys_equal_standalone(tmp_path: Path) -> None:
    """A nested leaf has the checksum of the same task run alone at the top level."""
    driven = drive(Outer(x=1, xs=[5, 6]), _store(tmp_path))
    alone = drive(Inner(x=1), _store(tmp_path, "alone"))
    [(leaf, _)] = alone.ran
    nested = [j for j, _ in driven.ran if j.name == "n" and j.workflow_path == ("p",)]
    nested += [s.job for s in driven.settled if s.job.name == "n" and s.job.workflow_path == ("p",)]
    assert [j.checksum for j in nested] == [leaf.checksum]


def test_nested_pipeline_reused_across_uses(tmp_path: Path) -> None:
    """Two uses of one nested workflow on equal inputs run its leaf once; the other use is served as its twin."""
    driven = drive(Outer(x=1, xs=[5, 6]), _store(tmp_path))
    used = [j for j, _ in driven.ran if j.workflow_path in {("p",), ("q",)}]
    shared = [s for s in driven.settled if s.job.workflow_path in {("p",), ("q",)}]
    assert len(used) == 1 and [s.how for s in shared] == ["shared"]
    assert driven.graph.done and not driven.graph.entries


def test_mapped_nested_pipeline_elements_have_distinct_checksums(tmp_path: Path) -> None:
    """Each element of a mapped nested workflow has a leaf of its own checksum, under a path naming the element."""
    driven = drive(Outer(x=1, xs=[5, 6, 7]), _store(tmp_path))
    mapped = {j.workflow_path: j for j, _ in driven.ran if j.name == "n" and j.workflow_path[0].startswith("m")}
    assert sorted(mapped) == [("m[0]",), ("m[1]",), ("m[2]",)]
    assert len({j.checksum for j in mapped.values()}) == len(mapped)


def test_nested_leaf_failure_fails_only_its_element(tmp_path: Path) -> None:
    """A leaf failing in one element of a mapped nested workflow blocks that element's reader only."""
    driven = _failing(tmp_path)
    assert [j.workflow_path for j in driven.reported] == [("m[1]",)]
    assert sorted(j.state_index for j, _ in driven.ran if j.name == "after") == [0, 2]
    assert [(u.node, u.index) for u in driven.unrunnable] == [("after", 1)]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G-22: entries hold the root frame's alone")
def test_nested_leaf_failure_has_an_entry(tmp_path: Path) -> None:
    """The failure of a leaf inside a nested workflow is among the runner's entries, under the leaf's name."""
    driven = _failing(tmp_path)
    assert [(e.job_name, e.phase) for e in driven.graph.entries if e.job_name == "n"] == [("n", "run")]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G-22: phase run also marks entries the runner made")
def test_run_entries_are_the_drivers_reports(tmp_path: Path) -> None:
    """Every `run` entry names a job the driver reported failed, so a foreign error is any other entry."""
    driven = _failing(tmp_path)
    assert driven.reported
    reported = {(j.name, j.state_index) for j in driven.reported}
    assert {(e.job_name, e.state_index) for e in driven.graph.entries if e.phase == "run"} <= reported


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="G-22: records name frames by joined strings")
def test_records_carry_a_structured_element_path() -> None:
    """Entries, unrunnable records and jobs name their enclosing workflow elements as a tuple, not a string."""
    assert {"path", "reported"} <= {f.name for f in attrs.fields(JobErrorEntry)}
    assert "path" in {f.name for f in attrs.fields(Unrunnable)}
    assert hasattr(Job, "workflow_elements")
