"""The one-element read: an element job reads its item of a stored list output, and only that item is decoded."""

from collections.abc import Iterator, Mapping

import pytest
from backends.elements_backend_fixture import segment
from elements_fixture import HEAR, SPLIT, packaged_here
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.identity import EXACT_SLICE
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.call import RunConfig, bind_input
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.executor import Admission, JobRef, PlanFragment, ResultRef
from senselab_core.runtime.execution.fragments import fragment_jobs, node_fragment
from senselab_core.runtime.execution.job import resolved
from senselab_core.runtime.planner import Plan, plan

LETTERS = "abc"
UNDECODABLE = {"format": "undecodable@1.0"}
"""A stored element no reader can decode: reading it fails the job."""


@pytest.fixture(autouse=True)
def packaged() -> Iterator[None]:
    """Fragments read the element tasks' registry."""
    with packaged_here():
        yield


def _placed() -> Plan:
    graph = Graph(
        inputs={"spans": "list[json]"},
        nodes=(
            TaskNode(id="split", task=SPLIT.name, task_version="1"),
            TaskNode(id="hear", task=HEAR.name, task_version="1"),
        ),
        edges=(
            Edge(source="input.spans", target="split.spans", kind="map"),
            Edge(source="split.segments", target="hear.audio", kind="map"),
        ),
    )
    records = RecordSet([Record(id="r0", inputs={"spans": ValueInput(value=",".join(LETTERS))})])
    return plan(graph, records, config=RunConfig())


def _split_result(placed: Plan) -> ResultRef:
    identities = tuple(bind_input("x", "Audio", segment(letter, i))[0] for i, letter in enumerate(LETTERS))
    return ResultRef(
        job=JobRef(plan_hash=placed.hash, node="split", element=(0,)),
        key_digest="1" * 64,
        output_identity="output:" + "2" * 64,
        port_identities={"segments": "content:" + "3" * 64},
        port_hashers={"segments": EXACT_SLICE},
        element_identities={"segments": identities},
        element_hashers={"segments": (EXACT_SLICE,) * len(identities)},
    )


def _fragment(placed: Plan) -> PlanFragment:
    admission = Admission(id="a", plan_hash=placed.hash)
    return node_fragment(placed, admission, "hear", upstream={"split": [_split_result(placed)]})


@pytest.mark.contract
def test_worker_reads_one_element_without_decoding_the_list() -> None:
    """The job of item 1 reads its entry once and decodes item 1 alone; the other items are never decoded."""
    placed = _placed()
    fragment = _fragment(placed)
    jobs, _ = fragment_jobs(fragment, placed, {})
    stored = {"segments": [UNDECODABLE, wire_form(segment(LETTERS[1], 1)), UNDECODABLE]}
    reads: list[tuple[str, str]] = []

    def read(key: str, outputs: str) -> Mapping[str, object]:
        reads.append((key, outputs))
        return stored

    job, failure = resolved(jobs[1], read)
    assert [j.ref.element for j in jobs] == [(0, 0), (0, 1), (0, 2)]
    assert failure is None and reads == [("1" * 64, "output:" + "2" * 64)]
    assert bind_input("x", "Audio", job.values["audio"])[0] == fragment.inputs[1]["audio"]


@pytest.mark.contract
def test_fragment_refuses_element_with_other_identity() -> None:
    """A fragment whose input names another identity than the element its read names is refused."""
    placed = _placed()
    form = _fragment(placed).model_dump(mode="json")
    assert [r["audio"][0]["item"] for r in form["reads"]] == [0, 1, 2]
    form["inputs"][1]["audio"] = form["inputs"][0]["audio"]
    with pytest.raises(ValueError, match="is not the identity of the values it reads"):
        PlanFragment.model_validate(form)
