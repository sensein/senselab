"""The one-element read: an element job reads its item of a stored list output, and only that item is decoded."""

import copy
from collections.abc import Iterator
from pathlib import Path

import pytest
from backends.elements_backend_fixture import segment
from elements_fixture import HEAR, SPLIT, packaged_here
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.identity import EXACT_SLICE
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.call import RunConfig, bind_input
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.executor import (
    EntryAddress,
    FaultRecord,
    JobRef,
    PlanFragment,
    ResultRef,
    UpstreamRef,
)
from senselab_core.runtime.execution.fragments import fragment_jobs, node_fragment, upstream_ref
from senselab_core.runtime.execution.job import read_inputs
from senselab_core.runtime.execution.outputs import OutputTypeMismatch, read_port, value_clocks
from senselab_core.runtime.planner import Plan, plan

BYTES = RunConfig(config=RunConfigFile.load({"identity": {"policy": "bytes"}}))
"""The run config the split's exact element identities were recorded under."""
POLICY = BYTES.identity_policy
LETTERS = "abc"
CHECKSUM = "python-" + "1" * 64
ENTRY = EntryAddress(checksum=CHECKSUM, fingerprint="4" * 64)
"""Where the split's result is stored: its checksum and its context's fingerprint."""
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
    return plan(graph, records, config=BYTES)


def _split_result(placed: Plan) -> ResultRef:
    identities = tuple(bind_input("x", "Audio", segment(letter, i))[0] for i, letter in enumerate(LETTERS))
    return ResultRef(
        job=JobRef(plan_hash=placed.hash, node="split", element=(0,)),
        key_digest=CHECKSUM,
        entry=ENTRY,
        output_identity="output:" + "2" * 64,
        lineage="9" * 64,
        port_identities={"segments": "content:" + "3" * 64},
        port_hashers={"segments": EXACT_SLICE},
        element_identities={"segments": identities},
        element_hashers={"segments": (EXACT_SLICE,) * len(identities)},
        element_clocks={"segments": tuple(value_clocks(segment(letter, i)) for i, letter in enumerate(LETTERS))},
    )


def _fragment(placed: Plan) -> PlanFragment:
    split = _split_result(placed)
    reads: dict[tuple[int, ...], dict[str, list[UpstreamRef]]] = {
        (0, i): {"audio": [upstream_ref(split, "segments", i)]} for i in range(len(LETTERS))
    }
    return node_fragment(placed, "hear", reads=reads)


def _held(locator: Path) -> object:
    raise AssertionError(f"no graph input is read here, got {locator}")


@pytest.mark.contract
def test_worker_reads_one_element_without_decoding_the_list() -> None:
    """The job of item 1 reads its entry's port once and decodes item 1 alone; the other items are never decoded."""
    placed = _placed()
    fragment = _fragment(placed)
    jobs, _ = fragment_jobs(fragment, placed, {})
    stored = [UNDECODABLE, wire_form(segment(LETTERS[1], 1)), UNDECODABLE]
    reads: list[tuple[EntryAddress, str]] = []

    def read(entry: EntryAddress, port: str) -> object:
        reads.append((entry, port))
        return stored

    job = read_inputs(jobs[1], {}, read, _held, POLICY)
    assert [j.ref.element for j in jobs] == [(0, 0), (0, 1), (0, 2)]
    assert not isinstance(job, FaultRecord) and reads == [(ENTRY, "segments")]
    assert bind_input("x", "Audio", job.values["audio"])[0] == fragment.inputs[1]["audio"]


def _stored(entry: EntryAddress, port: str) -> object:  # noqa: ARG001 - a PortReader
    return [wire_form(segment(letter, i)) for i, letter in enumerate(LETTERS)]


@pytest.mark.contract
def test_fragment_refuses_element_with_other_identity() -> None:
    """An element read whose identity is not the one the key names is refused, by the fragment or before the read."""
    placed = _placed()
    form = _fragment(placed).model_dump(mode="json")
    assert [r["audio"][0]["item"] for r in form["reads"]] == [0, 1, 2]
    other = copy.deepcopy(form)
    other["inputs"][1]["audio"] = other["inputs"][0]["audio"]
    with pytest.raises(ValueError, match="is not the identity of the values it reads"):
        PlanFragment.model_validate(other)
    form["reads"][1]["audio"][0]["item"] = 2
    jobs, _ = fragment_jobs(PlanFragment.model_validate(form), placed, {})
    failure = read_inputs(jobs[1], {}, _stored, _held, POLICY)
    assert isinstance(failure, FaultRecord)
    assert (failure.type, failure.fault, failure.gap) == ("IdentitiesMismatch", "infrastructure", True)
    assert not isinstance(read_inputs(jobs[0], {}, _stored, _held, POLICY), FaultRecord)


@pytest.mark.logic
@pytest.mark.parametrize("form", ["yes", 1, None, {"format": "audio@3.0"}])
def test_a_bool_port_refuses_any_other_value(form: object) -> None:
    """A `bool` port holds a bool or an absence; any other value is the result's content fault."""
    absent = Absent(cause_class="content", cause="unfitted")
    assert read_port("t", "ok", "bool", True) is True
    assert read_port("t", "ok", "bool", absent.model_dump(mode="json")) == absent
    with pytest.raises(OutputTypeMismatch, match="declared bool"):
        read_port("t", "ok", "bool", form)
