"""The one-element read: an element job reads its item of a stored list output, and only that item is decoded."""

import copy
from collections.abc import Iterator, Mapping

import pytest
from backends.elements_backend_fixture import segment
from elements_fixture import HEAR, SPLIT, packaged_here
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Record, ValueInput
from senselab_core.kernel.graph import Edge, Graph, TaskNode
from senselab_core.kernel.identity import EXACT_SLICE
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.call import RunConfig, bind_input
from senselab_core.runtime.datasets import RecordSet
from senselab_core.runtime.execution.executor import (
    Admission,
    EntryAddress,
    JobRef,
    PlanFragment,
    ResultRef,
    UpstreamRef,
)
from senselab_core.runtime.execution.fragments import fragment_jobs, node_fragment
from senselab_core.runtime.execution.job import EntryReads, resolved
from senselab_core.runtime.execution.outputs import OutputTypeMismatch, read_port
from senselab_core.runtime.planner import Plan, plan

POLICY = RunConfig().identity_policy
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
    return plan(graph, records, config=RunConfig())


def _split_result(placed: Plan) -> ResultRef:
    identities = tuple(bind_input("x", "Audio", segment(letter, i))[0] for i, letter in enumerate(LETTERS))
    return ResultRef(
        job=JobRef(plan_hash=placed.hash, node="split", element=(0,)),
        key_digest=CHECKSUM,
        entry=ENTRY,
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
    reads: list[tuple[EntryAddress, str]] = []

    def read(ref: UpstreamRef) -> Mapping[str, object]:
        reads.append((ref.entry, ref.outputs))
        return stored

    job, failure = resolved(jobs[1], read, POLICY)
    assert [j.ref.element for j in jobs] == [(0, 0), (0, 1), (0, 2)]
    assert failure is None and reads == [(ENTRY, "output:" + "2" * 64)]
    assert bind_input("x", "Audio", job.values["audio"])[0] == fragment.inputs[1]["audio"]


def _stored(ref: UpstreamRef) -> Mapping[str, object]:  # noqa: ARG001 - a Reader
    return {"segments": [wire_form(segment(letter, i)) for i, letter in enumerate(LETTERS)]}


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
    _, failure = resolved(jobs[1], _stored, POLICY)
    assert failure is not None and (failure.type, failure.fault) == ("ElementIdentityMismatch", "content")
    assert resolved(jobs[0], _stored, POLICY)[1] is None


@pytest.mark.contract
def test_an_entry_is_read_once_for_all_its_elements() -> None:
    """One round reads an entry once, by its address, for all its element jobs; a port read or a new round reads it."""
    placed = _placed()
    jobs, _ = fragment_jobs(_fragment(placed), placed, {})
    reads: list[EntryAddress] = []

    def backing(entry: EntryAddress, outputs: str) -> Mapping[str, object]:  # noqa: ARG001 - an EntryReader
        reads.append(entry)
        return _stored(jobs[0].upstream["audio"].refs[0])

    entries = EntryReads(backing)
    assert all(resolved(job, entries, POLICY)[1] is None for job in jobs)
    assert reads == [ENTRY]
    entries(jobs[0].upstream["audio"].refs[0].model_copy(update={"item": None}))
    assert resolved(jobs[0], EntryReads(backing), POLICY)[1] is None
    assert reads == [ENTRY] * 3


@pytest.mark.logic
@pytest.mark.parametrize("form", ["yes", 1, None, {"format": "audio@3.0"}])
def test_a_bool_port_refuses_any_other_value(form: object) -> None:
    """A `bool` port holds a bool or an absence; any other value is the result's content fault."""
    absent = Absent(cause_class="content", cause="unfitted")
    assert read_port("t", "ok", "bool", True) is True
    assert read_port("t", "ok", "bool", absent.model_dump(mode="json")) == absent
    with pytest.raises(OutputTypeMismatch, match="declared bool"):
        read_port("t", "ok", "bool", form)
