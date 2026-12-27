"""A port a task keys by its clip's span: the span on the source's clock enters the key beside the frames' identity."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import TaskParams, TaskSpec
from senselab_core.kernel.identity import EXACT_SLICE
from senselab_core.kernel.media import Video
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.execution import portable
from senselab_core.runtime.execution.executor import (
    ClipSpanNs,
    ElementRef,
    EntryAddress,
    InputRef,
    JobRef,
    PortRef,
    ResultRef,
)
from senselab_core.runtime.execution.hashing import register_identity_digests
from senselab_core.runtime.execution.nodes import SpanUnrecorded, reference_form, source_keyed, span_keyed
from senselab_core.runtime.execution.records import policy_record
from senselab_core.runtime.execution.warm import recorded_spans
from senselab_core.testing.synth_video import scratch_directory, synth_video

digest = pytest.importorskip("senselab_core.vendor.pydra.utils.digest").digest
_reuse = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.reuse")
_entry = pytest.importorskip("senselab_core.vendor.pydra.engine.portable.entry")
pytestmark = pytest.mark.logic

FRAMES = "content:" + "1" * 64
ENTRY = EntryAddress(checksum="python-" + "2" * 64, fingerprint="3" * 64)


def _element(span: ClipSpanNs | None, recorded: bool = True) -> ElementRef:
    return ElementRef(
        entry=ENTRY,
        port="clips",
        index=0,
        element_identity=FRAMES,
        element_hasher=EXACT_SLICE,
        element_span_ns=span,
        span_recorded=recorded,
    )


def _clip(name: str) -> tuple[Video, Video]:
    whole = synth_video(scratch_directory() / f"{name}.avi", frames=10)
    form = whole.model_dump(exclude={"identity"})
    return whole, Video.model_validate({**form, "span": {"start_ns": 0, "end_ns": 10}, "frames_root": "6" * 64})


def _spec(**given: object) -> TaskSpec:
    return TaskSpec(
        name="t.t",
        version="1",
        kind="transform",
        inputs={"video": "Video", "n": "Intervals"},
        outputs={},
        params=TaskParams,
        **given,
    )


def test_an_element_keys_by_its_frames_alone_unless_its_consumer_keys_its_span() -> None:
    """Two clips of equal frames at two spans digest alike; through a span-keyed port, they digest apart."""
    register_identity_digests()
    here, there = _element((0, 10)), _element((20, 30))
    assert digest(here) == digest(there) == digest(_element(None))
    assert digest(span_keyed(here)) != digest(span_keyed(there))
    assert digest(span_keyed(here)) == digest(span_keyed(_element((0, 10))))


def test_a_source_keyed_port_keys_a_clip_by_its_file_too() -> None:
    """Clips of equal frames and span from two files digest apart; one without a recorded file is refused."""
    register_identity_digests()
    here, there = (_element((0, 10, c * 64)) for c in "78")
    assert digest(here) == digest(there) and digest(span_keyed(here)) == digest(span_keyed(there))
    assert digest(span_keyed(here)) == digest(span_keyed(_element((0, 10))))
    assert len({digest(source_keyed(here)), digest(source_keyed(there)), digest(span_keyed(here))}) == 3
    assert digest(source_keyed(_element(None))) == digest(_element(None))
    assert reference_form(source_keyed(here)) == {
        "identity": FRAMES,
        "hasher": EXACT_SLICE,
        "span_ns": [0, 10],
        "source": "7" * 64,
    }
    with pytest.raises(SpanUnrecorded, match="run its producer again"):
        source_keyed(_element((0, 10)))


def test_a_graph_input_clip_keys_by_its_span_through_a_span_keyed_port() -> None:
    """An input clip carries its span; a span-keyed port keys it, any other port keys its frames alone."""
    register_identity_digests()
    here, there = (
        InputRef(input_identity=FRAMES, input_hasher=EXACT_SLICE, input_span_ns=s, span_recorded=True)
        for s in ((0, 10), (5, 9))
    )
    assert digest(here) == digest(there)
    assert digest(span_keyed(here)) != digest(span_keyed(there))


def test_span_keying_leaves_a_whole_video_an_absent_and_a_list_as_they_are() -> None:
    """A reference with no span is keyed by its identity; any other value passes unchanged."""
    whole = _element(None)
    assert span_keyed(whole) == whole and span_keyed(None) is None and span_keyed([whole]) == [whole]


def test_a_ref_whose_span_was_never_recorded_is_refused_not_keyed_by_its_frames() -> None:
    """A span-keyed port refuses a clip whose reference carries no recorded span: element, port or graph input."""
    lone = PortRef(entry=ENTRY, port="clip", port_identity=FRAMES, port_hasher=EXACT_SLICE)
    graph = InputRef(input_identity=FRAMES, input_hasher=EXACT_SLICE)
    for ref in (_element(None, recorded=False), lone, graph):
        with pytest.raises(SpanUnrecorded, match="span"):
            span_keyed(ref)


def test_a_lone_clip_on_a_port_is_keyed_by_its_recorded_span() -> None:
    """A result's single clip port carries its span, and a span-keyed port keys it."""
    register_identity_digests()
    ref = ResultRef(
        job=JobRef(plan_hash="4" * 64, node="cut", element=(0,)),
        key_digest=ENTRY.checksum,
        entry=ENTRY,
        output_identity="output:" + "5" * 64,
        lineage="9" * 64,
        port_identities={"clip": FRAMES},
        port_hashers={"clip": EXACT_SLICE},
        port_spans_ns={"clip": (20, 30)},
    )
    port = ref.port("clip")
    assert port.port_span_ns == (20, 30) and port.span_recorded
    assert digest(span_keyed(port)) != digest(port)


def test_a_result_hands_each_element_its_span() -> None:
    """`ResultRef.element` carries the span the result recorded for the element, and refuses a count that differs."""
    given = {
        "job": JobRef(plan_hash="4" * 64, node="crop", element=(0,)),
        "key_digest": ENTRY.checksum,
        "entry": ENTRY,
        "output_identity": "output:" + "5" * 64,
        "lineage": "9" * 64,
        "element_identities": {"clips": (FRAMES, FRAMES)},
        "element_hashers": {"clips": (EXACT_SLICE, EXACT_SLICE)},
    }
    ref = ResultRef(**given, element_spans_ns={"clips": ((0, 10), None)})
    assert [ref.element("clips", i).element_span_ns for i in (0, 1)] == [(0, 10), None]
    assert ref.element("clips", 1).span_recorded and not ResultRef(**given).element("clips", 1).span_recorded
    with pytest.raises(ValidationError, match="span"):
        ResultRef(**given, element_spans_ns={"clips": ((0, 10),)})


def test_every_item_and_port_records_its_span_or_none_and_an_absent_erases_no_other() -> None:
    """A crop list holding one `Absent` records the spans of its clips around a None, and every port its own."""
    whole, clip = _clip("span-keys")
    gone = Absent(cause_class="content", cause="no-frames")
    read = {"clips": [clip, gone, clip], "videos": [whole], "one": clip, "all": whole, "none": gone}
    elements, ports = recorded_spans(read, {"clips", "videos"})
    held = [0, 10, whole.stamp.content]
    assert elements == {"clips": [held, None, held], "videos": [None]}
    assert ports == {"one": held, "all": None, "none": None}


class _Candidate:
    def __init__(self, root: str, context: dict[str, Any]) -> None:
        self.entry = _entry.EntryRef(root, "cdir", "f" * 64)
        self.context, self.rank, self.admitted_by = context, 0, "exact"


def test_an_entry_recorded_without_spans_is_a_miss_that_runs_again(tmp_path: Path) -> None:
    """A stored entry is replaced at its own address, never served, when its record lacks the spans or a clip's file."""
    store = portable.open_store(tmp_path / "store", tmp_path / "work")
    hook = store.reuse
    run = RunConfig()
    current = {
        portable.IDENTITY_POLICY: policy_record(run.identity_policy, "b", []),
        portable.ABSENT_SECTION: [],
    }
    whole = {**current, **{k: {} for k in portable.REQUIRED}}
    stale = {k: v for k, v in whole.items() if k not in (portable.ELEMENT_SPANS, portable.PORT_SPANS)}
    assert not portable.unrecorded({portable.JOB: whole})
    assert hook.decide(_Candidate(store.path, {portable.JOB: stale}), run, "k", None) == _reuse.Verdict.REPLACE
    for old in ({portable.ELEMENT_SPANS: {"clips": [[0, 10]]}}, {portable.PORT_SPANS: {"clip": [0, 10]}}):
        held = _Candidate(store.path, {portable.JOB: {**whole, **old}})
        assert hook.decide(held, run, "k", None) == _reuse.Verdict.REPLACE
    with pytest.raises(ValueError, match="span"):
        portable.recorded_sections({portable.JOB: {k: {} for k in portable.REQUIRED if k != portable.ELEMENT_SPANS}})


def test_only_a_video_input_is_keyed_by_its_span() -> None:
    """`span_keyed` names Video input ports; any other name is refused."""
    assert _spec(span_keyed=("video",)).span_keyed == ("video",)
    for port in ("n", "missing"):
        with pytest.raises(ValidationError, match="span_keyed"):
            _spec(span_keyed=(port,))
        with pytest.raises(ValidationError, match="source_keyed"):
            _spec(source_keyed=(port,))
