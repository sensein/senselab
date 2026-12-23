"""A port a task keys by its clip's span: the span on the source's clock enters the key beside the frames' identity."""

import pytest
from pydantic import ValidationError
from senselab_core.kernel.declare import TaskParams, TaskSpec
from senselab_core.kernel.identity import EXACT_SLICE
from senselab_core.kernel.media import Video
from senselab_core.runtime.execution.executor import ElementRef, EntryAddress, InputRef, JobRef, ResultRef
from senselab_core.runtime.execution.hashing import register_identity_digests
from senselab_core.runtime.execution.nodes import span_keyed
from senselab_core.runtime.execution.warm import element_spans
from senselab_core.testing.synth_video import scratch_directory, synth_video

digest = pytest.importorskip("senselab_core.vendor.pydra.utils.digest").digest
pytestmark = pytest.mark.logic

FRAMES = "content:" + "1" * 64
ENTRY = EntryAddress(checksum="python-" + "2" * 64, fingerprint="3" * 64)


def _element(span: tuple[int, int] | None) -> ElementRef:
    return ElementRef(
        entry=ENTRY, port="clips", index=0, element_identity=FRAMES, element_hasher=EXACT_SLICE, element_span_ns=span
    )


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


def test_a_graph_input_clip_keys_by_its_span_through_a_span_keyed_port() -> None:
    """An input clip carries its span; a span-keyed port keys it, any other port keys its frames alone."""
    register_identity_digests()
    here, there = (
        InputRef(input_identity=FRAMES, input_hasher=EXACT_SLICE, input_span_ns=s) for s in ((0, 10), (5, 9))
    )
    assert digest(here) == digest(there)
    assert digest(span_keyed(here)) != digest(span_keyed(there))


def test_span_keying_leaves_a_whole_video_an_absent_and_a_list_as_they_are() -> None:
    """A reference with no span is keyed by its identity; any other value passes unchanged."""
    whole = _element(None)
    assert span_keyed(whole) == whole and span_keyed(None) is None and span_keyed([whole]) == [whole]


def test_a_result_hands_each_element_its_span() -> None:
    """`ResultRef.element` carries the span the result recorded for the element, and refuses a count that differs."""
    given = {
        "job": JobRef(plan_hash="4" * 64, node="crop", element=(0,)),
        "key_digest": ENTRY.checksum,
        "entry": ENTRY,
        "output_identity": "output:" + "5" * 64,
        "element_identities": {"clips": (FRAMES, FRAMES)},
        "element_hashers": {"clips": (EXACT_SLICE, EXACT_SLICE)},
    }
    ref = ResultRef(**given, element_spans_ns={"clips": ((0, 10), (20, 30))})
    assert [ref.element("clips", i).element_span_ns for i in (0, 1)] == [(0, 10), (20, 30)]
    assert ResultRef(**given).element("clips", 1).element_span_ns is None
    with pytest.raises(ValidationError, match="span"):
        ResultRef(**given, element_spans_ns={"clips": ((0, 10),)})


def test_a_list_of_clips_records_their_spans_and_any_other_list_none() -> None:
    """The spans of a list of clips are recorded by port; a list holding a whole video records none."""
    whole = synth_video(scratch_directory() / "span-keys.avi", frames=10)
    form = whole.model_dump(exclude={"identity"})
    clip = Video.model_validate({**form, "span": {"start_ns": 0, "end_ns": 10}, "frames_root": "6" * 64})
    assert element_spans({"clips": [clip, clip], "videos": [whole], "one": clip}, {"clips", "videos"}) == {
        "clips": [[0, 10], [0, 10]]
    }


def test_only_a_video_input_is_keyed_by_its_span() -> None:
    """`span_keyed` names Video input ports; any other name is refused."""
    assert _spec(span_keyed=("video",)).span_keyed == ("video",)
    for port in ("n", "missing"):
        with pytest.raises(ValidationError, match="span_keyed"):
            _spec(span_keyed=(port,))
