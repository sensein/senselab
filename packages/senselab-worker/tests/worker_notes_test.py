"""The notes of an item's result: the unplaced-segment note a backend builds from the fault that left it out."""

import pytest
from senselab_worker.faults import ContentFault, ResourceFault
from senselab_worker.notes import NOTES_KEY, unplaced


@pytest.mark.logic
def test_an_unplaced_segment_note_names_the_segment_the_backend_the_fault_class_and_the_message() -> None:
    """A content fault is the class `content`, a resource fault `resource`, each with its message as text."""
    assert unplaced(2, "mms", ContentFault("too short")) == {
        "segment": 2,
        "backend": "mms",
        "fault": "content",
        "message": "too short",
    }
    assert unplaced(0, "qwen-aligner", ResourceFault("memory"))["fault"] == "resource"


@pytest.mark.logic
def test_a_message_with_a_lone_surrogate_is_wire_text() -> None:
    """A message UTF-8 cannot encode is backslash-escaped, as every wire text is."""
    assert unplaced(0, "mms", ContentFault("a\ud800b"))["message"] == "a\\ud800b"
    assert NOTES_KEY == "_notes"
