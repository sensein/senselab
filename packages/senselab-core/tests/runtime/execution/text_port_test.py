"""A `Text` port reads any `Text` as the plain text it is: a transcript's segments joined, as `PlainText`."""

from pathlib import Path

import numpy
import pytest
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.declare import TaskParams, TaskSpec
from senselab_core.kernel.results import Transcript, TranscriptNode
from senselab_core.kernel.signals import Audio, PlainText
from senselab_core.runtime.call import RunConfig
from senselab_core.runtime.execution.executor import JobRef
from senselab_core.runtime.execution.job import Job, as_declared, read_inputs
from senselab_core.runtime.keys import Call

pytestmark = pytest.mark.contract

SPEC = TaskSpec(
    name="t.read",
    version="1",
    kind="transform",
    inputs={"text": "Text", "audio": "Audio"},
    outputs={},
    params=TaskParams,
)
TRANSCRIPT = Transcript(segments=(TranscriptNode(text="My name is Sam"), TranscriptNode(text="call 555")))
AUDIO = Audio.from_array(numpy.zeros((1, 80), dtype=numpy.float32), 8000.0)


def test_a_transcript_on_a_text_port_is_its_plain_text() -> None:
    """The value a `Text` port holds is the `PlainText` of the transcript's content; other ports are unchanged."""
    held = as_declared(SPEC, {"text": TRANSCRIPT, "audio": AUDIO})
    assert held["text"] == PlainText(content="My name is Sam call 555") and held["audio"] is AUDIO
    plain = PlainText(content="x")
    assert as_declared(SPEC, {"text": plain})["text"] is plain


def test_a_gathered_text_port_holds_each_member_as_plain_text() -> None:
    """A port gathering several transcripts holds one `PlainText` per transcript, in order."""
    spec = SPEC.model_copy(update={"inputs": {"text": "list[Text]"}})
    held = as_declared(spec, {"text": [TRANSCRIPT, PlainText(content="y")]})
    assert held["text"] == [PlainText(content=TRANSCRIPT.content), PlainText(content="y")]


def test_a_held_transcript_is_read_by_a_text_task_as_plain_text() -> None:
    """`read_inputs` gives the worker the plain text of a transcript read from a held input; its identity is kept."""
    identity = input_identity(TRANSCRIPT)
    call = Call(task=SPEC, params=TaskParams(), inputs={"text": identity})
    job = Job(ref=JobRef(plan_hash="1" * 64, node="read"), call=call, values={})
    held = Path("held")
    read = read_inputs(job, {"text": held}, lambda *_: None, lambda _: TRANSCRIPT, RunConfig().identity_policy)
    assert isinstance(read, Job)
    assert read.values["text"] == PlainText(content=TRANSCRIPT.content)
    assert read.call.inputs["text"] == identity
