"""A call of a pipeline says what was left out of a model's reply, or changed in it."""

from pathlib import Path
from typing import Any

import canned_describer_fixture
import pytest
from describe_scene_pipeline_test import stub_backends
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.runtime.call import packaged
from senselab_core.testing.synth_video import synth_video

import senselab as sl

__all__ = ["stub_backends"]


@pytest.fixture(autouse=True)
def spans(stub_backends: None) -> None:
    """Add `signal.spans` to the stub tools."""
    packaged().registry.add_task(REGISTRY.spec("signal.spans"))
    for backend in REGISTRY.backends("signal.spans"):
        packaged().registry.add_backend(backend)


@sl.pipeline
def scenes(video: Video) -> Any:  # noqa: ANN401
    """The scene's spans, joined: the step whose reply is changed does not give the output."""
    seen = sl.video.DescribeScene().named("seen")(video=video)
    return {"joined": sl.signal.Spans(op="union", label="scene").named("union")(spans=[seen.scene]).spans}


@pytest.mark.logic
def test_a_call_has_the_reply_notes_of_every_step(tmp_path: Path) -> None:
    """A call has the notes that `sl.Pipeline` has of the same step, a tool's own call too."""
    seed = canned_describer_fixture.UNREADABLE * canned_describer_fixture.BLUE_PER_FRAME
    video = synth_video(tmp_path / "recording.avi", frames=3, seed=seed).source  # its first frame gets no valid reply
    built = sl.Pipeline("built")
    seen = built.add(sl.video.DescribeScene(), id="seen", video=built.input("video", "Video"))
    built.output(scene=seen.out.scene)
    records = sl.Dataset.from_records([{"id": "a", "inputs": {"video": str(video)}}])

    result = scenes(video)
    [note] = sl.run(built, records).reply_notes
    [of_call] = result.reply_notes

    fields = ("step", "task", "changed", "not_described")
    assert [getattr(of_call, f) for f in fields] == [getattr(note, f) for f in fields]
    assert note.changed
    described = sl.video.DescribeScene()(video=video)
    assert described.reply_notes == described.origins["scene"].reply_notes != ()
