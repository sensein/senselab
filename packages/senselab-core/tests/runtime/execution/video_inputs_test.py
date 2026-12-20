"""A `Video` as a task input: bound from a path, identified by content, checked for staleness, re-bound."""

import io
from pathlib import Path
from typing import BinaryIO

import numpy
import pytest
from content_keys_fixture import LIKE
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.declare import kernel_types
from senselab_core.kernel.identity import ContentIdentity
from senselab_core.kernel.media import Video
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime import call as runtime_call
from senselab_core.runtime import stamping, video_io
from senselab_core.runtime.execution import job as jobs
from senselab_core.runtime.execution.executor import JobRef
from senselab_core.runtime.execution.outputs import anchors_of, as_stored, as_wire
from senselab_core.testing.synth_video import avi_streams, synth_video, write_avi
from senselab_worker import container

pytestmark = pytest.mark.logic

FRAMES = 5


def _job(value: Video) -> jobs.Job:
    return jobs.Job(JobRef(plan_hash="0" * 64, node="n", element=(0,)), None, {"video": value})  # type: ignore[arg-type]


def test_video_is_a_port_type() -> None:
    """A task port may name `Video`, read from a path."""
    assert kernel_types()["Video"] is Video
    assert runtime_call.input_decoder("Video") == video_io.decoder()


def test_a_path_is_bound_as_the_video_it_opens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`bind_input` opens a path for a `Video` port; the input's identity is the video's, whatever the path."""
    plain = [s.model_dump() for s in avi_streams(FRAMES)]
    monkeypatch.setattr(container, "probe", lambda file: plain)
    path = write_avi(tmp_path / "a.avi", frames=FRAMES)
    other = tmp_path / "copy.avi"
    other.write_bytes(path.read_bytes())
    first = runtime_call.bind_input("video", "Video", path)
    second = runtime_call.bind_input("video", "Video", str(other))
    assert isinstance(first[1], Video) and first[0] == first[1].identity == second[0]
    assert first[2] == video_io.decoder()


def test_an_unreadable_path_is_an_unreadable_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file the prober refuses is `InputUnreadable`, as an undecodable sound file is."""

    def refuse(file: BinaryIO) -> list[dict[str, object]]:
        raise container.NotAContainer("no")

    monkeypatch.setattr(container, "probe", refuse)
    path = tmp_path / "a.txt"
    path.write_text("x")
    with pytest.raises(runtime_call.InputUnreadable):
        runtime_call.bind_input("video", "Video", path)


def test_the_input_identity_is_the_video_identity_under_every_hasher(tmp_path: Path) -> None:
    """A video is file-backed: its input identity is its own, not the digest of its wire form with the path in it."""
    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    assert input_identity(video) == video.identity
    identity: ContentIdentity = video.identity
    assert identity.startswith("content:")


def test_a_rewritten_video_is_a_stale_job(tmp_path: Path) -> None:
    """A job whose video file changed since it was opened reports a content fault, before any worker reads it."""
    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    assert jobs.stale(_job(video)) is None
    stamping.VERIFIED.clear()
    write_avi(Path(video.source), frames=FRAMES + 1)
    fault = jobs.stale(_job(video))
    assert fault is not None and fault.fault == "content" and "changed since it was opened" in fault.message


def test_a_missing_video_is_a_stale_job(tmp_path: Path) -> None:
    """A video file that is gone is a content fault naming it."""
    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    stamping.VERIFIED.clear()
    Path(video.source).unlink()
    fault = jobs.stale(_job(video))
    assert fault is not None and "cannot be read" in fault.message


def test_a_job_with_a_video_names_the_video_decoder(tmp_path: Path) -> None:
    """A job holding a video is decoded by pyav; one holding only audio is not."""
    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    assert jobs.held_decoder([video]) == video_io.decoder()
    assert jobs.held_decoder([io.BytesIO()]) is None


def test_outputs_re_bind_between_a_videos_clock_and_its_identity_clock(tmp_path: Path) -> None:
    """A video on a caller's clock has its outputs stored on its identity clock and read back on the caller's."""
    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    mine = TimeAnchor(clock_id="mine", absolute_start_ns=7)
    moved = Video.model_validate(video.model_dump() | {"anchor": mine})
    assert anchors_of([video]) == ()
    stored, reader = anchors_of([moved])[0]
    assert stored == TimeAnchor(clock_id=video.identity, absolute_start_ns=None) and reader == mine


def test_a_stored_audio_of_a_video_is_on_the_identity_clock(tmp_path: Path) -> None:
    """An output audio on the caller's clock is stored on the video's identity clock."""
    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    mine = TimeAnchor(clock_id="mine", absolute_start_ns=7)
    moved = Video.model_validate(video.model_dump() | {"anchor": mine})
    audio = Audio.model_validate(
        Audio.from_array(numpy.zeros(8, dtype=numpy.float32), 8000.0).model_dump() | {"anchor": mine}
    )
    _, stored = as_stored(LIKE, as_wire({"audio": audio}), anchors_of([moved]))
    assert stored["audio"]["anchor"] == {"clock_id": video.identity, "absolute_start_ns": None}  # type: ignore[index]
