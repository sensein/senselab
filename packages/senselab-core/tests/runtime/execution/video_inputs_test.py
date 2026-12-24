"""A `Video` as a task input: bound from a path, identified by content, checked for staleness, re-bound."""

import io
from pathlib import Path

import numpy
import pytest
from content_keys_fixture import LIKE
from senselab_core.kernel.content import input_identity
from senselab_core.kernel.declare import kernel_types
from senselab_core.kernel.media import ClipSpan, Video
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.time import TimeAnchor
from senselab_core.runtime import call as runtime_call
from senselab_core.runtime import clips, stamping
from senselab_core.runtime.execution import job as jobs
from senselab_core.runtime.execution.executor import JobRef
from senselab_core.runtime.execution.outputs import InputClocks, as_stored, as_wire, presented
from senselab_core.testing.synth_video import synth_video, write_avi

pytestmark = pytest.mark.logic

FRAMES = 5


def _job(value: Video) -> jobs.Job:
    return jobs.Job(JobRef(plan_hash="0" * 64, node="n", element=(0,)), None, {"video": value})  # type: ignore[arg-type]


def test_video_is_a_path_port_type_with_no_host_decoder() -> None:
    """A task port may name `Video`, read from a path; the env that decodes it is in the lock, not the context."""
    assert kernel_types()["Video"] is Video
    assert runtime_call.input_decoder("Video") is None


def test_a_path_is_bound_as_the_video_it_opens(tmp_path: Path) -> None:
    """`bind_input` opens a path for a `Video` port; the input's identity is the video's, whatever the path."""
    path = write_avi(tmp_path / "a.avi", frames=FRAMES)
    other = tmp_path / "copy.avi"
    other.write_bytes(path.read_bytes())
    first = runtime_call.bind_input("video", "Video", path)
    second = runtime_call.bind_input("video", "Video", str(other))
    assert isinstance(first[1], Video) and first[0] == first[1].identity == second[0]
    assert first[2] is None


def test_a_missing_path_is_an_unreadable_input(tmp_path: Path) -> None:
    """A file that cannot be read is `InputUnreadable`, as a missing sound file is."""
    with pytest.raises(runtime_call.InputUnreadable):
        runtime_call.bind_input("video", "Video", tmp_path / "absent.avi")


def test_the_input_identity_is_the_video_identity_under_every_hasher(tmp_path: Path) -> None:
    """A video is file-backed: its input identity is its own, not the digest of its wire form with the path in it."""
    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    assert input_identity(video) == video.identity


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


def test_a_job_with_a_video_names_no_host_decoder(tmp_path: Path) -> None:
    """The context names no decoder for a video: the decoding env's lock is already in it."""
    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    assert jobs.held_decoder([video, io.BytesIO()]) is None


def test_a_video_on_a_callers_clock_is_read_on_its_identity_clock_and_served_on_the_callers(tmp_path: Path) -> None:
    """A worker reads a video on its identity clock with the caller's absolute start; the frame serves the caller's."""
    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    mine = TimeAnchor(clock_id="mine", absolute_start_ns=7)
    moved = Video.model_validate(video.model_dump() | {"anchor": mine})
    frame = InputClocks.held(moved).frame
    assert presented(video, InputClocks.held(video).frame, {}) is video
    seen = presented(moved, frame, {})
    assert isinstance(seen, Video) and seen.anchor == TimeAnchor(clock_id=video.identity, absolute_start_ns=7)
    assert frame.to_live(seen.anchor) == mine


def test_a_stored_audio_of_a_video_is_on_the_identity_clock(tmp_path: Path) -> None:
    """An output audio on the video's identity clock is stored there with no absolute start."""
    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    mine = TimeAnchor(clock_id="mine", absolute_start_ns=7)
    moved = Video.model_validate(video.model_dump() | {"anchor": mine})
    seen = TimeAnchor(clock_id=video.identity, absolute_start_ns=7)
    audio = Audio.model_validate(
        Audio.from_array(numpy.zeros(8, dtype=numpy.float32), 8000.0).model_dump() | {"anchor": seen}
    )
    _, stored = as_stored(LIKE, as_wire({"audio": audio}), InputClocks.held(moved).frame)
    assert stored["audio"]["anchor"] == {"clock_id": video.identity, "absolute_start_ns": None}  # type: ignore[index]


def test_a_path_for_a_sequenced_port_binds_by_what_the_file_is(tmp_path: Path) -> None:
    """A sound file is an audio and any other file a video, as the port's type is a protocol."""
    video = write_avi(tmp_path / "a.avi", frames=FRAMES)
    sound = tmp_path / "a.wav"
    import soundfile  # noqa: PLC0415 - only this test writes a sound file

    soundfile.write(sound, numpy.zeros(800, dtype=numpy.float32), 8000)
    opened_video = runtime_call.bind_input("series", "Sequenced", video)
    opened_sound = runtime_call.bind_input("series", "Sequenced", sound)
    assert isinstance(opened_video[1], Video) and opened_video[2] is None
    assert isinstance(opened_sound[1], Audio) and opened_sound[2] is not None


def test_a_wire_mapping_for_a_sequenced_port_binds_by_its_format_tag(tmp_path: Path) -> None:
    """A `video@3.0` mapping is a video and an `audio` one an audio; another format is a typed refusal."""
    from senselab_core.kernel.wire import wire_form  # noqa: PLC0415

    video = synth_video(tmp_path / "a.avi", frames=FRAMES)
    bound = runtime_call.bind_input("series", "Sequenced", wire_form(video))[1]
    assert isinstance(bound, Video) and bound == video
    audio = Audio.from_array(numpy.zeros((1, 8), dtype=numpy.float32), 8000.0)
    assert isinstance(runtime_call.bind_input("series", "Sequenced", wire_form(audio))[1], Audio)
    with pytest.raises(runtime_call.InputUnreadable, match="series or a video"):
        runtime_call.bind_input("series", "Sequenced", {"format": "intervals@3.0"})


def _clip(video: Video, root: str, span: tuple[int, int]) -> Video:
    return Video(
        source=video.source,
        stamp=video.stamp,
        anchor=video.anchor,
        span=ClipSpan(start_ns=span[0], end_ns=span[1]),
        frames_root=root,
    )


def test_a_clip_binds_only_with_the_root_recorded_for_its_sources_bytes_and_span(tmp_path: Path) -> None:
    """A recorded clip binds as an object or a mapping; a forged root, span or source is refused before any key."""
    from senselab_core.kernel.wire import wire_form  # noqa: PLC0415

    source = synth_video(tmp_path / "a.avi", frames=FRAMES)
    other_file = synth_video(tmp_path / "b.avi", frames=FRAMES + 1)
    span = (40_000_000, 120_000_000)
    clips.record(source.stamp.content, span, "ab" * 32)
    clip = _clip(source, "ab" * 32, span)
    for port_type in ("Video", "Sequenced"):
        for given in (clip, wire_form(clip)):
            assert runtime_call.bind_input("series", port_type, given)[1] == clip
    forged = (
        _clip(source, "cd" * 32, span),
        _clip(source, "ab" * 32, (40_000_000, 160_000_000)),
        _clip(other_file, "ab" * 32, span),
    )
    for lying in forged:
        for given in (lying, wire_form(lying)):
            with pytest.raises(runtime_call.InputUnreadable, match="not recorded"):
                runtime_call.bind_input("series", "Sequenced", given)


def test_a_span_recorded_under_another_root_never_blocks_a_new_one(tmp_path: Path) -> None:
    """Records are keyed by root: a stale one, as an earlier digest left it, stands beside the new, and both bind."""
    from senselab_core.kernel.wire import wire_form  # noqa: PLC0415

    source = synth_video(tmp_path / "a.avi", frames=FRAMES)
    span = (0, 80_000_000)
    clips.record(source.stamp.content, span, "cd" * 32)
    clips.record(source.stamp.content, span, "ab" * 32)
    clips.record(source.stamp.content, span, "ab" * 32)
    assert clips.recorded(source.stamp.content, span, "ab" * 32)
    assert clips.recorded(source.stamp.content, span, "cd" * 32)
    assert not clips.recorded(source.stamp.content, (0, 40_000_000), "ab" * 32)
    clip = _clip(source, "ab" * 32, span)
    assert runtime_call.bind_input("series", "Sequenced", wire_form(clip))[1] == clip


def test_a_clip_reaches_only_a_backend_that_reads_clips(tmp_path: Path) -> None:
    """A clip, as an object or a wire mapping, is refused for a backend that reads whole files; a whole video is not."""
    from types import SimpleNamespace  # noqa: PLC0415

    from senselab_core.kernel.wire import wire_form  # noqa: PLC0415
    from senselab_worker.faults import UnsupportedInput  # noqa: PLC0415

    source = synth_video(tmp_path / "a.avi", frames=FRAMES)
    clip = _clip(source, "ab" * 32, (0, 80_000_000))
    whole_files = SimpleNamespace(name="b", task="t", reads_clips=False)
    for given in (clip, wire_form(clip)):
        with pytest.raises(UnsupportedInput, match="does not read clips"):
            clips.refuse_unread(whole_files, {"video": given})  # type: ignore[arg-type]
        clips.refuse_unread(SimpleNamespace(name="b", task="t", reads_clips=True), {"video": given})  # type: ignore[arg-type]
    clips.refuse_unread(whole_files, {"video": source, "other": 3})  # type: ignore[arg-type]


def test_a_gathered_clip_reaches_only_a_backend_that_reads_clips(tmp_path: Path) -> None:
    """A clip in a gathered list, or nested in a mapping, is refused as a bare one is."""
    from types import SimpleNamespace  # noqa: PLC0415

    from senselab_core.kernel.wire import wire_form  # noqa: PLC0415
    from senselab_worker.faults import UnsupportedInput  # noqa: PLC0415

    source = synth_video(tmp_path / "a.avi", frames=FRAMES)
    clip = _clip(source, "ab" * 32, (0, 80_000_000))
    whole_files = SimpleNamespace(name="b", task="t", reads_clips=False)
    for given in ([source, clip], [wire_form(source), wire_form(clip)], {"held": [{"inner": wire_form(clip)}]}):
        with pytest.raises(UnsupportedInput, match="does not read clips"):
            clips.refuse_unread(whole_files, {"videos": given})  # type: ignore[arg-type]
    clips.refuse_unread(whole_files, {"videos": [source, wire_form(source)]})  # type: ignore[arg-type]
