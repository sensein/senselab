"""`Video`: a stamped container with stream metadata, identified by its content."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from senselab_core.kernel.media import AudioStream, Video, VideoStream, streams_header
from senselab_core.kernel.time import TimeAnchor
from senselab_core.kernel.wire import WIRE_FORMATS, from_wire_form, wire_form
from senselab_core.testing.synth_video import synth_video
from senselab_worker.digest import identity_digest

pytestmark = pytest.mark.logic

CONTENT = "7" * 64


def _video_stream(**fields: Any) -> VideoStream:  # noqa: ANN401 - field overrides
    return VideoStream(
        **{"index": 0, "codec": "h264", "start_ns": 0, "duration_ns": 4 * 10**8, "width": 16, "height": 16}
        | {"frame_rate": 25.0, "frames": 10}
        | fields
    )


def _audio_stream(**fields: Any) -> AudioStream:  # noqa: ANN401 - field overrides
    return AudioStream(
        **{"index": 1, "codec": "aac", "start_ns": 0, "duration_ns": None, "sampling_rate": 8000.0, "channels": 1}
        | fields
    )


def _rebuilt(video: Video, **fields: Any) -> Video:  # noqa: ANN401 - field overrides
    """Return `video` rebuilt from its fields with `fields` replaced, its identity and header re-derived."""
    streams = fields.pop("streams", video.streams)
    stamp = fields.pop("stamp", video.stamp).model_copy(update={"header": streams_header(streams)})
    return Video(source=video.source, stamp=stamp, streams=streams, anchor=video.anchor, **fields)


def test_identity_is_the_content_root_and_not_the_path(tmp_path: Path) -> None:
    """One file's bytes at two paths are one identity, derived from the content root alone."""
    video = synth_video(tmp_path / "a.avi", frames=6)
    (tmp_path / "b.avi").write_bytes((tmp_path / "a.avi").read_bytes())
    copy = synth_video(tmp_path / "b.avi", frames=6, write=False)
    assert video.identity == "content:" + identity_digest("video-file@1", {"content": video.stamp.content})
    assert copy.identity == video.identity and copy.source != video.source
    assert video.anchor == TimeAnchor(clock_id=video.identity, absolute_start_ns=None)


def test_other_content_is_another_identity(tmp_path: Path) -> None:
    """A file of other bytes has another identity and clock."""
    one, two = synth_video(tmp_path / "a.avi", frames=6), synth_video(tmp_path / "b.avi", frames=7)
    assert one.identity != two.identity and one.anchor.clock_id != two.anchor.clock_id


def test_a_supplied_identity_must_be_the_derived_one(tmp_path: Path) -> None:
    """An identity that is not the content identity is refused."""
    video = synth_video(tmp_path / "a.avi", frames=6)
    fields = video.model_dump() | {"identity": "content:" + "0" * 64}
    with pytest.raises(ValidationError, match="content identity"):
        Video.model_validate(fields)


def test_streams_must_be_the_ones_the_stamp_was_taken_under(tmp_path: Path) -> None:
    """Streams that differ from the stamp's header digest are refused: a stamp of one file is not a Video of another."""
    video = synth_video(tmp_path / "a.avi", frames=6)
    streams = (_video_stream(width=32), video.streams[1])
    with pytest.raises(ValidationError, match="header"):
        Video(source=video.source, stamp=video.stamp, streams=streams, anchor=video.anchor)


def test_a_video_has_a_video_stream(tmp_path: Path) -> None:
    """A container with only audio is not a video."""
    video = synth_video(tmp_path / "a.avi", frames=6)
    with pytest.raises(ValidationError, match="video stream"):
        _rebuilt(video, streams=(_audio_stream(),))


def test_stream_indices_are_unique(tmp_path: Path) -> None:
    """Two streams of one index are refused."""
    video = synth_video(tmp_path / "a.avi", frames=6)
    with pytest.raises(ValidationError, match="unique"):
        _rebuilt(video, streams=(_video_stream(), _audio_stream(index=0)))


def test_the_container_starts_at_its_earliest_stream(tmp_path: Path) -> None:
    """`start_ns` is the earliest stream start, whichever stream it is."""
    video = synth_video(tmp_path / "a.avi", frames=6)
    later_audio = _rebuilt(video, streams=(_video_stream(start_ns=0), _audio_stream(start_ns=250_000_000)))
    later_video = _rebuilt(video, streams=(_video_stream(start_ns=500_000_000), _audio_stream(start_ns=250_000_000)))
    assert (later_audio.start_ns, later_video.start_ns) == (0, 250_000_000)


def test_the_streams_are_read_by_kind(tmp_path: Path) -> None:
    """`audio_streams` and `video_streams` list each kind in file order."""
    video = _rebuilt(
        synth_video(tmp_path / "a.avi", frames=6),
        streams=(_video_stream(), _audio_stream(index=1), _audio_stream(index=2)),
    )
    assert [s.index for s in video.video_streams] == [0] and [s.index for s in video.audio_streams] == [1, 2]


def test_the_wire_form_round_trips(tmp_path: Path) -> None:
    """A video is read back from its wire form as itself, and the format is registered."""
    video = synth_video(tmp_path / "a.avi", frames=6)
    form = wire_form(video)
    assert form["format"] == "video@1.0" and WIRE_FORMATS["video@1.0"] is Video
    assert from_wire_form(form) == video


def test_a_kind_is_not_a_field_to_set(tmp_path: Path) -> None:
    """A stream states its own kind; another kind is refused."""
    with pytest.raises(ValidationError):
        VideoStream.model_validate(_video_stream().model_dump() | {"kind": "audio"})
