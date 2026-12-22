"""`Video`: a stamped container identified by its content; its streams are not the kernel's."""

from pathlib import Path

import pytest
from pydantic import ValidationError
from senselab_core.kernel.media import ClipSpan, Video, container_header
from senselab_core.kernel.time import TimeAnchor
from senselab_core.kernel.wire import WIRE_FORMATS, from_wire_form, wire_form
from senselab_core.testing.synth_video import synth_video
from senselab_worker.digest import identity_digest

pytestmark = pytest.mark.logic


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
    with pytest.raises(ValidationError, match="content identity"):
        Video.model_validate(video.model_dump() | {"identity": "content:" + "0" * 64})


def test_a_path_must_be_absolute(tmp_path: Path) -> None:
    """A worker does not share the caller's directory, so a relative path is refused."""
    video = synth_video(tmp_path / "a.avi", frames=6)
    with pytest.raises(ValidationError, match="absolute"):
        Video.model_validate(video.model_dump() | {"source": "a.avi"})


def test_the_stamp_is_of_the_bytes_and_describes_no_stream(tmp_path: Path) -> None:
    """A stamp whose header describes something else is refused: the host reads no container."""
    video = synth_video(tmp_path / "a.avi", frames=6)
    assert video.stamp.header == container_header()
    other = video.stamp.model_copy(update={"header": identity_digest("video-info@1", {"streams": 1})})
    with pytest.raises(ValidationError, match="container header"):
        Video(source=video.source, stamp=other, anchor=video.anchor)


def test_the_wire_form_round_trips(tmp_path: Path) -> None:
    """A video is read back from its wire form as itself, and the format is registered."""
    video = synth_video(tmp_path / "a.avi", frames=6)
    form = wire_form(video)
    assert form["format"] == "video@3.0" and WIRE_FORMATS["video@3.0"] is Video
    assert from_wire_form(form) == video


def _clip(video: Video, root: str, span: tuple[int, int] = (0, 40_000_000)) -> Video:
    return Video(
        source=video.source,
        stamp=video.stamp,
        anchor=TimeAnchor(clock_id="c", absolute_start_ns=None),
        span=ClipSpan(start_ns=span[0], end_ns=span[1]),
        frames_root=root,
    )


def test_a_clip_is_identified_by_its_frames_not_its_source(tmp_path: Path) -> None:
    """Clips of two files of other bytes whose spans have one root are one identity, which is not a file's."""
    one, two = synth_video(tmp_path / "a.avi", frames=6), synth_video(tmp_path / "b.avi", frames=7)
    root = "f" * 64
    a, b = _clip(one, root), _clip(two, root, (40_000_000, 80_000_000))
    assert a.identity == b.identity and a.stamp != b.stamp and a.span != b.span
    assert a.identity == "content:" + identity_digest("video-frames@4", {"frames": root})
    assert a.identity not in (one.identity, two.identity)
    assert _clip(one, "e" * 64).identity != a.identity


def test_the_identity_of_a_clip_is_derived_from_its_frames(tmp_path: Path) -> None:
    """An identity that is the file's, or another's, is refused for a clip."""
    one = synth_video(tmp_path / "a.avi", frames=6)
    form = wire_form(_clip(one, "f" * 64))
    for wrong in (one.identity, "content:" + "0" * 64):
        with pytest.raises(ValidationError, match="content identity"):
            Video.model_validate(form | {"identity": wrong})
    assert from_wire_form(form) == _clip(one, "f" * 64)


def test_a_span_and_a_frames_root_come_together_and_a_span_is_not_empty(tmp_path: Path) -> None:
    """A clip has both; a whole video has neither; a span ends after it starts, at or after zero."""
    one = synth_video(tmp_path / "a.avi", frames=6)
    assert one.span is None and one.frames_root is None
    form = wire_form(_clip(one, "f" * 64))
    for partial in ({"span": None}, {"frames_root": None}):
        with pytest.raises(ValidationError, match="span and a frames root"):
            Video.model_validate(form | partial | {"identity": None})
    for bad in ({"start_ns": 5, "end_ns": 5}, {"start_ns": -1, "end_ns": 5}):
        with pytest.raises(ValidationError):
            Video.model_validate(form | {"span": bad})
    with pytest.raises(ValidationError):
        _clip(one, "not-a-root")
