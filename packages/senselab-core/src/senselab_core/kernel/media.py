"""Video: a stamped container file. Its streams and frames are read by a task in its env, never by the kernel."""

import posixpath
from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, Self

from pydantic import ModelWrapValidatorHandler, field_validator, model_validator
from senselab_worker.files import container_header, video_frames_identity, video_identity

from senselab_core.kernel._base import Frozen, NonEmptyStr, NonNegativeNs
from senselab_core.kernel.formats import FormatTag, Formatted
from senselab_core.kernel.identity import ContentIdentity
from senselab_core.kernel.signals import BlobStamp, FileStamp, Hex64, SourcePath
from senselab_core.kernel.time import TimeAnchor

__all__ = ["BlobStamp", "ClipSpan", "Video", "VideoBlob", "container_header"]


class ClipSpan(Frozen):
    """The span of a clip: its source's frames at or after `start_ns` and before `end_ns`, on the source's clock."""

    start_ns: NonNegativeNs
    end_ns: NonNegativeNs

    @model_validator(mode="after")
    def _not_empty(self) -> Self:
        if self.end_ns <= self.start_ns:
            raise ValueError(f"a clip's span ends after it starts, got [{self.start_ns}, {self.end_ns})")
        return self


def _clip_fields(span: ClipSpan | None, frames_root: str | None) -> None:
    if (span is None) != (frames_root is None):
        raise ValueError("a clip has both a span and a frames root, and a whole video neither")


class Video(Formatted):
    """A container file read lazily: its absolute path, the stamp of its bytes and the clock of its streams.

    `identity` is `"content:" + identity_digest("video-file@1", {"content": <the root of the file's content
    identity>})`, derived by validation: omitted, it is filled in; supplied, it must equal the derived one. The path
    and the stamp's stat fields are not in it, so one file at two paths is one identity. `anchor` ties the clock, whose
    zero is the container's start, to absolute time. The host reads only the bytes; the streams are read by the task
    that decodes the file.

    A clip is the file's `span` (`ClipSpan`) with `frames_root`, the content root of the span's video frames and its
    length; it is identified by that root (`video-frames@7`), so equal frames from two files are one identity, and its
    clock's zero is the span's start. A clip's audio is no part of it: it is the crop of its source's demuxed `Audio`.
    """

    IDENTITY_TYPE: ClassVar[str] = "video"
    time_axis: ClassVar[str] = "frames"
    identity_ignore: ClassVar[tuple[str, ...]] = ("identity", "anchor.*")

    format: FormatTag = "video@3.0"
    source: SourcePath
    stamp: FileStamp
    identity: ContentIdentity
    anchor: TimeAnchor
    span: ClipSpan | None = None
    frames_root: Hex64 | None = None

    if TYPE_CHECKING:

        def __init__(  # noqa: PLR0913 - keyword-only, one argument per field
            self,
            *,
            source: str,
            stamp: FileStamp,
            anchor: TimeAnchor,
            identity: str | None = None,
            span: ClipSpan | None = None,
            frames_root: str | None = None,
        ) -> None:
            """Validate the fields, deriving `identity` or checking the one supplied."""

    @field_validator("source")
    @classmethod
    def _absolute(cls, value: str) -> str:
        if not posixpath.isabs(value):
            raise ValueError(
                f"a video's path is absolute, got {value!r}: a worker does not share the caller's directory"
            )
        return value

    @model_validator(mode="wrap")
    @classmethod
    def _derive_identity(cls, data: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        if isinstance(data, Mapping):
            stamp = data.get("stamp")
            content = stamp.get("content") if isinstance(stamp, Mapping) else getattr(stamp, "content", None)
            if content is not None:
                derived = cls.identity_of(content, data.get("frames_root"))
                supplied = data.get("identity")
                if supplied is not None and supplied != derived:
                    raise ValueError(f"identity {supplied!r} is not the content identity {derived!r}")
                data = {**data, "identity": derived}
        return handler(data)

    @model_validator(mode="after")
    def _container_stamp(self) -> Self:
        if self.stamp.header != container_header():
            raise ValueError("a video's stamp is of the container's bytes: its header is the container header")
        _clip_fields(self.span, self.frames_root)
        return self

    @classmethod
    def identity_of(cls, content: str, frames_root: str | None = None) -> str:
        """Return the identity of a video whose file's content identity root is `content`, or of a clip's frames."""
        return video_identity(content) if frames_root is None else video_frames_identity(frames_root)

    @classmethod
    def from_stamp(cls, source: str, stamp: FileStamp, absolute_start_ns: int | None = None) -> Self:
        """Return the video of the file at `source`, its clock named by its identity."""
        identity = cls.identity_of(stamp.content)
        anchor = TimeAnchor(clock_id=identity, absolute_start_ns=absolute_start_ns)
        return cls(source=source, stamp=stamp, anchor=anchor, identity=identity)


def clip_span(value: object) -> tuple[int, int, str] | None:
    """Return the span in ns on its source's clock and the content root of its source of a clip, None of any other."""
    if not isinstance(value, Video) or value.span is None:
        return None
    return value.span.start_ns, value.span.end_ns, value.stamp.content


class VideoBlob(Formatted):
    """A video as a store entry holds it: the path of its file under the store's blobs, its stamp and its clock.

    It names no absolute path and no stat field, so an entry is the same wherever its store is. A clip of the blob
    carries its `span` and `frames_root`.
    """

    format: FormatTag = "video-blob@3.0"
    port_value: ClassVar[bool] = False

    blob: NonEmptyStr
    stamp: BlobStamp
    anchor: TimeAnchor
    span: ClipSpan | None = None
    frames_root: Hex64 | None = None

    @model_validator(mode="after")
    def _clip(self) -> Self:
        _clip_fields(self.span, self.frames_root)
        return self
