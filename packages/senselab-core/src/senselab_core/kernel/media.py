"""Video: a stamped container file. Its streams and frames are read by a task in its env, never by the kernel."""

import posixpath
from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, Self

from pydantic import ModelWrapValidatorHandler, field_validator, model_validator
from senselab_worker.files import container_header, video_frames_identity, video_identity

from senselab_core.kernel._base import NonEmptyStr
from senselab_core.kernel.formats import FormatTag, Formatted
from senselab_core.kernel.identity import ContentIdentity
from senselab_core.kernel.signals import BlobStamp, FileStamp, Hex64, SourcePath
from senselab_core.kernel.time import TimeAnchor

__all__ = ["BlobStamp", "Video", "VideoBlob", "container_header"]


class Video(Formatted):
    """A container file read lazily: its absolute path, the stamp of its bytes and the clock of its streams.

    `identity` is `"content:" + identity_digest("video-file@1", {"content": <the root of the file's content
    identity>})`, derived by validation: omitted, it is filled in; supplied, it must equal the derived one. A video
    with a `frames_root`, the content root of its decoded frames, is identified by them instead
    (`video-frames@1`), so equal frames in two files are one identity. The path and the stamp's stat fields are not in
    it, so one file at two paths is one identity. `anchor` ties the clock, whose zero is the container's start, to
    absolute time. The host reads only the bytes; the streams are read by the task that decodes the file.
    """

    IDENTITY_TYPE: ClassVar[str] = "video"
    time_axis: ClassVar[str] = "frames"
    identity_ignore: ClassVar[tuple[str, ...]] = ("identity", "anchor.*")

    format: FormatTag = "video@2.0"
    source: SourcePath
    stamp: FileStamp
    identity: ContentIdentity
    anchor: TimeAnchor
    frames_root: Hex64 | None = None

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            source: str,
            stamp: FileStamp,
            anchor: TimeAnchor,
            identity: str | None = None,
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
        return self

    @classmethod
    def identity_of(cls, content: str, frames_root: str | None = None) -> str:
        """Return the identity of a video whose file's content identity root is `content`, or of its frames."""
        return video_identity(content) if frames_root is None else video_frames_identity(frames_root)

    @classmethod
    def from_stamp(cls, source: str, stamp: FileStamp, absolute_start_ns: int | None = None) -> Self:
        """Return the video of the file at `source`, its clock named by its identity."""
        identity = cls.identity_of(stamp.content)
        anchor = TimeAnchor(clock_id=identity, absolute_start_ns=absolute_start_ns)
        return cls(source=source, stamp=stamp, anchor=anchor, identity=identity)


class VideoBlob(Formatted):
    """A video as a store entry holds it: the path of its file under the store's blobs, its stamp and its clock.

    It names no absolute path and no stat field, so an entry is the same wherever its store is.
    """

    format: FormatTag = "video-blob@2.0"
    port_value: ClassVar[bool] = False

    blob: NonEmptyStr
    stamp: BlobStamp
    anchor: TimeAnchor
    frames_root: Hex64 | None = None
