"""Video: a stamped container file. Its streams and frames are read by a task in its env, never by the kernel."""

import posixpath
from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, Self

from pydantic import ModelWrapValidatorHandler, field_validator, model_validator
from senselab_worker.digest import identity_digest

from senselab_core.kernel.formats import FormatTag, Formatted
from senselab_core.kernel.identity import ContentIdentity
from senselab_core.kernel.signals import FileStamp, SourcePath
from senselab_core.kernel.time import TimeAnchor

CONTAINER_TAG = "video-info@1"
"""The identity tag of a container stamp's header, which describes no stream: the digest of an empty description."""
VIDEO_FILE_TAG = "video-file@1"
"""The identity tag of a video file: its content root."""


def container_header() -> str:
    """Return the `header` of a container stamp: a stamp of a container's bytes describes no stream."""
    return identity_digest(CONTAINER_TAG, {})


class Video(Formatted):
    """A container file read lazily: its absolute path, the stamp of its bytes and the clock of its streams.

    `identity` is `"content:" + identity_digest("video-file@1", {"content": <the root of the file's content
    identity>})`, derived by validation: omitted, it is filled in; supplied, it must equal the derived one. The path
    and the stamp's stat fields are not in it, so one file at two paths is one identity. `anchor` ties the clock,
    whose zero is the container's start, to absolute time. The host reads only the bytes; the streams are read by the
    task that decodes the file.
    """

    IDENTITY_TYPE: ClassVar[str] = "video"
    identity_ignore: ClassVar[tuple[str, ...]] = ("identity", "anchor.*")

    format: FormatTag = "video@1.0"
    source: SourcePath
    stamp: FileStamp
    identity: ContentIdentity
    anchor: TimeAnchor

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            source: str,
            stamp: FileStamp,
            anchor: TimeAnchor,
            identity: str | None = None,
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
                derived = cls.identity_of(content)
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
    def identity_of(cls, content: str) -> str:
        """Return the identity of a video whose file's content identity root is `content`."""
        return "content:" + identity_digest(VIDEO_FILE_TAG, {"content": content})

    @classmethod
    def from_stamp(cls, source: str, stamp: FileStamp, absolute_start_ns: int | None = None) -> Self:
        """Return the video of the file at `source`, its clock named by its identity."""
        identity = cls.identity_of(stamp.content)
        anchor = TimeAnchor(clock_id=identity, absolute_start_ns=absolute_start_ns)
        return cls(source=source, stamp=stamp, anchor=anchor, identity=identity)
