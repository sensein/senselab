"""Video: a stamped container file with the metadata of its streams. Frames are not decoded."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal, Self

from pydantic import Field, ModelWrapValidatorHandler, model_validator
from senselab_worker.digest import identity_digest

from senselab_core.kernel._base import Frozen, Nanoseconds, NonEmptyStr, NonNegativeNs, Rate
from senselab_core.kernel.formats import FormatTag, Formatted
from senselab_core.kernel.identity import ContentIdentity
from senselab_core.kernel.signals import FileStamp, SourcePath
from senselab_core.kernel.time import TimeAnchor

STREAMS_TAG = "video-info@1"
"""The identity tag of a container's stream metadata, which a stamp's `header` is the digest of."""
VIDEO_FILE_TAG = "video-file@1"
"""The identity tag of a video file: its content root."""


class VideoStream(Frozen):
    """A video stream: its index in the container, codec, start and size.

    `start_ns` and `duration_ns` are on the container's timeline, which a container that records no start places at
    zero; `frames` and `frame_rate` are None when the container states none.
    """

    kind: Literal["video"] = "video"
    index: int = Field(ge=0)
    codec: NonEmptyStr
    start_ns: Nanoseconds
    duration_ns: NonNegativeNs | None
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    frame_rate: Rate | None
    frames: int | None = Field(ge=0)


class AudioStream(Frozen):
    """An audio stream: its index in the container, codec, start, sampling rate and channel count."""

    kind: Literal["audio"] = "audio"
    index: int = Field(ge=0)
    codec: NonEmptyStr
    start_ns: Nanoseconds
    duration_ns: NonNegativeNs | None
    sampling_rate: Rate
    channels: int = Field(ge=1)


Stream = Annotated[VideoStream | AudioStream, Field(discriminator="kind")]


def streams_header(streams: tuple[VideoStream | AudioStream, ...]) -> str:
    """Return the digest of `streams`, in order, as a stamp records it in `header`."""
    return identity_digest(STREAMS_TAG, [s.model_dump() for s in streams])


class Video(Formatted):
    """A container file read lazily: its path, the stamp of its bytes, its streams and the clock they share.

    `identity` is `"content:" + identity_digest("video-file@1", {"content": <the root of the file's content
    identity>})`, derived by validation: omitted, it is filled in; supplied, it must equal the derived one. The path
    and the stamp's stat fields are not in it, so one file at two paths is one identity. `anchor` ties the clock,
    whose zero is the container's start (`start_ns`), to absolute time. `stamp.header` is the digest of `streams`
    (`streams_header`), so the streams are the ones the stamp was taken under.
    """

    IDENTITY_TYPE: ClassVar[str] = "video"
    identity_ignore: ClassVar[tuple[str, ...]] = ("identity", "anchor.*")

    format: FormatTag = "video@1.0"
    source: SourcePath
    stamp: FileStamp
    streams: tuple[Stream, ...] = Field(min_length=1)
    identity: ContentIdentity
    anchor: TimeAnchor

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            source: str,
            stamp: FileStamp,
            streams: tuple[VideoStream | AudioStream, ...],
            anchor: TimeAnchor,
            identity: str | None = None,
        ) -> None:
            """Validate the fields, deriving `identity` or checking the one supplied."""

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
    def _check_streams(self) -> Self:
        indices = [s.index for s in self.streams]
        if len(set(indices)) != len(indices):
            raise ValueError(f"stream indices must be unique, got {indices}")
        if not self.video_streams:
            raise ValueError("a video has at least one video stream")
        if self.stamp.header != streams_header(self.streams):
            raise ValueError("the stamp's header is not the digest of these streams")
        return self

    @classmethod
    def identity_of(cls, content: str) -> str:
        """Return the identity of a video whose file's content identity root is `content`."""
        return "content:" + identity_digest(VIDEO_FILE_TAG, {"content": content})

    @classmethod
    def from_stamp(
        cls,
        source: str,
        stamp: FileStamp,
        streams: tuple[VideoStream | AudioStream, ...],
        absolute_start_ns: int | None = None,
    ) -> Self:
        """Return the video of the file at `source`, its clock named by its identity."""
        identity = cls.identity_of(stamp.content)
        anchor = TimeAnchor(clock_id=identity, absolute_start_ns=absolute_start_ns)
        return cls(source=source, stamp=stamp, streams=streams, anchor=anchor, identity=identity)

    @property
    def video_streams(self) -> tuple[VideoStream, ...]:
        """The video streams, in file order."""
        return tuple(s for s in self.streams if isinstance(s, VideoStream))

    @property
    def audio_streams(self) -> tuple[AudioStream, ...]:
        """The audio streams, in file order."""
        return tuple(s for s in self.streams if isinstance(s, AudioStream))

    @property
    def start_ns(self) -> int:
        """The container's start on its own timeline: the earliest start of its streams."""
        return min(s.start_ns for s in self.streams)
