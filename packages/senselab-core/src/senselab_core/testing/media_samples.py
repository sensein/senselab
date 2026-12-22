"""Samples of the video types and the blob store's policy, for the value contracts."""

from collections.abc import Callable

from senselab_core.kernel.media import ClipSpan, Video, VideoBlob
from senselab_core.kernel.signals import BlobStamp, FileStamp
from senselab_core.runtime.blobs import KeepPolicy
from senselab_core.testing.synth_video import scratch_directory, synth_video

Register = Callable[..., None]

SAMPLE_FRAMES = (3, 4)
"""The frame counts of the two sample videos: two files of different content."""


def _videos() -> list[Video]:
    return [synth_video(scratch_directory() / f"{n}.avi", frames=n) for n in SAMPLE_FRAMES]


def _blob_stamps() -> list[BlobStamp]:
    return [BlobStamp.model_validate(v.stamp.model_dump(exclude={"mtime_ns", "inode", "device"})) for v in _videos()]


def register_media_samples(register: Register) -> None:
    """Register samples of the video types, their stamps and `KeepPolicy` (`values.register_samples`)."""
    register(
        Video,
        _videos,
        invalid_updates=[{"source": "relative.avi"}, {"identity": "content:" + "f" * 64}, {"anchor": {"clock_id": ""}}],
    )
    register(
        ClipSpan,
        lambda: [ClipSpan(start_ns=0, end_ns=40_000_000), ClipSpan(start_ns=40_000_000, end_ns=120_000_000)],
        invalid_updates=[{"start_ns": -1}, {"end_ns": 0}],
    )
    register(
        FileStamp,
        lambda: [v.stamp for v in _videos()],
        invalid_updates=[{"size": -1}, {"chunk_size": 0}, {"chunks": ()}],
    )
    register(BlobStamp, _blob_stamps, invalid_updates=[{"size": -1}, {"chunk_size": 0}, {"chunks": ()}])
    register(
        VideoBlob,
        lambda: [
            VideoBlob(blob=f"{s.content}/{s.content}.mp4", stamp=s, anchor=v.anchor)
            for s, v in zip(_blob_stamps(), _videos(), strict=True)
        ],
        invalid_updates=[{"blob": ""}, {"anchor": {"clock_id": ""}}],
    )
    register(
        KeepPolicy,
        lambda: [KeepPolicy.load_default(), KeepPolicy(stale_reads_max=1)],
        invalid_updates=[{"stale_reads_max": 0}, {"stale_reads_max": "8"}],
    )
