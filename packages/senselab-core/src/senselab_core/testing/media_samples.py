"""Samples of the video types, for the value contracts."""

from collections.abc import Callable

from senselab_core.kernel.media import Video
from senselab_core.kernel.signals import FileStamp
from senselab_core.testing.synth_video import scratch_directory, synth_video

Register = Callable[..., None]

SAMPLE_FRAMES = (3, 4)
"""The frame counts of the two sample videos: two files of different content."""


def _videos() -> list[Video]:
    return [synth_video(scratch_directory() / f"{n}.avi", frames=n) for n in SAMPLE_FRAMES]


def register_media_samples(register: Register) -> None:
    """Register samples of `Video`, its streams and `FileStamp` with `register` (`values.register_samples`)."""
    register(
        Video,
        _videos,
        invalid_updates=[{"source": "relative.avi"}, {"identity": "content:" + "f" * 64}, {"anchor": {"clock_id": ""}}],
    )
    register(
        FileStamp,
        lambda: [v.stamp for v in _videos()],
        invalid_updates=[{"size": -1}, {"chunk_size": 0}, {"chunks": ()}],
    )
