"""A stub frame reader that shows the images it is given, of any size, in place of those of the file."""

from collections.abc import Sequence

import numpy
from senselab.multimodal.frames import StubFrames, Timeline, timeline_of
from senselab_core.testing.synth_video import AVI_FPS
from senselab_worker.units import NS_PER_S


class Shown(StubFrames):
    """The frames `images`, `(height, width, 3)` BGR, at the rate of a synthetic video."""

    def __init__(self, images: Sequence[numpy.ndarray]) -> None:
        """Hold the images; the video given to the reader has as many frames."""
        self._images = list(images)

    def read(self, data: bytes) -> tuple[Timeline, list[numpy.ndarray]]:  # type: ignore[override]  # noqa: ARG002
        """Return the timeline of the images, and them."""
        return timeline_of([i * NS_PER_S // AVI_FPS for i in range(len(self._images))], None), self._images
