"""`Sequenced`: the port protocol that a regular series and a video both implement, so one task cuts either."""

from pathlib import Path

import numpy
import pytest
from senselab_core.kernel.declare import kernel_types
from senselab_core.kernel.graph import _accepts
from senselab_core.kernel.media import Video
from senselab_core.kernel.port_types import PORT_PROTOCOLS
from senselab_core.kernel.signals import Audio, RegularGroup, Sequenced
from senselab_core.testing.synth_video import synth_video

pytestmark = pytest.mark.logic


def test_sequenced_is_a_port_protocol() -> None:
    """A task may name `Sequenced` for a port, and a graph names it by its class name."""
    assert Sequenced in PORT_PROTOCOLS and kernel_types()["Sequenced"] is Sequenced


def test_series_and_video_implement_it_with_their_time_axis(tmp_path: Path) -> None:
    """A group, an audio and a video are `Sequenced`; each says whether its axis is samples or frames."""
    audio = Audio.from_array(numpy.zeros((1, 8), dtype=numpy.float32), 8000)
    video = synth_video(tmp_path / "a.avi", frames=3)
    assert isinstance(audio, Sequenced) and isinstance(video, Sequenced)
    assert audio.time_axis == "samples" and video.time_axis == "frames"
    assert RegularGroup.time_axis == "samples" and Video.time_axis == "frames"


def test_a_regular_series_is_sequenced_and_a_video_is_not_a_regular_series() -> None:
    """`RegularSeries` extends `Sequenced`, so a `Sequenced` port takes an audio or a video; a video has no samples."""
    assert _accepts("Audio", "Sequenced") and _accepts("Video", "Sequenced")
    assert _accepts("RegularSeries", "Sequenced") and not _accepts("Sequenced", "RegularSeries")
    assert not _accepts("Video", "RegularSeries") and not _accepts("Text", "Sequenced")
