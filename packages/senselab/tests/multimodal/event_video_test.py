"""`senselab.testing.event_video`: what each frame and sample of a synthetic event video holds, and the file written."""

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE  # noqa: F401 - fills the registry
from senselab.testing import event_video
from senselab.testing.event_video import EventVideo, spread, write
from senselab_core.kernel.declare import REGISTRY
from senselab_core.runtime.call import packaged
from senselab_core.testing.workers import RealWorkers

WRITE_AND_READ = """
import importlib.util
import json
import sys
from pathlib import Path

import av
import numpy
from senselab.multimodal.frames import rgb, upright

spec = importlib.util.spec_from_file_location("event_video", sys.argv[3])
sys.modules[spec.name] = made = importlib.util.module_from_spec(spec)
spec.loader.exec_module(made)
given = json.loads(sys.argv[2])
video = made.EventVideo(**{**given, "size": tuple(given["size"]), "events": tuple(map(tuple, given["events"]))})
path = made.write(video, Path(sys.argv[1]))
found = {"times_ms": [], "square": [], "sizes": [], "layout": None, "loud": None}
held = None
with av.open(str(path)) as file:
    found["layout"] = file.streams.video[0].codec_context.pix_fmt
    for frame in file.decode(video=0):
        found["times_ms"].append(round(frame.time * 1000))
        frame, held = upright(frame, held)
        image = numpy.asarray(rgb(frame)).astype(int)
        height, width = image.shape[:2]
        middle = image[height // 2, width // 2]
        found["square"].append(bool(middle[0] - middle[1] > 100))
        found["sizes"].append([width, height])
if video.sound:
    with av.open(str(path)) as file:
        parts = [numpy.asarray(f.to_ndarray(), dtype=float).ravel() / (32768 if "s16" in f.format.name else 1)
                 for f in file.decode(audio=0)]
    samples = numpy.concatenate(parts)
    found["loud"] = [bool(numpy.abs(samples[k * 4800 + 1200 : k * 4800 + 3600]).max() > 0.1) for k in range(20)]
print(json.dumps(found))
"""
"""Writes a video in a worker's env, which holds no testing module: the generator is loaded from its file."""


@pytest.mark.logic
def test_events_are_spread_evenly_and_lie_in_the_video() -> None:
    """The starts are evenly spaced over the time an event fits in, from near the start to near the end."""
    found = spread(30.0, 24, 3.0)
    starts = numpy.array([a for a, _ in found])
    assert len(found) == 24 and all(0 <= a and b <= 30.0 and round(b - a, 6) == 3.0 for a, b in found)
    assert numpy.allclose(numpy.diff(starts), 27.0 / 24, atol=0.11)
    assert starts[0] < 27.0 / 24 and starts[-1] > 27.0 - 27.0 / 24


@pytest.mark.logic
def test_a_frame_shows_the_square_during_the_events_alone() -> None:
    """The square is in the middle from an event's start to before its end; the bar moves with every frame."""
    video = EventVideo(size=(64, 48), seconds=2.0, events=((0.5, 1.0),), rate=10)
    shown = [video.image(i, t) for i, t in enumerate(video.times_ms)]
    assert [bool(image[24, 32, 1] < 50) for image in shown] == [0.5 <= i / 10 < 1.0 for i in range(20)]
    assert not (shown[0] == shown[19]).all()


@pytest.mark.logic
def test_the_bars_phase_changes_the_picture_and_not_the_square() -> None:
    """Two phases give one square and two places of the bar."""
    a, b = (EventVideo(size=(160, 90), seconds=1.0, events=((0.0, 1.0),), bar_phase=p).image(0, 0) for p in (0, 40))
    assert (a[:70] == b[:70]).all() and not (a == b).all()


@pytest.mark.logic
def test_the_tone_sounds_during_the_events_alone() -> None:
    """The samples are zero outside the events."""
    tone = EventVideo(size=(64, 48), seconds=1.0, events=((0.25, 0.5),), sound=True).tone(1000 * 16)
    assert numpy.abs(tone[4000:8000]).max() > 0.2
    assert not tone[:4000].any() and not tone[8000:].any()


@pytest.mark.logic
def test_uneven_times_keep_their_order_and_are_the_same_each_time() -> None:
    """A jittered video starts at 0, its times rise, and they differ from the even ones."""
    video = EventVideo(size=(64, 48), seconds=2.0, jitter=0.4)
    assert video.times_ms[0] == 0 and (numpy.diff(video.times_ms) > 0).all()
    assert video.times_ms == video.times_ms != EventVideo(size=(64, 48), seconds=2.0).times_ms


@pytest.mark.logic
@pytest.mark.parametrize(
    "wrong",
    [{"size": (63, 48)}, {"events": ((1.0, 3.0),)}, {"events": ((1.0, 1.0),)}, {"rotation": 45}, {"jitter": 0.5}],
)
def test_a_video_that_cannot_be_made_is_refused(wrong: dict[str, Any]) -> None:
    """An odd side, an event outside the video or of no length, a turn that is no quarter and a wide jitter."""
    with pytest.raises(ValueError):
        EventVideo(**{"size": (64, 48), "seconds": 2.0, **wrong})


@pytest.mark.env
@pytest.mark.parametrize(
    ("name", "given"),
    [
        ("plain.mkv", {}),
        ("tone.mkv", {"sound": True}),
        ("tone.mp4", {"sound": True}),
        ("right.mp4", {"rotation": 90}),
        ("over.mp4", {"rotation": 180}),
        ("left.mp4", {"rotation": 270}),
        ("full.mkv", {"pixel_format": "yuv444p"}),
        ("uneven.mkv", {"jitter": 0.4}),
    ],
)
def test_a_file_shows_its_events_upright_at_its_times(
    real_worker: RealWorkers, tmp_path: Path, name: str, given: dict[str, Any]
) -> None:
    """The frames read are at the times described, upright, with the square and the tone during the events."""
    described = {"size": [96, 64], "seconds": 2.0, "events": [[0.5, 1.0]], **given}
    [backend] = [b for b in REGISTRY.backends("video.sample_frames") if b.name == "pyav"]
    python = packaged().open_env(backend, real_worker.profile, real_worker.device).python
    done = subprocess.run(
        [str(python), "-I", "-c", WRITE_AND_READ, str(tmp_path / name), json.dumps(described), event_video.__file__],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    found = json.loads(done.stdout.splitlines()[-1])
    video = EventVideo(**{**described, "size": (96, 64), "events": ((0.5, 1.0),)})
    assert found["times_ms"] == video.times_ms
    assert found["square"] == [video.on(t) for t in video.times_ms]
    assert set(map(tuple, found["sizes"])) == {(96, 64)}
    assert found["layout"] == video.pixel_format
    if video.sound:
        assert found["loud"] == [5 <= k < 10 for k in range(20)]


@pytest.mark.logic
def test_a_rotation_needs_a_container_that_states_it(tmp_path: Path) -> None:
    """A rotated video is refused for a file whose header has no display matrix, before anything is written."""
    with pytest.raises(ValueError, match="rotated"):
        write(EventVideo(size=(64, 48), seconds=1.0, rotation=90), tmp_path / "a.mkv")
    assert not list(tmp_path.iterdir())
