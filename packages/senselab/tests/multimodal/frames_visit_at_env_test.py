"""`multimodal.frames.PyAvFrames.visit_at` in the env of `video.tiles`, against the stub reader on the same files."""

import pickle
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy
import pytest
import senselab.video.tasks.tiles.opencv_backend  # noqa: F401 - declares the backend
from senselab.multimodal.frames import StubFrames
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.call import packaged
from senselab_core.testing.synth_video import AVI_FPS, synth_video
from senselab_core.testing.workers import RealWorkers
from senselab_worker.files import clip_wire

pytestmark = pytest.mark.env

STEP = 1_000_000_000 // AVI_FPS
FRAMES = 12
VISIT = """
import pickle
import shutil
import sys
from pathlib import Path

import numpy
from senselab.multimodal.frames import PyAvFrames, gray, rgb
from senselab_worker.faults import ContentFault

engine, answers = PyAvFrames(), []
for video, indices, long_side, replacement in pickle.loads(Path(sys.argv[1]).read_bytes()):
    found = {}

    def see(index, t, frame, _):
        found[index, t] = rgb(frame), gray(frame, long_side)
        return True

    try:
        size, line = engine.size(video), engine.timeline(video)
        if replacement:
            shutil.copyfile(replacement, video["source"])
        engine.visit_at(video, see, line, numpy.array(indices, dtype=numpy.int64))
        answers.append((size, found))
    except ContentFault as fault:
        answers.append(str(fault))
Path(sys.argv[2]).write_bytes(pickle.dumps(answers))
"""
"""Answers each `(video, positions, long side of the gray, replacement)` with the video's size and its frames by
position and time, or a fault. `replacement` is a file copied over the video once its timeline is read."""
ROOT = """
import pickle
import sys
from pathlib import Path

from senselab.multimodal.frames import PyAvFrames

video, span = pickle.loads(Path(sys.argv[1]).read_bytes())
[(_, root)] = PyAvFrames().roots(video, [span])
Path(sys.argv[2]).write_bytes(pickle.dumps(root))
"""
"""Answers the root of a span of a video, which names a clip of it."""
InEnv = Callable[[str, object], Any]


@pytest.fixture
def in_env(real_worker: RealWorkers, tmp_path: Path) -> InEnv:
    """Run a script in the env on a pickled object, and return the object it answers."""

    def run(code: str, asked: object) -> Any:  # noqa: ANN401
        [backend] = REGISTRY.backends("video.tiles")
        python = str(packaged().open_env(backend, real_worker.profile, real_worker.device).python)
        given, answer = tmp_path / "asked.pickle", tmp_path / "answer.pickle"
        given.write_bytes(pickle.dumps(asked))
        command = [python, "-I", "-c", code, str(given), str(answer)]
        done = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
        assert done.returncode == 0, done.stderr[-2000:]
        return pickle.loads(answer.read_bytes())

    return run


def _clip(in_env: InEnv, video: dict[str, Any], span: tuple[int, int]) -> dict[str, Any]:
    bound = from_wire_form(clip_wire(video, span, in_env(ROOT, (video, span)), None))
    assert isinstance(bound, Video)
    return wire_form(bound.model_copy(update={"stamp": video_io.stamp(bound.source)}))


def test_pyav_gives_the_frames_the_stub_reads(in_env: InEnv, tmp_path: Path) -> None:
    """Of a video and of a clip: each position once, ascending, with its time on the item's clock and its pixels.

    The stub gives a frame's rows as the file stores them, the last one first.
    """
    video = wire_form(synth_video(tmp_path / "v.avi", frames=FRAMES, seed=5))
    clip = _clip(in_env, video, (3 * STEP, 9 * STEP))
    pixels = StubFrames().pixels(video, numpy.arange(FRAMES))[:, ::-1]
    answers = in_env(VISIT, [(video, [9, 2, 2, 5], None, None), (clip, [0, 5], None, None)])
    for (_, found), (positions, expected) in zip(answers, [([2, 5, 9], [2, 5, 9]), ([0, 5], [3, 8])], strict=True):
        assert list(found) == [(i, i * STEP) for i in positions]
        assert numpy.array_equal(numpy.stack([seen for seen, _ in found.values()]), pixels[expected])


def test_pyav_reads_gray_reduced_and_shows_nothing_when_asked_nothing(in_env: InEnv, tmp_path: Path) -> None:
    """A gray frame has no channel axis and is reduced to even sides; no position, no frame."""
    video = wire_form(synth_video(tmp_path / "v.avi", frames=FRAMES, seed=5))
    [(size, one), (_, half), (_, nothing)] = in_env(
        VISIT, [(video, [0], None, None), (video, [0], 8.9, None), (video, [], None, None)]
    )
    assert size == (16, 16) and nothing == {}
    assert [seen.shape for _, seen in (one[0, 0], half[0, 0])] == [(16, 16), (8, 8)]
    assert one[0, 0][1].dtype == numpy.uint8


def test_pyav_refuses_a_position_past_the_end_and_a_file_that_changed(in_env: InEnv, tmp_path: Path) -> None:
    """Both are content faults, the second when other bytes are at the path after the timeline was read."""
    video = wire_form(synth_video(tmp_path / "v.avi", frames=FRAMES, seed=1))
    synth_video(tmp_path / "other.avi", frames=FRAMES, seed=2)
    past, changed = in_env(VISIT, [(video, [FRAMES], None, None), (video, [0], None, str(tmp_path / "other.avi"))])
    assert isinstance(past, str) and f"holds {FRAMES} frames" in past
    assert isinstance(changed, str), "a file other than the one stamped was read"
