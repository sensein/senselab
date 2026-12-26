"""`multimodal.frames.PyAvFrames.scan` in the env of `video.tiles`, against the stub reader on the same files."""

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
SCAN = """
import pickle
import shutil
import sys
from pathlib import Path

import numpy
from senselab.multimodal.frames import PyAvFrames
from senselab_worker.faults import ContentFault

engine, answers = PyAvFrames(), []
for video, indices, more, replacement in pickle.loads(Path(sys.argv[1]).read_bytes()):
    found = {}
    try:
        size, line = engine.size(video), engine.timeline(video)
        if replacement:
            shutil.copyfile(replacement, video["source"])
        engine.scan(video, line, numpy.array(indices, dtype=numpy.int64), found.__setitem__, **more)
        answers.append((size, found))
    except ContentFault as fault:
        answers.append(str(fault))
Path(sys.argv[2]).write_bytes(pickle.dumps(answers))
"""
"""Answers each `(video, positions, options, replacement)` with the video's size and its frames by position, or a fault.

`replacement` is a file copied over the video once its timeline is read."""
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
    """Of a video and of a clip, in order or by seeking: each position once, ascending, with the frame's pixels.

    The stub gives a frame's rows as the file stores them, the last one first.
    """
    video = wire_form(synth_video(tmp_path / "v.avi", frames=FRAMES, seed=5))
    clip = _clip(in_env, video, (3 * STEP, 9 * STEP))
    asked = [(v, at, {"sparse": s}, None) for v, at in ((video, [9, 2, 2, 5]), (clip, [0, 5])) for s in (False, True)]
    pixels = StubFrames().pixels(video, numpy.arange(FRAMES))[:, ::-1]
    given = [([2, 5, 9], [2, 5, 9])] * 2 + [([0, 5], [3, 8])] * 2
    for (_, found), (positions, expected) in zip(in_env(SCAN, asked), given, strict=True):
        assert list(found) == positions
        assert numpy.array_equal(numpy.stack(list(found.values())), pixels[expected])


def test_pyav_scales_reads_gray_and_reads_nothing_when_asked_nothing(in_env: InEnv, tmp_path: Path) -> None:
    """A scale halves the 16-pixel sides; gray frames have no channel axis; no position, no frame."""
    video = wire_form(synth_video(tmp_path / "v.avi", frames=FRAMES, seed=5))
    options: list[dict[str, Any]] = [{"scale": 0.5}, {"scale": 0.5, "layout": "gray"}, {"layout": "gray"}]
    *read, (size, nothing) = in_env(SCAN, [*((video, [0], more, None) for more in options), (video, [], {}, None)])
    assert [found[0].shape for _, found in read] == [(8, 8, 3), (8, 8), (16, 16)]
    assert {found[0].dtype for _, found in read} == {numpy.dtype(numpy.uint8)}
    assert size == (16, 16) and nothing == {}


def test_pyav_refuses_a_position_past_the_end_and_a_file_that_changed(in_env: InEnv, tmp_path: Path) -> None:
    """Both are content faults, the second when other bytes are at the path after the timeline was read."""
    video = wire_form(synth_video(tmp_path / "v.avi", frames=FRAMES, seed=1))
    synth_video(tmp_path / "other.avi", frames=FRAMES, seed=2)
    past = [(video, [FRAMES], {"sparse": sparse}, None) for sparse in (False, True)]
    *ends, changed = in_env(SCAN, [*past, (video, [0], {}, str(tmp_path / "other.avi"))])
    assert all(isinstance(fault, str) and f"holds {FRAMES} frames" in fault for fault in ends), ends
    assert isinstance(changed, str), "the scan read a file other than the one stamped"
