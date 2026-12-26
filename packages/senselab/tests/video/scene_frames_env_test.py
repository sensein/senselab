"""`video.sample_frames` and `video.frame_metrics` over real containers in the locked `av` env."""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import scene_fixture
from senselab.video.tasks.frame_metrics import pyav as metrics
from senselab.video.tasks.frame_metrics.api import FrameMetricsParams
from senselab.video.tasks.sample_frames.api import SampleFramesParams
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.call import packaged
from senselab_core.testing.workers import RealWorkers

pytestmark = [pytest.mark.env, pytest.mark.model]

HERE = Path(__file__).resolve().parent
GOLDEN = json.loads((HERE / "data" / "scene_1x.json").read_text())
MAKE = """
import sys
from fractions import Fraction

import av

sys.path.insert(0, sys.argv[1])
import scene_fixture

kind, path = sys.argv[2:4]
if kind == "recording":
    shown = [pixels for _, pixels in scene_fixture.recording()]
else:
    shown = [scene_fixture.images()[kind]] * 3
out = av.open(path, "w")
stream = out.add_stream("ffv1", rate=10)
stream.width, stream.height, stream.pix_fmt = shown[0].shape[1], shown[0].shape[0], "bgr0"
stream.gop_size = 10
for i, pixels in enumerate(shown):
    frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
    frame.pts, frame.time_base = i, Fraction(1, 10)
    for packet in stream.encode(frame):
        out.mux(packet)
for packet in stream.encode():
    out.mux(packet)
out.close()
"""
"""Writes a lossless video of the synthetic frames, so the frames read back are the ones 1.x was measured on."""


def _video(real_worker: RealWorkers, directory: Path, kind: str) -> Video:
    [backend] = REGISTRY.backends("video.sample_frames")
    python = packaged().open_env(backend, real_worker.profile, real_worker.device).python
    path = directory / f"{kind}.mkv"
    done = subprocess.run(
        [str(python), "-I", "-c", MAKE, str(HERE), kind, str(path)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return video_io.open_video(path)


def _run(real_worker: RealWorkers, task: str, port: str, video: Any, params: Any) -> dict[str, Any]:  # noqa: ANN401
    item = {"id": "a", "inputs": {port: wire_form(video)}}
    [result] = real_worker(task, "pyav").run([item], {**params, "backend_params": {}})
    assert "outputs" in result, result.get("error")
    return {name: from_wire_form(form) for name, form in result["outputs"].items() if isinstance(form, dict)}


def test_the_frames_of_a_file_are_those_1x_keeps(real_worker: RealWorkers, tmp_path: Path) -> None:
    """Over a decoded file the frames, reasons and distances are 1.x's."""
    video = _video(real_worker, tmp_path, "recording")
    params = SampleFramesParams.model_validate({"interval_s": 10.0}).model_dump(mode="json")
    found = _run(real_worker, "video.sample_frames", "video", video, params)["frames"]
    assert isinstance(found, Intervals) and found.values is not None
    old = GOLDEN["samples"]["cuts"]
    assert list(zip(found.start_ns.tolist(), found.label.tolist(), strict=True)) == [(t, label) for t, label, _ in old]
    assert found.values[1:, 0].tolist() == pytest.approx([d for _, _, d in old[1:]], abs=1e-12)


def test_the_measures_of_a_file_are_those_of_its_frames(real_worker: RealWorkers, tmp_path: Path) -> None:
    """Each decoded frame measures as the frame it was made from, whole and in the reduced size of a long side."""
    video = _video(real_worker, tmp_path, "dark")
    given = FrameMetricsParams.model_validate({"tiles": scene_fixture.TILES})
    found = _run(real_worker, "video.frame_metrics", "video", video, given.model_dump(mode="json"))
    measures, tiles = found["measures"], found["tiles"]
    assert isinstance(measures, Intervals) and measures.values is not None and len(measures.values) == 3
    direct = metrics.measures(scene_fixture.images()["dark"], given.model_dump(mode="json"))
    assert measures.values[2].tolist() == pytest.approx(direct, rel=1e-6)
    assert isinstance(tiles, Intervals) and tiles.values is not None
    assert tiles.values[:, 1].tolist() == [0.0, 1.0] * 3
    halved = given.model_copy(update={"long_side_px": 240}).model_dump(mode="json")
    small = _run(real_worker, "video.frame_metrics", "video", video, halved)["measures"]
    assert isinstance(small, Intervals) and small.values is not None
    assert small.values[0, 0] == pytest.approx(direct[0], abs=0.01) and small.values[0, 2] != direct[2]


def test_the_sampled_frames_are_cut_into_clips_of_one_frame(real_worker: RealWorkers, tmp_path: Path) -> None:
    """`signal.crop` over the sampled rows gives a clip per frame, and each clip measures as one frame."""
    video = _video(real_worker, tmp_path, "recording")
    params = SampleFramesParams.model_validate({"interval_s": 10.0}).model_dump(mode="json")
    spans = _run(real_worker, "video.sample_frames", "video", video, params)["frames"]
    item = {"id": "a", "inputs": {"series": wire_form(video), "spans": wire_form(spans)}}
    [cut] = real_worker("signal.crop", "pyav").run([item], {"pad_s": 0.0, "backend_params": {}})
    clips = [from_wire_form(form) for form in cut["outputs"]["clips"]]
    assert len(clips) == len(spans.label) and not any(isinstance(c, Absent) for c in clips)
    given = FrameMetricsParams().model_dump(mode="json")
    frames = dict(scene_fixture.recording())
    for clip, start in zip(clips, spans.start_ns.tolist(), strict=True):
        assert isinstance(clip, Video)
        held = clip.model_copy(update={"stamp": video_io.stamp(clip.source)})
        found = _run(real_worker, "video.frame_metrics", "video", held, given)["measures"]
        assert isinstance(found, Intervals) and found.values is not None and len(found.values) == 1
        assert found.values[0].tolist() == pytest.approx(metrics.measures(frames[start], given), rel=1e-6)
