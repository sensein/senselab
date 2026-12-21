"""`signal.windows` and `signal.crop` over a `Video` in the locked `av` env: PyAV on real containers."""

import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from senselab.signal.tasks.crop_pyav_backend import packaged_settings
from senselab_core.kernel.declare import REGISTRY, backend_label
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.call import packaged
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import batch_invariance_cases, probed_sizes, started_by
from senselab_core.testing.synth_video import synth_video, write_avi
from senselab_core.testing.workers import RealWorkers
from senselab_worker.faults import FaultClass
from senselab_worker.files import OUTPUT_DIR_KEY

pytestmark = [pytest.mark.env, pytest.mark.model]

NS = 1_000_000_000
FRAMES = 30
RATE = 25
STEP = NS // RATE
COST = "SENSELAB_FRAME_DIGEST_COST"
"""The environment variable naming the file the digest-cost measurement is written to; nothing is asserted about it."""
MAKE = """
import sys
from fractions import Fraction

import av
import numpy

directory = sys.argv[1]
frames, rate, width, height = (int(a) for a in sys.argv[2:6])
pix_fmt = sys.argv[6] if len(sys.argv) > 6 else "yuv420p"
out = av.open(directory + "/a.mp4", "w")
stream = out.add_stream("libx264", rate=rate)
stream.cctx.width, stream.cctx.height, stream.cctx.pix_fmt = width, height, pix_fmt
stream.cctx.options = {"threads": "1"}
rng = numpy.random.default_rng(3)
for i in range(frames):
    ramp = numpy.arange(height * width * 3).reshape(height, width, 3) // 7 + 9 * i
    pixels = numpy.clip(ramp, 0, 255).astype(numpy.uint8)
    pixels += rng.integers(0, 4, pixels.shape, dtype=numpy.uint8)
    frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
    frame.pts, frame.time_base = i, Fraction(1, rate)
    for packet in stream.encode(frame):
        out.mux(packet)
for packet in stream.encode():
    out.mux(packet)
out.close()
source = av.open(directory + "/a.mp4")
copy = av.open(directory + "/b.mkv", "w")
template = copy.add_stream_from_template(source.streams.video[0])
for packet in source.demux(source.streams.video[0]):
    if packet.dts is None:
        continue
    packet.stream = template
    copy.mux(packet)
copy.close()
"""
ROOT = """
import sys
from fractions import Fraction

import av
from senselab_worker.canonical import jcs_dumps
from senselab_worker.hashing import DEFAULT_CHUNK_SIZE, chunk_digest, content_root

opened = av.open(sys.argv[1])
frames = [f for f in opened.decode(opened.streams.video[0])]
first = frames[0].pts * frames[0].time_base
stream = jcs_dumps({"layout": frames[0].format.name, "size": [frames[0].width, frames[0].height]})
for f in frames:
    t = round((f.pts * f.time_base - first) * 1_000_000_000)
    stream += t.to_bytes(8, "little", signed=True) + f.to_ndarray().tobytes()
stream += jcs_dumps({"frames": len(frames)})
chunks = [chunk_digest(stream[i : i + DEFAULT_CHUNK_SIZE]) for i in range(0, len(stream), DEFAULT_CHUNK_SIZE)]
print(content_root(DEFAULT_CHUNK_SIZE, chunks))
"""
COST_SCRIPT = """
import importlib.util
import json
import sys
import time
from fractions import Fraction

import av
import numpy

spec = importlib.util.spec_from_file_location("frames", sys.argv[1])
frames = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frames)
path, seconds, rate = sys.argv[2], int(sys.argv[3]), 30
width, height = 1280, 720
out = av.open(path, "w")
stream = out.add_stream("libx264", rate=rate)
stream.cctx.width, stream.cctx.height, stream.cctx.pix_fmt = width, height, "yuv420p"
stream.cctx.options = {"preset": "veryfast", "crf": "23"}
rng = numpy.random.default_rng(1)
base = rng.integers(0, 256, (height, width, 3), dtype=numpy.uint8)
for i in range(seconds * rate):
    frame = av.VideoFrame.from_ndarray(numpy.roll(base, i * 3, axis=1), format="rgb24")
    frame.pts, frame.time_base = i, Fraction(1, rate)
    for packet in stream.encode(frame):
        out.mux(packet)
for packet in stream.encode():
    out.mux(packet)
out.close()
started = time.perf_counter()
root = frames._decoded_root(__import__("pathlib").Path(path))
digest_s = time.perf_counter() - started
started = time.perf_counter()
count = sum(1 for _ in av.open(path).decode(video=0))
decode_s = time.perf_counter() - started
print(json.dumps({"frames": count, "seconds_of_video": seconds, "decode_and_digest_s": digest_s,
                  "decode_s": decode_s, "root": root}))
"""


def _python(real_worker: RealWorkers, task: str = "signal.crop") -> str:
    [backend] = [b for b in REGISTRY.backends(task) if b.name == "pyav"]
    return str(packaged().open_env(backend, real_worker.profile, real_worker.device).python)


def _in_env(python: str, code: str, *args: str) -> str:
    done = subprocess.run([python, "-I", "-c", code, *args], capture_output=True, text=True, check=True, timeout=600)
    return done.stdout


def _clips(
    python: str, directory: Path, frames: int = FRAMES, size: tuple[int, int] = (64, 48), pix_fmt: str = "yuv420p"
) -> tuple[Video, Video]:
    """Write one H.264 stream into an MP4 and, by copying its packets, a Matroska file, and open both."""
    directory.mkdir(exist_ok=True)
    _in_env(python, MAKE, str(directory), str(frames), str(RATE), str(size[0]), str(size[1]), pix_fmt)
    return video_io.open_video(directory / "a.mp4"), video_io.open_video(directory / "b.mkv")


def _params(out: Path, **more: Any) -> dict[str, Any]:  # noqa: ANN401 - a param
    return {
        "pad_s": 0.0,
        "backend_params": {"settings": packaged_settings().model_dump()},
        OUTPUT_DIR_KEY: str(out),
        **more,
    }


def _spans(video: Video, *pairs: tuple[int, int]) -> dict[str, Any]:
    import numpy  # noqa: PLC0415 - only the spans need it

    return wire_form(
        Intervals(
            start_ns=numpy.array([a * STEP for a, _ in pairs], dtype=numpy.int64),
            end_ns=numpy.array([b * STEP for _, b in pairs], dtype=numpy.int64),
            label=numpy.arange(len(pairs)),
            clock_id=video.anchor.clock_id,
            time_step_ns=STEP,
        )
    )


def _crop(real_worker: RealWorkers, video: Video, spans: dict[str, Any], out: Path, **more: Any) -> dict[str, Any]:  # noqa: ANN401
    out.mkdir(exist_ok=True)
    item = {"id": "a", "inputs": {"series": wire_form(video), "spans": spans}}
    [result] = real_worker("signal.crop", "pyav").run([item], _params(out, **more))
    return result


def test_the_clip_identity_is_the_root_of_the_frames_its_file_decodes_to(
    real_worker: RealWorkers, tmp_path: Path
) -> None:
    """The worker's root equals one computed apart from it by decoding the clip, and the file is H.264 in an MP4."""
    python = _python(real_worker)
    mp4, _ = _clips(python, tmp_path / "src")
    result = _crop(real_worker, mp4, _spans(mp4, (5, 15), (15, 30)), tmp_path / "out")
    assert "outputs" in result, result.get("error")
    clips = [from_wire_form(c) for c in result["outputs"]["clips"]]
    for clip in clips:
        assert isinstance(clip, Video) and clip.frames_root is not None
        assert clip.frames_root == _in_env(python, ROOT, clip.source).strip()
        assert clip.identity == Video.identity_of("", clip.frames_root)
    assert result["notes"] == [{"mode": "encode", "encoder": "libx264"}]


def test_equal_frames_from_two_containers_share_one_job(real_worker: RealWorkers, tmp_path: Path) -> None:
    """One stream in an MP4 and in a Matroska file: the clips of one span have one root and one identity."""
    python = _python(real_worker)
    mp4, mkv = _clips(python, tmp_path / "src")
    assert mp4.identity != mkv.identity and mp4.stamp.content != mkv.stamp.content
    first = _crop(real_worker, mp4, _spans(mp4, (5, 15)), tmp_path / "a")
    second = _crop(real_worker, mkv, _spans(mkv, (5, 15)), tmp_path / "b")
    [a], [b] = first["outputs"]["clips"], second["outputs"]["clips"]
    assert a["frames_root"] == b["frames_root"] and a["identity"] == b["identity"]
    other = _crop(real_worker, mkv, _spans(mkv, (6, 16)), tmp_path / "c")
    assert other["outputs"]["clips"][0]["identity"] != a["identity"]


def test_a_clip_holds_the_frames_of_its_span_at_the_source_times(real_worker: RealWorkers, tmp_path: Path) -> None:
    """The extents are the first frame and the one after the last; a pad widens them and stops at the video."""
    mp4, _ = _clips(_python(real_worker), tmp_path / "src")
    result = _crop(real_worker, mp4, _spans(mp4, (5, 15), (25, 30)), tmp_path / "a", pad_s=3 * STEP / NS)
    extents = from_wire_form(result["outputs"]["extents"])
    assert isinstance(extents, Intervals)
    assert extents.start_ns.tolist() == [2 * STEP, 22 * STEP] and extents.end_ns.tolist() == [18 * STEP, 30 * STEP]
    assert extents.time_step_ns == STEP


def test_windows_on_frame_times_of_a_real_container(real_worker: RealWorkers, tmp_path: Path) -> None:
    """The windows of an MP4 and of the Matroska file of the same stream are the same, edges on frame times."""
    mp4, mkv = _clips(_python(real_worker, "signal.windows"), tmp_path / "src")
    params: dict[str, Any] = {
        "length_s": 0.3,
        "hop_s": None,
        "tail": "pin",
        "min_tail_s": 0.0,
        "align": "frames",
        "backend_params": {},
    }
    found = []
    for video in (mp4, mkv):
        [result] = real_worker("signal.windows", "pyav").run(
            [{"id": "a", "inputs": {"series": wire_form(video)}}], params
        )
        windows = from_wire_form(result["outputs"]["windows"])
        assert isinstance(windows, Intervals) and windows.time_step_ns == STEP
        assert all(int(t) % STEP == 0 for t in (*windows.start_ns, *windows.end_ns))
        assert windows.end_ns[-1] == FRAMES * STEP
        found.append((windows.start_ns.tolist(), windows.end_ns.tolist()))
    assert found[0] == found[1]


def test_a_rewritten_video_is_a_content_fault_in_the_env(real_worker: RealWorkers, tmp_path: Path) -> None:
    """A file that differs from its stamp is refused by the worker, and nothing is written."""
    video = synth_video(tmp_path / "a.avi", frames=6)
    write_avi(Path(video.source), frames=7)
    result = _crop(real_worker, video, _spans(video, (0, 3)), tmp_path / "out")
    assert (
        result["error"]["fault"] is FaultClass.CONTENT and "changed since it was opened" in result["error"]["message"]
    )
    assert not list((tmp_path / "out").iterdir())


def test_a_frame_of_an_odd_size_is_a_content_fault(real_worker: RealWorkers, tmp_path: Path) -> None:
    """H.264 in yuv420p needs even sides, so a clip of odd frames is refused; `video.standardize` crops them to even."""
    _, mkv = _clips(_python(real_worker), tmp_path / "src", frames=6, size=(63, 47), pix_fmt="yuv444p")
    result = _crop(real_worker, mkv, _spans(mkv, (0, 3)), tmp_path / "out")
    assert result["error"]["fault"] is FaultClass.CONTENT and "even" in result["error"]["message"]


@pytest.mark.parametrize("task", ["signal.crop", "signal.windows"])
def test_batch_invariant_pyav(
    real_worker: RealWorkers, site_profile: Callable[..., ExecutionProfile], task: str
) -> None:
    """The generated batch-invariance case on the real env: each item's output batched equals its output alone."""
    sizes = probed_sizes(site_profile())
    cases = dict(batch_invariance_cases(REGISTRY, sizes=sizes, start=started_by(real_worker)))
    [backend] = [b for b in REGISTRY.backends(task) if b.name == "pyav"]
    cases[f"test_batch_invariant_{backend_label(REGISTRY, backend)}"]()


def test_the_cost_of_the_frame_digest_per_minute_of_720p30_video(
    real_worker: RealWorkers, tmp_path: Path, record_property: Callable[[str, Any], None]
) -> None:
    """Decode and digest a minute of 720p30 H.264: the seconds are recorded for the derivation, never asserted."""
    python = _python(real_worker)
    [backend] = [b for b in REGISTRY.backends("signal.crop") if b.name == "pyav"]
    frames = backend.worker_sources["senselab.multimodal.frames"]
    measured = json.loads(_in_env(python, COST_SCRIPT, frames, str(tmp_path / "m.mp4"), "60"))
    assert measured["frames"] == 60 * 30 and len(measured["root"]) == 64
    record_property("frame_digest_cost", json.dumps(measured))
    if COST in os.environ:
        Path(os.environ[COST]).write_text(json.dumps(measured))
