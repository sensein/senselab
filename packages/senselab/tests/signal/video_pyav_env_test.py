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

import senselab as sl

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
pix_fmt, kind = sys.argv[6], sys.argv[7]
out = av.open(directory + "/a.mp4", "w")
stream = out.add_stream("libx264", rate=rate)
stream.cctx.width, stream.cctx.height, stream.cctx.pix_fmt = width, height, pix_fmt
stream.cctx.options = {"threads": "1", "g": "10", "bf": "0"}
rng = numpy.random.default_rng(3)
for i in range(frames):
    ramp = numpy.arange(height * width * 3).reshape(height, width, 3) // 7 + 9 * i
    pixels = numpy.clip(ramp, 0, 255).astype(numpy.uint8)
    pixels += rng.integers(0, 4, pixels.shape, dtype=numpy.uint8)
    frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
    frame.pts, frame.time_base = (i + 50 if kind == "gap" and i >= 10 else i), Fraction(1, rate)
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
if kind == "trim":
    video = source.streams.video[0]
    shift = int(Fraction(11, rate) / video.time_base)
    source.seek(0)
    trim = av.open(directory + "/trim.mp4", "w")
    shifted = trim.add_stream_from_template(video)
    for packet in source.demux(video):
        if packet.dts is None or packet.pts < int(Fraction(10, rate) / video.time_base):
            continue
        packet.pts -= shift
        packet.dts -= shift
        packet.stream = shifted
        trim.mux(packet)
    trim.close()
"""
ROOT = """
import sys
from fractions import Fraction

import av
from senselab_worker.canonical import jcs_dumps
from senselab_worker.hashing import DEFAULT_CHUNK_SIZE, chunk_digest, content_root

opened = av.open(sys.argv[1])
frames = [f for f in opened.decode(opened.streams.video[0])]
if len(sys.argv) > 3:
    frames = frames[int(sys.argv[2]) : int(sys.argv[3])]
first = frames[0].pts * frames[0].time_base
stream = jcs_dumps({"grid_ns": 1_000_000, "layout": frames[0].format.name, "size": [frames[0].width, frames[0].height]})
for f in frames:
    t = round((f.pts * f.time_base - first) * 1_000) * 1_000_000
    stream += t.to_bytes(8, "little", signed=True) + f.to_ndarray().tobytes()
stream += jcs_dumps({"frames": len(frames)})
chunks = [chunk_digest(stream[i : i + DEFAULT_CHUNK_SIZE]) for i in range(0, len(stream), DEFAULT_CHUNK_SIZE)]
print(content_root(DEFAULT_CHUNK_SIZE, chunks))
"""
SCALE = "SENSELAB_CROP_SCALE"
"""The environment variable naming the file the per-item scaling measurement is written to; none is asserted."""
SCALE_SCRIPT = """
import json
import os
import resource
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy
from senselab_worker.files import container_header, video_identity
from senselab_worker.hashing import content_identity

mode, directory, count = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
if mode == "make":
    import av

    for n in range(count):
        out = av.open(str(directory / f"v{n}.mp4"), "w")
        stream = out.add_stream("libx264", rate=30)
        stream.cctx.width, stream.cctx.height, stream.cctx.pix_fmt = 320, 240, "yuv420p"
        for i in range(30):
            pixels = numpy.full((240, 320, 3), (n * 7 + i * 5) % 256, dtype=numpy.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 30)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
        out.close()
    sys.exit(0)
from senselab.signal.tasks import crop_video as worker

settings = json.loads(sys.argv[4])
step = 1_000_000_000 // 30
items = []
for n in range(count):
    path = directory / f"v{n}.mp4"
    st, found = os.stat(path), content_identity(path)
    identity = video_identity(found["root"])
    stamp = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "inode": st.st_ino, "device": st.st_dev,
             "header": container_header(), "chunk_size": found["chunk_size"], "chunks": found["chunks"],
             "content": found["root"]}
    video = {"format": "video@2.0", "source": str(path), "stamp": stamp, "identity": identity,
             "anchor": {"clock_id": identity, "absolute_start_ns": None}, "frames_root": None}
    spans = {"format": "intervals@3.0", "start_ns": numpy.array([0, 10 * step, 20 * step], dtype=numpy.int64),
             "end_ns": numpy.array([10 * step, 20 * step, 30 * step], dtype=numpy.int64), "label": numpy.arange(3),
             "clock_id": identity, "time_step_ns": step, "value_names": [], "value_units": [], "values": None}
    items.append({"id": str(n), "inputs": {"series": video, "spans": spans}})
out_dir = directory / "out"
out_dir.mkdir(exist_ok=True)
params = {"pad_s": 0.0, "backend_params": {"settings": settings}, "_output_dir": str(out_dir)}
started = time.perf_counter()
results = worker.handle(worker.load({}), items, params)
wall = time.perf_counter() - started
failed = [r for r in results if "error" in r]
print(json.dumps({"items": count, "clips": 3 * (count - len(failed)), "failed": len(failed), "wall_s": wall,
                  "per_item_s": wall / count, "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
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


def _clips(  # noqa: PLR0913 - the env, where, how many frames, at what rate, how large, in what layout and what kind
    python: str,
    directory: Path,
    frames: int = FRAMES,
    size: tuple[int, int] = (64, 48),
    pix_fmt: str = "yuv420p",
    rate: int = RATE,
    kind: str = "pair",
) -> tuple[Video, Video]:
    """Write one H.264 stream into an MP4 and, by copying its packets, a Matroska file, and open both.

    Of `kind` `trim`, `trim.mp4` is also written: the stream from its second keyframe, shifted so that the frames
    before the trim point are in the file and outside its edit list; of `gap`, the stream has a two-second gap.
    """
    directory.mkdir(exist_ok=True)
    _in_env(python, MAKE, str(directory), str(frames), str(rate), str(size[0]), str(size[1]), pix_fmt, kind)
    return video_io.open_video(directory / "a.mp4"), video_io.open_video(directory / "b.mkv")


def _params(out: Path, **more: Any) -> dict[str, Any]:  # noqa: ANN401 - a param
    return {
        "pad_s": 0.0,
        "backend_params": {"settings": packaged_settings().model_dump()},
        OUTPUT_DIR_KEY: str(out),
        **more,
    }


def _spans(video: Video, *pairs: tuple[int, int], step: int = STEP) -> dict[str, Any]:
    import numpy  # noqa: PLC0415 - only the spans need it

    return wire_form(
        Intervals(
            start_ns=numpy.array([a * step for a, _ in pairs], dtype=numpy.int64),
            end_ns=numpy.array([b * step for _, b in pairs], dtype=numpy.int64),
            label=numpy.arange(len(pairs)),
            clock_id=video.anchor.clock_id,
            time_step_ns=step,
        )
    )


def _intervals(video: Video, *pairs: tuple[int, int]) -> Intervals:
    found = from_wire_form(_spans(video, *pairs))
    assert isinstance(found, Intervals)
    return found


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


def test_equal_frames_from_two_containers_share_one_job_at_30_fps(real_worker: RealWorkers, tmp_path: Path) -> None:
    """At 30 fps Matroska's millisecond tick and the MP4's differ in the frame times; the clips are still one root."""
    step = NS // 30
    mp4, mkv = _clips(_python(real_worker), tmp_path / "src", rate=30)
    first = _crop(real_worker, mp4, _spans(mp4, (5, 15), step=step), tmp_path / "a")
    second = _crop(real_worker, mkv, _spans(mkv, (5, 15), step=step), tmp_path / "b")
    [a], [b] = first["outputs"]["clips"], second["outputs"]["clips"]
    assert a["frames_root"] == b["frames_root"] and a["identity"] == b["identity"]


def _trimmed(real_worker: RealWorkers, directory: Path) -> Video:
    _clips(_python(real_worker), directory, kind="trim")
    return video_io.open_video(directory / "trim.mp4")


def test_a_trimmed_mp4_is_cropped_and_windowed_over_the_frames_that_decode(
    real_worker: RealWorkers, tmp_path: Path
) -> None:
    """Frames before an edit list's start are in the file and not in the video: the timeline is the decoded one."""
    trimmed = _trimmed(real_worker, tmp_path / "src")
    result = _crop(real_worker, trimmed, _spans(trimmed, (0, 5), (5, 10)), tmp_path / "a")
    assert "outputs" in result, result.get("error")
    extents = from_wire_form(result["outputs"]["extents"])
    assert isinstance(extents, Intervals) and extents.start_ns.tolist()[0] == 0
    params: dict[str, Any] = {"length_s": 0.2, "hop_s": None, "tail": "pin", "min_tail_s": 0.0, "align": "frames"}
    [windows] = real_worker("signal.windows", "pyav").run(
        [{"id": "a", "inputs": {"series": wire_form(trimmed)}}], {**params, "backend_params": {}}
    )
    found = from_wire_form(windows["outputs"]["windows"])
    assert isinstance(found, Intervals) and found.start_ns[0] == 0 and found.end_ns[-1] == (FRAMES - 11) * STEP


def test_a_gap_in_the_frames_gives_empty_windows_and_absent_clips_and_fails_nothing(
    real_worker: RealWorkers, tmp_path: Path
) -> None:
    """A two-second gap: windows on frames do not fail, and the crop of one over the gap is an Absent clip."""
    mp4, _ = _clips(_python(real_worker, "signal.windows"), tmp_path / "src", kind="gap")
    params: dict[str, Any] = {"length_s": 0.5, "hop_s": None, "tail": "drop", "min_tail_s": 0.0, "align": "frames"}
    [windows] = real_worker("signal.windows", "pyav").run(
        [{"id": "a", "inputs": {"series": wire_form(mp4)}}], {**params, "backend_params": {}}
    )
    found = from_wire_form(windows["outputs"]["windows"])
    assert isinstance(found, Intervals) and (found.end_ns == found.start_ns).any()
    result = _crop(real_worker, mp4, wire_form(found), tmp_path / "out")
    assert "outputs" in result, result.get("error")
    forms = [c["format"] for c in result["outputs"]["clips"]]
    assert "absent@1.0" in forms and "video@2.0" in forms


def test_the_frames_root_a_video_states_is_checked_where_it_is_read(real_worker: RealWorkers, tmp_path: Path) -> None:
    """A worker that reads a clip checks the root it carries against the frames it decodes to."""
    mp4, _ = _clips(_python(real_worker), tmp_path / "src")
    made = _crop(real_worker, mp4, _spans(mp4, (5, 15)), tmp_path / "a")
    clip = from_wire_form(made["outputs"]["clips"][0])
    assert isinstance(clip, Video) and clip.frames_root is not None
    kept = Video(
        source=clip.source, stamp=video_io.stamp(clip.source), anchor=clip.anchor, frames_root=clip.frames_root
    )
    lying = Video(source=clip.source, stamp=kept.stamp, anchor=clip.anchor, frames_root="ef" * 32)
    params: dict[str, Any] = {"length_s": 0.2, "hop_s": None, "tail": "pin", "min_tail_s": 0.0, "align": "time"}

    def read(video: Video) -> dict[str, Any]:
        [done] = real_worker("signal.windows", "pyav").run(
            [{"id": "a", "inputs": {"series": wire_form(video)}}], {**params, "backend_params": {}}
        )
        return done

    assert "outputs" in read(kept), read(kept).get("error")
    assert read(lying)["error"]["fault"] is FaultClass.CONTENT


def test_crop_over_a_video_runs_through_the_runtime_and_a_clip_is_read_again(
    real_worker: RealWorkers, site_profile: Callable[..., ExecutionProfile], tmp_path: Path
) -> None:
    """The warm pool keeps each clip as a blob, serves the entry again, and a clip is an input of the next task."""
    mp4, mkv = _clips(_python(real_worker), tmp_path / "src")
    profile = site_profile({"stack_preferences": {"signal.crop": ["pyav"], "signal.windows": ["pyav"]}})
    spans = _intervals(mp4, (5, 15), (15, 30))
    with sl.use(execution=profile):
        first = sl.signal.crop(mp4, spans)
        clips = first.outputs["clips"]
        assert isinstance(clips, list) and all(isinstance(c, Video) and c.frames_root for c in clips)
        again = sl.signal.crop(mp4, spans)
        assert again.reused is not None and again.output_identity == first.output_identity
        other = sl.signal.crop(mkv, _intervals(mkv, (5, 15), (15, 30)))
        again_clips = other.outputs["clips"]
        assert isinstance(again_clips, list) and [c.identity for c in again_clips] == [c.identity for c in clips]
        windows = sl.signal.windows(clips[0], length_s=0.2)
        assert isinstance(windows.outputs["windows"], Intervals)


def test_per_item_time_and_peak_memory_of_a_crop_at_1_and_100_items(
    real_worker: RealWorkers, tmp_path: Path, record_property: Callable[[str, Any], None]
) -> None:
    """Crop one and a hundred 1 s videos of 320x240 into three clips each; the figures are recorded, not asserted."""
    python = _python(real_worker)
    settings = json.dumps(packaged_settings().model_dump())
    measured = []
    for count in (1, 100):
        directory = tmp_path / f"n{count}"
        directory.mkdir()
        _in_env(python, SCALE_SCRIPT, "make", str(directory), str(count))
        found = json.loads(_in_env(python, SCALE_SCRIPT, "run", str(directory), str(count), settings))
        assert found["failed"] == 0 and found["clips"] == 3 * count
        measured.append(found)
    record_property("crop_scale", json.dumps(measured))
    if SCALE in os.environ:
        Path(os.environ[SCALE]).write_text(json.dumps(measured))


def test_a_2000_fps_video_is_refused_with_a_typed_error_naming_the_grid(
    real_worker: RealWorkers, tmp_path: Path
) -> None:
    """Frames half a millisecond apart cannot be timed on the clip grid: `UnsupportedInput`, not a muxer error."""
    mp4, _ = _clips(_python(real_worker), tmp_path / "src", frames=40, rate=2000)
    result = _crop(real_worker, mp4, _spans(mp4, (0, 10), step=NS // 2000), tmp_path / "out")
    assert result["error"]["type"] == "UnsupportedInput" and "grid" in result["error"]["message"]


def test_one_clip_has_one_root_every_time_it_is_cut(real_worker: RealWorkers, tmp_path: Path) -> None:
    """The same span of the same video, cut many times in one worker, is the same clip every time."""
    mp4, _ = _clips(_python(real_worker), tmp_path / "src")
    spans = _spans(mp4, (5, 15))
    roots = {
        _crop(real_worker, mp4, spans, tmp_path / f"out{n}")["outputs"]["clips"][0]["frames_root"] for n in range(30)
    }
    assert len(roots) == 1


def test_a_clip_is_the_frames_of_its_span_exactly(real_worker: RealWorkers, tmp_path: Path) -> None:
    """The encode is lossless: the root of the clip is the root of the source's own frames in the span."""
    python = _python(real_worker)
    mp4, _ = _clips(python, tmp_path / "src")
    made = _crop(real_worker, mp4, _spans(mp4, (5, 15)), tmp_path / "out")
    assert made["outputs"]["clips"][0]["frames_root"] == _in_env(python, ROOT, mp4.source, "5", "15").strip()
