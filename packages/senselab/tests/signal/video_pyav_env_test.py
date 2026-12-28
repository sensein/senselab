"""`signal.windows`, `signal.crop` and `multimodal.demux` over a `Video` and its clips in the locked `av` env."""

import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy
import pytest
from counted_frames_fixture import COUNTING
from senselab._api.call import ApiError
from senselab.signal.tasks import crop as cr
from senselab_core.kernel.declare import REGISTRY, backend_label
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.call import packaged
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.contracts import batch_invariance_cases, probed_sizes, started_by
from senselab_core.testing.synth_video import synth_video, write_avi
from senselab_core.testing.workers import RealWorkers
from senselab_worker.faults import FaultClass
from senselab_worker.units import frame_at

import senselab as sl

pytestmark = [pytest.mark.env, pytest.mark.model]

NS = 1_000_000_000
FRAMES = 30
RATE = 25
STEP = NS // RATE
WINDOWS: dict[str, Any] = {"length_s": 0.2, "hop_s": None, "tail": "pin", "min_tail_s": 0.0, "align": "time"}
COST = "SENSELAB_FRAME_DIGEST_COST"
"""The environment variable naming the file the digest-cost measurement is written to; nothing is asserted about it."""
SCALE = "SENSELAB_CROP_SCALE"
"""The environment variable naming the file the per-item scaling measurement is written to; none is asserted."""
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
audio = out.add_stream("aac", rate=48000)
audio.cctx.layout = "mono"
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
samples = 48000 * frames // rate
tone = (numpy.sin(2 * numpy.pi * 440 * numpy.arange(samples) / 48000) * 0.5).astype(numpy.float32)
for k in range(0, samples - 1024 + 1, 1024):
    frame = av.AudioFrame.from_ndarray(tone[None, k : k + 1024], format="fltp", layout="mono")
    frame.sample_rate, frame.pts, frame.time_base = 48000, k, Fraction(1, 48000)
    for packet in audio.encode(frame):
        out.mux(packet)
for packet in audio.encode():
    out.mux(packet)
out.close()
source = av.open(directory + "/a.mp4")
copy = av.open(directory + "/b.mkv", "w")
templates = {s.index: copy.add_stream_from_template(s) for s in source.streams}
for packet in source.demux():
    if packet.dts is None:
        continue
    packet.stream = templates[packet.stream.index]
    copy.mux(packet)
copy.close()
if kind == "trim":
    source = av.open(directory + "/a.mp4")
    video = source.streams.video[0]
    shift = int(Fraction(11, rate) / video.time_base)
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
import struct
import sys

import av
from senselab_worker.canonical import jcs_dumps
from senselab_worker.hashing import DEFAULT_CHUNK_SIZE, chunk_digest, content_root

path, first, stop = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])


def ns(ticks, base):
    return round(ticks * base * 1_000_000_000)


def grid(t):
    return (t + 500_000) // 1_000_000 * 1_000_000


opened = av.open(path)
streams = [s for s in opened.streams if s.type in ("video", "audio")]
origin = min(ns(s.start_time or 0, s.time_base) for s in streams)
frames = list(opened.decode(opened.streams.video[0]))
times = [ns(f.pts, f.time_base) - origin for f in frames]
start, end = times[first], times[stop]
zero = grid(start)
head = frames[first]
stream = jcs_dumps({"grid_ns": 1_000_000, "layout": head.format.name, "size": [head.width, head.height]})
for f, t in zip(frames[first:stop], times[first:stop]):
    stream += struct.pack("<q", grid(t) - zero) + f.to_ndarray().tobytes()
stream += jcs_dumps({"end_ns": grid(end) - zero, "frames": stop - first})
chunks = [chunk_digest(stream[i : i + DEFAULT_CHUNK_SIZE]) for i in range(0, len(stream), DEFAULT_CHUNK_SIZE)]
print(content_root(DEFAULT_CHUNK_SIZE, chunks))
"""
MAKE_LAYOUT = """
import sys
from fractions import Fraction

import av
import numpy

path, layout, width, height, shade = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
out = av.open(path, "w")
stream = out.add_stream("rawvideo", rate=25)
stream.width, stream.height, stream.pix_fmt = width, height, layout
greys = (numpy.arange(256) * shade % 256).astype(numpy.uint8)
palette = numpy.stack([numpy.full(256, 255, numpy.uint8), greys, greys, greys], axis=1)
for i in range(6):
    ramp = (numpy.arange(height * width * 3).reshape(height, width, 3) // 40 + 5 * i).astype(numpy.uint8)
    given = (ramp[..., 0], palette) if layout == "pal8" else ramp
    frame = av.VideoFrame.from_ndarray(given, format="pal8" if layout == "pal8" else "rgb24")
    frame.pts, frame.time_base = i, Fraction(1, 25)
    for packet in stream.encode(frame):
        out.mux(packet)
for packet in stream.encode():
    out.mux(packet)
out.close()
"""
LAYOUTS = ["yuv420p", "yuv420p10le", "yuyv422", "nv12", "yuv411p", "bgr0", "rgb24"]
"""Planar, 10-bit, packed 4:2:2, interleaved chroma, 4:1:1, RGB with an unused byte, and packed RGB."""
AUDIO_CASES = [("mp4", "libx264", "aac"), ("webm", "libvpx", "libopus"), ("mkv", "libx264", "pcm_s16le")]
"""Container, video codec and audio codec of each file the crop of a video's audio is checked on."""
MAKE_AUDIO = """
import sys
from fractions import Fraction

import av
import numpy

path, vcodec, acodec = sys.argv[1:4]
out = av.open(path, "w")
video = out.add_stream(vcodec, rate=25)
video.cctx.width, video.cctx.height, video.cctx.pix_fmt = 64, 48, "yuv420p"
audio = out.add_stream(acodec, rate=48000)
audio.cctx.layout = "mono"
for i in range(50):
    frame = av.VideoFrame.from_ndarray(numpy.full((48, 64, 3), 4 * i, dtype=numpy.uint8), format="rgb24")
    frame.pts, frame.time_base = i, Fraction(1, 25)
    for packet in video.encode(frame):
        out.mux(packet)
for packet in video.encode():
    out.mux(packet)
size = audio.cctx.frame_size or 1024
k = numpy.arange(2 * 48000)
chirp = (0.4 * numpy.sin(2 * numpy.pi * (200 + 900 * k / k.size) * k / 48000)).astype(numpy.float32)
layout = "s16" if acodec.startswith("pcm") else "fltp"
for start in range(0, chirp.size - size + 1, size):
    part = chirp[None, start : start + size]
    if layout == "s16":
        part = (part * 32767).astype(numpy.int16)
    frame = av.AudioFrame.from_ndarray(part, format=layout, layout="mono")
    frame.sample_rate, frame.pts, frame.time_base = 48000, start, Fraction(1, 48000)
    for packet in audio.encode(frame):
        out.mux(packet)
for packet in audio.encode():
    out.mux(packet)
out.close()
"""
COUNTED = (
    COUNTING
    + """
import json
import sys

from senselab.signal.tasks import windows_video

clip = json.loads(sys.argv[1])
params = {"length_s": 0.2, "hop_s": None, "tail": "pin", "min_tail_s": 0.0, "align": "time", "backend_params": {}}
[result] = windows_video.handle(frames.load({}), [{"id": "a", "inputs": {"series": clip}}], params)
print(json.dumps({"ok": "outputs" in result, "decoded": len(decoded), "error": str(result.get("error"))}))
"""
)
SCALE_SCRIPT = """
import json
import math
import os
import resource
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy
from senselab_worker.files import video_wire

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

step = 1_000_000_000 // 30
items = []
for n in range(count):
    path = directory / f"v{n}.mp4"
    video = video_wire(path, {"clock_id": "c", "absolute_start_ns": None})
    st = os.stat(path)
    video["stamp"].update({"mtime_ns": st.st_mtime_ns, "inode": st.st_ino, "device": st.st_dev})
    video["anchor"]["clock_id"] = video["identity"]
    spans = {"format": "intervals@3.0", "start_ns": numpy.array([0, 10 * step, 20 * step], dtype=numpy.int64),
             "end_ns": numpy.array([10 * step, 20 * step, 30 * step], dtype=numpy.int64), "label": numpy.arange(3),
             "clock_id": video["identity"], "time_step_ns": step, "value_names": [], "value_units": [], "values": None}
    items.append({"id": str(n), "inputs": {"series": video, "spans": spans}})
started = time.perf_counter()
results = worker.handle(worker.load({}), items, {"pad_s": 0.0, "backend_params": {}})
wall = time.perf_counter() - started
failed = [r for r in results if "error" in r]
print(json.dumps({"items": count, "clips": 3 * (count - len(failed)), "failed": len(failed), "wall_s": wall,
                  "per_item_s": wall / count, "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
"""
COST_SCRIPT = """
import json
import sys
import time
from fractions import Fraction

import av
import numpy
from senselab.multimodal import frames
from senselab_worker.files import video_wire

path, seconds, rate = sys.argv[1], int(sys.argv[2]), 30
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
video = video_wire(__import__("pathlib").Path(path), {"clock_id": "c", "absolute_start_ns": None})
st = __import__("os").stat(path)
video["stamp"].update({"mtime_ns": st.st_mtime_ns, "inode": st.st_ino, "device": st.st_dev})
started = time.perf_counter()
[(times, root)] = frames.PyAvFrames().roots(video, [(0, seconds * 1_000_000_000)])
digest_s = time.perf_counter() - started
started = time.perf_counter()
count = sum(1 for _ in av.open(path).decode(video=0))
decode_s = time.perf_counter() - started
print(json.dumps({"frames": count, "digested": len(times), "seconds_of_video": seconds, "decode_and_digest_s": digest_s,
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
    """Write one H.264 stream and one AAC stream into an MP4 and, by copying their packets, a Matroska file.

    Of `kind` `trim`, `trim.mp4` is also written: the video from its second keyframe, shifted so that the frames
    before the trim point are in the file and outside its edit list; of `gap`, the video has a two-second gap.
    """
    directory.mkdir(exist_ok=True)
    _in_env(python, MAKE, str(directory), str(frames), str(rate), str(size[0]), str(size[1]), pix_fmt, kind)
    return video_io.open_video(directory / "a.mp4"), video_io.open_video(directory / "b.mkv")


def _spans(video: Video, *pairs: tuple[int, int], step: int = STEP) -> dict[str, Any]:
    return wire_form(
        Intervals(
            start_ns=numpy.array([a * step for a, _ in pairs], dtype=numpy.int64),
            end_ns=numpy.array([b * step for _, b in pairs], dtype=numpy.int64),
            label=numpy.arange(len(pairs)),
            clock_id=video.anchor.clock_id,
            time_step_ns=step,
        )
    )


def _intervals(video: Video, *pairs: tuple[int, int], step: int = STEP) -> Intervals:
    found = from_wire_form(_spans(video, *pairs, step=step))
    assert isinstance(found, Intervals)
    return found


def _crop(real_worker: RealWorkers, video: Video, spans: dict[str, Any], **more: Any) -> dict[str, Any]:  # noqa: ANN401
    item = {"id": "a", "inputs": {"series": wire_form(video), "spans": spans}}
    [result] = real_worker("signal.crop", "pyav").run([item], {"pad_s": 0.0, "backend_params": {}, **more})
    return result


def _held(form: dict[str, Any]) -> Video:
    """The clip of a worker's result stamped over its source, as the host binds it."""
    clip = from_wire_form(form)
    assert isinstance(clip, Video)
    return clip.model_copy(update={"stamp": video_io.stamp(clip.source)})


def _windows(real_worker: RealWorkers, video: Video, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    [done] = real_worker("signal.windows", "pyav").run(
        [{"id": "a", "inputs": {"series": wire_form(video)}}], {**WINDOWS, **params, "backend_params": {}}
    )
    return done


def _demux(real_worker: RealWorkers, video: Video) -> Audio:
    [result] = real_worker("multimodal.demux", "pyav").run(
        [{"id": "a", "inputs": {"video": wire_form(video)}}], {"stream": None, "backend_params": {}}
    )
    assert "outputs" in result, result.get("error")
    audio = from_wire_form(result["outputs"]["audio"])
    assert isinstance(audio, Audio)
    return audio


def test_a_clips_root_is_the_digest_of_the_sources_frames_over_the_span(
    real_worker: RealWorkers, tmp_path: Path
) -> None:
    """The worker's root equals one computed apart from it from the source; the clip is the source and a span."""
    python = _python(real_worker)
    mp4, _ = _clips(python, tmp_path / "src")
    result = _crop(real_worker, mp4, _spans(mp4, (5, 15), (15, 25)))
    assert "outputs" in result, result.get("error")
    for form, (first, stop) in zip(result["outputs"]["clips"], [(5, 15), (15, 25)], strict=True):
        clip = from_wire_form(form)
        assert isinstance(clip, Video) and clip.source == mp4.source and clip.span is not None
        root = _in_env(python, ROOT, mp4.source, str(first), str(stop)).strip()
        assert clip.frames_root == root
        assert clip.identity == Video.identity_of("", root)
    assert "notes" not in result and sorted(p.name for p in tmp_path.rglob("*.mp4")) == ["a.mp4"]


def test_equal_frames_from_two_containers_share_one_job(real_worker: RealWorkers, tmp_path: Path) -> None:
    """One stream pair in an MP4 and in a Matroska file: the clips of one span have one root and one identity."""
    mp4, mkv = _clips(_python(real_worker), tmp_path / "src")
    assert mp4.identity != mkv.identity and mp4.stamp.content != mkv.stamp.content
    [a] = _crop(real_worker, mp4, _spans(mp4, (5, 15)))["outputs"]["clips"]
    [b] = _crop(real_worker, mkv, _spans(mkv, (5, 15)))["outputs"]["clips"]
    assert a["frames_root"] == b["frames_root"] and a["identity"] == b["identity"]
    assert a["span"] == b["span"] == {"start_ns": 5 * STEP, "end_ns": 15 * STEP}
    [other] = _crop(real_worker, mkv, _spans(mkv, (6, 16)))["outputs"]["clips"]
    assert other["identity"] != a["identity"]


def test_equal_frames_from_two_containers_share_one_job_at_30_fps(real_worker: RealWorkers, tmp_path: Path) -> None:
    """At 30 fps Matroska's millisecond tick and the MP4's differ in the frame times; the clips are still one root."""
    step = NS // 30
    mp4, mkv = _clips(_python(real_worker), tmp_path / "src", rate=30)
    [a] = _crop(real_worker, mp4, _spans(mp4, (5, 15), step=step))["outputs"]["clips"]
    [b] = _crop(real_worker, mkv, _spans(mkv, (5, 15), step=step))["outputs"]["clips"]
    assert a["frames_root"] == b["frames_root"] and a["identity"] == b["identity"]
    assert a["span"] != b["span"]


def test_crop_of_a_clip_equals_a_direct_crop(real_worker: RealWorkers, tmp_path: Path) -> None:
    """Spans on a clip's clock cut the same span of the source as the matching spans on the source."""
    step = NS // 30
    mp4, _ = _clips(_python(real_worker), tmp_path / "src", rate=30)
    [clip] = _crop(real_worker, mp4, _spans(mp4, (4, 26), step=step))["outputs"]["clips"]
    held = _held(clip)
    nested = _crop(real_worker, held, _spans(held, (3, 9), (12, 20), step=step))
    direct = _crop(real_worker, mp4, _spans(mp4, (7, 13), (16, 24), step=step))
    assert "outputs" in nested, nested.get("error")
    for a, b in zip(nested["outputs"]["clips"], direct["outputs"]["clips"], strict=True):
        assert (a["span"], a["frames_root"], a["source"]) == (b["span"], b["frames_root"], b["source"])


def test_windows_over_a_clip_decode_only_its_span(real_worker: RealWorkers, tmp_path: Path) -> None:
    """A clip of 10 frames of a 60-frame video is read from a seek: far fewer frames decode than the video holds.

    The video's first frame, read for its rotation, is counted, and so are the 10 frames of the keyframe before the
    clip's: the clip starts at a keyframe, and a frame before its start has to be seen.
    """
    python = _python(real_worker, "signal.windows")
    mp4, _ = _clips(python, tmp_path / "src", frames=60)
    [clip] = _crop(real_worker, mp4, _spans(mp4, (40, 50)))["outputs"]["clips"]
    held = _held(clip)
    found = json.loads(_in_env(python, COUNTED, json.dumps(wire_form(held))))
    assert found["ok"], found["error"]
    assert 10 <= found["decoded"] < 30
    windows = _windows(real_worker, held)
    out = from_wire_form(windows["outputs"]["windows"])
    assert isinstance(out, Intervals) and out.clock_id == held.identity and out.end_ns[-1] == 10 * STEP


def test_a_clip_holds_the_frames_of_its_span_at_the_source_times(real_worker: RealWorkers, tmp_path: Path) -> None:
    """The extents are the first frame and the one after the last; a pad widens them and stops at the video."""
    mp4, _ = _clips(_python(real_worker), tmp_path / "src")
    result = _crop(real_worker, mp4, _spans(mp4, (5, 15), (25, 30)), pad_s=3 * STEP / NS)
    extents = from_wire_form(result["outputs"]["extents"])
    assert isinstance(extents, Intervals)
    assert extents.start_ns.tolist() == [2 * STEP, 22 * STEP] and extents.end_ns.tolist() == [18 * STEP, 30 * STEP]
    assert extents.time_step_ns == STEP


def test_windows_on_frame_times_of_a_real_container(real_worker: RealWorkers, tmp_path: Path) -> None:
    """The windows of an MP4 and of the Matroska file of the same stream are the same, edges on frame times."""
    mp4, mkv = _clips(_python(real_worker, "signal.windows"), tmp_path / "src")
    found = []
    for video in (mp4, mkv):
        windows = from_wire_form(_windows(real_worker, video, length_s=0.3, align="frames")["outputs"]["windows"])
        assert isinstance(windows, Intervals) and windows.time_step_ns == STEP
        assert all(int(t) % STEP == 0 for t in (*windows.start_ns, *windows.end_ns))
        assert windows.end_ns[-1] == FRAMES * STEP
        found.append((windows.start_ns.tolist(), windows.end_ns.tolist()))
    assert found[0] == found[1]


@pytest.mark.parametrize(("container", "vcodec", "acodec"), AUDIO_CASES)
def test_windows_then_whole_demux_then_crop_of_the_audio_gives_each_window_its_slice(
    real_worker: RealWorkers, tmp_path: Path, container: str, vcodec: str, acodec: str
) -> None:
    """Windows over a video, then its whole demux, then the crop of that audio by the windows: each window's slice.

    From the stream's start on, each crop has the slice's count and first sample.
    """
    path = tmp_path / f"a.{container}"
    _in_env(_python(real_worker), MAKE_AUDIO, str(path), vcodec, acodec)
    video = video_io.open_video(path)
    found = from_wire_form(_windows(real_worker, video, length_s=0.3, tail="drop")["outputs"]["windows"])
    assert isinstance(found, Intervals) and found.start_ns[0] == 0
    audio = _demux(real_worker, video)
    inside = found.end_ns * audio.sampling_rate <= audio.frames * NS
    windows = found.model_copy(update={k: getattr(found, k)[inside] for k in ("start_ns", "end_ns", "label")})
    assert len(windows.start_ns) > 1 and windows.start_ns[0] == 0
    item = {"id": "a", "inputs": {"series": wire_form(audio), "spans": wire_form(windows)}}
    [cropped] = cr.handle(None, [item], {"pad_s": 0.0, "backend_params": {}})
    assert "outputs" in cropped, cropped.get("error")
    whole = audio.read()
    for form, start, end in zip(
        cropped["outputs"]["clips"], windows.start_ns.tolist(), windows.end_ns.tolist(), strict=True
    ):
        part = from_wire_form(form)
        assert isinstance(part, Audio)
        first, stop = frame_at(start, audio.sampling_rate), frame_at(end, audio.sampling_rate)
        assert part.frames == stop - first and numpy.array_equal(part.read(), whole[:, first:stop])


@pytest.mark.parametrize(("container", "vcodec", "acodec"), [*AUDIO_CASES, ("mp4", "libx264", "flac")])
def test_the_demux_of_a_clip_is_the_slice_of_its_sources(
    real_worker: RealWorkers, tmp_path: Path, container: str, vcodec: str, acodec: str
) -> None:
    """The sound of each clip is, sample for sample, the crop of the whole video's sound by the clip's span."""
    path = tmp_path / f"a.{container}"
    _in_env(_python(real_worker), MAKE_AUDIO, str(path), vcodec, acodec)
    video = video_io.open_video(path)
    whole = _demux(real_worker, video)
    cut = _crop(real_worker, video, _spans(video, (0, 3), (7, 21), (38, 45), step=NS // 25))
    clips = [_held(form) for form in cut["outputs"]["clips"]]
    for clip in clips:
        assert clip.span is not None
        first, stop = (frame_at(t, whole.sampling_rate) for t in (clip.span.start_ns, clip.span.end_ns))
        sound = _demux(real_worker, clip)
        assert stop <= whole.frames and numpy.array_equal(sound.read(), whole.read()[:, first:stop])
        assert sound.anchor == clip.anchor


def test_a_rewritten_video_is_a_content_fault_in_the_env(real_worker: RealWorkers, tmp_path: Path) -> None:
    """A file that differs from its stamp is refused by the worker."""
    video = synth_video(tmp_path / "a.avi", frames=6)
    write_avi(Path(video.source), frames=7)
    result = _crop(real_worker, video, _spans(video, (0, 3)))
    assert (
        result["error"]["fault"] is FaultClass.CONTENT and "changed since it was opened" in result["error"]["message"]
    )


def test_a_frame_of_any_size_and_layout_is_cut(real_worker: RealWorkers, tmp_path: Path) -> None:
    """Nothing is encoded, so odd sides and a 4:4:4 layout are cut as they decode."""
    _, mkv = _clips(_python(real_worker), tmp_path / "src", frames=6, size=(63, 47), pix_fmt="yuv444p")
    result = _crop(real_worker, mkv, _spans(mkv, (0, 3)))
    assert "outputs" in result, result.get("error")


def _layout_roots(
    real_worker: RealWorkers, path: Path, layout: str, size: tuple[int, int], shade: int = 1
) -> list[str]:
    """Return the roots of the two halves of a six-frame video of `layout`, as `signal.crop` states them."""
    _in_env(_python(real_worker), MAKE_LAYOUT, str(path), layout, *map(str, (*size, shade)))
    video = video_io.open_video(path)
    result = _crop(real_worker, video, _spans(video, (0, 3), (3, 6)))
    assert "outputs" in result, result.get("error")
    clips = result["outputs"]["clips"]
    assert "outputs" in _windows(real_worker, _held(clips[0]))
    return [clip["frames_root"] for clip in clips]


@pytest.mark.parametrize("size", [(66, 48), (65, 47)], ids=["even", "odd"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_video_of_any_layout_and_size_is_cut(
    real_worker: RealWorkers, tmp_path: Path, layout: str, size: tuple[int, int]
) -> None:
    """Each clip's root is that of its own frames, and a reader of the clip finds the same."""
    assert len(set(_layout_roots(real_worker, tmp_path / "a.nut", layout, size))) == 2


def test_two_palettes_give_two_roots(real_worker: RealWorkers, tmp_path: Path) -> None:
    """The same indices under another palette are other pixels."""
    one, two = (_layout_roots(real_worker, tmp_path / f"{k}.nut", "pal8", (66, 48), k) for k in (1, 2))
    assert not set(one) & set(two)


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
    measured = json.loads(_in_env(_python(real_worker), COST_SCRIPT, str(tmp_path / "m.mp4"), "60"))
    assert measured["frames"] == measured["digested"] == 60 * 30 and len(measured["root"]) == 64
    record_property("frame_digest_cost", json.dumps(measured))
    if COST in os.environ:
        Path(os.environ[COST]).write_text(json.dumps(measured))


def _trimmed(real_worker: RealWorkers, directory: Path) -> Video:
    _clips(_python(real_worker), directory, kind="trim")
    return video_io.open_video(directory / "trim.mp4")


def test_a_trimmed_mp4_is_cropped_and_windowed_over_the_frames_that_decode(
    real_worker: RealWorkers, tmp_path: Path
) -> None:
    """Frames before an edit list's start are in the file and not in the video: the timeline is the decoded one."""
    trimmed = _trimmed(real_worker, tmp_path / "src")
    result = _crop(real_worker, trimmed, _spans(trimmed, (0, 5), (5, 10)))
    assert "outputs" in result, result.get("error")
    extents = from_wire_form(result["outputs"]["extents"])
    assert isinstance(extents, Intervals) and extents.start_ns.tolist()[0] == 0
    windows = _windows(real_worker, _held(result["outputs"]["clips"][1]))
    assert "outputs" in windows, windows.get("error")
    found = from_wire_form(_windows(real_worker, trimmed, align="frames")["outputs"]["windows"])
    assert isinstance(found, Intervals) and found.start_ns[0] == 0 and found.end_ns[-1] == (FRAMES - 11) * STEP


def test_a_gap_in_the_frames_gives_empty_windows_and_absent_clips_and_fails_nothing(
    real_worker: RealWorkers, tmp_path: Path
) -> None:
    """A two-second gap: windows on frames do not fail, and the crop of one over the gap is an Absent clip."""
    mp4, _ = _clips(_python(real_worker, "signal.windows"), tmp_path / "src", kind="gap")
    windows = _windows(real_worker, mp4, length_s=0.5, tail="drop", align="frames")
    found = from_wire_form(windows["outputs"]["windows"])
    assert isinstance(found, Intervals) and (found.end_ns == found.start_ns).any()
    result = _crop(real_worker, mp4, wire_form(found))
    assert "outputs" in result, result.get("error")
    forms = [c["format"] for c in result["outputs"]["clips"]]
    assert "absent@1.0" in forms and "video@3.0" in forms


def test_the_frames_root_a_clip_states_is_checked_where_it_is_read(real_worker: RealWorkers, tmp_path: Path) -> None:
    """A worker that reads a clip checks the root it carries against its span of the source."""
    mp4, _ = _clips(_python(real_worker), tmp_path / "src")
    [form] = _crop(real_worker, mp4, _spans(mp4, (5, 15)))["outputs"]["clips"]
    clip = _held(form)
    lying = Video.model_validate(clip.model_dump() | {"frames_root": "ef" * 32, "identity": None})
    moved = Video.model_validate(clip.model_dump() | {"span": {"start_ns": 6 * STEP, "end_ns": 15 * STEP}})
    assert "outputs" in _windows(real_worker, clip)
    for forged in (lying, moved):
        assert _windows(real_worker, forged)["error"]["fault"] is FaultClass.CONTENT


def test_crop_over_a_video_runs_through_the_runtime_and_a_clip_is_read_again(
    real_worker: RealWorkers, site_profile: Callable[..., ExecutionProfile], tmp_path: Path
) -> None:
    """The warm pool returns clips over the source, serves the entry again, and a clip is an input of the next task."""
    mp4, mkv = _clips(_python(real_worker), tmp_path / "src")
    profile = site_profile(
        {"stack_preferences": {"signal.crop": ["pyav"], "signal.windows": ["pyav"], "multimodal.demux": ["pyav"]}}
    )
    spans = _intervals(mp4, (5, 15), (15, 30))
    with sl.use(execution=profile):
        first = sl.signal.crop(mp4, spans)
        clips = first.outputs["clips"]
        assert isinstance(clips, list) and all(isinstance(c, Video) and c.source == mp4.source for c in clips)
        again = sl.signal.crop(mp4, spans)
        assert again.reused is not None and again.output_identity == first.output_identity
        other = sl.signal.crop(mkv, _intervals(mkv, (5, 15), (15, 30)))
        again_clips = other.outputs["clips"]
        assert isinstance(again_clips, list) and [c.identity for c in again_clips] == [c.identity for c in clips]
        assert isinstance(sl.signal.windows(clips[0], length_s=0.2).outputs["windows"], Intervals)
        forged = Video.model_validate(clips[0].model_dump() | {"span": clips[1].model_dump()["span"]})
        with pytest.raises(ApiError, match="not recorded"):
            sl.signal.windows(forged, length_s=0.2)
        nested = sl.signal.crop(clips[1], _intervals(clips[1], (0, 5))).outputs["clips"]
        assert isinstance(nested, list) and nested[0].source == mp4.source
        assert isinstance(sl.multimodal.demux(clips[0]).outputs["audio"], Audio)


def test_per_item_time_and_peak_memory_of_a_crop_at_1_and_100_items(
    real_worker: RealWorkers, tmp_path: Path, record_property: Callable[[str, Any], None]
) -> None:
    """Crop one and a hundred 1 s videos of 320x240 into three clips each; the figures are recorded, not asserted."""
    python = _python(real_worker)
    measured = []
    for count in (1, 100):
        directory = tmp_path / f"n{count}"
        directory.mkdir()
        _in_env(python, SCALE_SCRIPT, "make", str(directory), str(count))
        found = json.loads(_in_env(python, SCALE_SCRIPT, "run", str(directory), str(count)))
        assert found["failed"] == 0 and found["clips"] == 3 * count
        measured.append(found)
    record_property("crop_scale", json.dumps(measured))
    if SCALE in os.environ:
        Path(os.environ[SCALE]).write_text(json.dumps(measured))


def test_a_2000_fps_video_is_refused_with_a_typed_error_naming_the_grid(
    real_worker: RealWorkers, tmp_path: Path
) -> None:
    """Frames half a millisecond apart cannot be timed on the clip grid: `UnsupportedInput`."""
    mp4, _ = _clips(_python(real_worker), tmp_path / "src", frames=40, rate=2000)
    result = _crop(real_worker, mp4, _spans(mp4, (0, 10), step=NS // 2000))
    assert result["error"]["type"] == "UnsupportedInput" and "grid" in result["error"]["message"]


def test_one_clip_has_one_root_every_time_it_is_cut(real_worker: RealWorkers, tmp_path: Path) -> None:
    """The same span of the same video, cut many times in one worker, is the same clip every time."""
    mp4, _ = _clips(_python(real_worker), tmp_path / "src")
    spans = _spans(mp4, (5, 15))
    roots = {_crop(real_worker, mp4, spans)["outputs"]["clips"][0]["frames_root"] for _ in range(30)}
    assert len(roots) == 1
