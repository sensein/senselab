"""`video.embeddings` in its locked `video-transformers` env on the pinned default model, over a public CC-BY clip."""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy
import pytest
import senselab.video.tasks.embeddings.transformers_backend  # noqa: F401 - declares the backend
from senselab._api.packaged import CATALOGUE
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.results import Embedding, Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import request_reports, video_io
from senselab_core.runtime.call import packaged
from senselab_core.runtime.compare import RunConfigFile
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.testing.workers import RealWorkers

pytestmark = [pytest.mark.env, pytest.mark.model]

ROOT = Path(__file__).resolve().parents[4]
MANIFEST = ROOT / "benchmarks" / "manifests" / "big-buck-bunny-360p-10s.yaml"
CLIP_FILE = "Big_Buck_Bunny_360_10s_1MB.mp4"
FRAMES_PER_CLIP = 16
"""The clip length the env tests embed: the first 16 frames of each span, a quarter of the default model's 64."""
MODEL_FRAMES = 64  # invariant: `frames_per_clip` of the default model's config; a shorter clip would be `Absent`
CLIPS = 4
PEAK = "SENSELAB_VIDEO_EMBEDDINGS_PEAK"
"""The environment variable naming the file the peak device memory of the model's own clip length is written to."""
PARAMS: dict[str, Any] = {"fps": None, "frames_per_clip": FRAMES_PER_CLIP, "layers": "output", "pool": "mean"}
TIMES = """
import json
import sys

import av

opened = av.open(sys.argv[1])
streams = [s for s in opened.streams if s.type in ("video", "audio")]
origin = min(round((s.start_time or 0) * s.time_base * 1_000_000_000) for s in streams)
stream = opened.streams.video[0]
times = [round(f.pts * f.time_base * 1_000_000_000) - origin for f in opened.decode(stream)]
print(json.dumps({"times": times}))
"""
DIRECT = """
import json
import sys

import av
import numpy
from senselab.video.tasks.embeddings import transformers as worker

path, first, count, name, revision, device = sys.argv[1:7]
first, count = int(first), int(count)
frames = []
opened = av.open(path)
for index, frame in enumerate(opened.decode(opened.streams.video[0])):
    if index >= first + count:
        break
    if index >= first:
        frames.append(frame.to_ndarray(format="rgb24"))
encoder = worker.Encoder.pinned({"id": name, "identity": revision}, device)
print(json.dumps(encoder.embed(numpy.stack(frames)).astype("float64").tolist()))
"""
COUNTED = """
import json
import sys

from senselab.multimodal import frames
from senselab.video.tasks.embeddings import transformers as worker

decoded = []
every, first = frames._decoded, frames.container.first_frame


def counting(*given):
    for t, frame in every(*given):
        decoded.append(t)
        yield t, frame


def counting_first(*given):
    decoded.append("first")
    return first(*given)


frames._decoded, frames.container.first_frame = counting, counting_first
clip = json.loads(sys.argv[1])
state = worker.State(worker.StubModel(), frames.PyAvFrames(), "stub")
params = {"fps": None, "frames_per_clip": int(sys.argv[2]), "layers": "output", "pool": "mean", "backend_params": {}}
[result] = worker.handle(state, [{"id": "a", "inputs": {"video": clip}}], params)
print(json.dumps({"ok": "outputs" in result, "decoded": len(decoded), "error": str(result.get("error"))}))
"""


MAKE_600 = """
import sys
from fractions import Fraction

import av
import numpy

frames, path = int(sys.argv[1]), sys.argv[2]
rate = Fraction(30000, 1001)
out = av.open(path, "w")
stream = out.add_stream("libx264", rate=rate)
stream.cctx.width, stream.cctx.height, stream.cctx.pix_fmt = 64, 48, "yuv420p"
stream.time_base = Fraction(1, 600)
stream.cctx.options = {"g": "10", "bf": "0"}
for i in range(frames):
    frame = av.VideoFrame.from_ndarray(numpy.full((48, 64, 3), (i * 7) % 250, dtype=numpy.uint8), format="rgb24")
    frame.pts, frame.time_base = round(i * 600 / float(rate)), Fraction(1, 600)
    for packet in stream.encode(frame):
        out.mux(packet)
for packet in stream.encode():
    out.mux(packet)
out.close()
"""
MAKE_MKV_60 = """
import sys
from fractions import Fraction

import av
import numpy

frames, path = int(sys.argv[1]), sys.argv[2]
rate = Fraction(60000, 1001)
out = av.open(path, "w")
stream = out.add_stream("libx264", rate=rate)
stream.cctx.width, stream.cctx.height, stream.cctx.pix_fmt = 64, 48, "yuv420p"
stream.time_base = Fraction(1, 1000)
stream.cctx.options = {"g": "10", "bf": "0"}
for i in range(frames):
    frame = av.VideoFrame.from_ndarray(numpy.full((48, 64, 3), (i * 7) % 250, dtype=numpy.uint8), format="rgb24")
    frame.pts, frame.time_base = round(i * 1000 / float(rate)), Fraction(1, 1000)
    for packet in stream.encode(frame):
        out.mux(packet)
for packet in stream.encode():
    out.mux(packet)
out.close()
"""
MAKE_UNEVEN = """
import json
import sys
from fractions import Fraction

import av
import numpy

times, path = json.loads(sys.argv[1]), sys.argv[2]
out = av.open(path, "w")
stream = out.add_stream("libx264", rate=25)
stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
for i, t in enumerate(times):
    frame = av.VideoFrame.from_ndarray(numpy.full((48, 64, 3), i * 7, dtype=numpy.uint8), format="rgb24")
    frame.pts, frame.time_base = t, Fraction(1, 1000)
    out.mux(stream.encode(frame))
out.mux(stream.encode())
out.close()
"""
MAKE_TURNED = """
import struct
import sys
from fractions import Fraction

import av
import numpy

path, frames, stored, stated = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "sideways", sys.argv[4] == "stated"
out = av.open(path, "w", format="mp4")
stream = out.add_stream("ffv1", rate=25)
stream.width, stream.height = (240, 320) if stored else (320, 240)
stream.pix_fmt = "bgr0"
for i in range(frames):
    image = numpy.zeros((240, 320, 3), dtype=numpy.uint8)
    image[:120, :160], image[:120, 160:] = (220, 20, 20), (20, 200, 20)
    image[120:, :160] = (20, 20, 220)
    image[200:220, 6 * i : 6 * i + 40] = 230
    shown = numpy.ascontiguousarray(numpy.rot90(image) if stored else image)
    frame = av.VideoFrame.from_ndarray(shown, format="rgb24")
    frame.pts, frame.time_base = i, Fraction(1, 25)
    out.mux(stream.encode(frame))
out.mux(stream.encode())
out.close()
if stated:
    data, one = bytearray(open(path, "rb").read()), 1 << 16
    at = data.index(struct.pack(">9i", one, 0, 0, 0, one, 0, 0, 0, 1 << 30), data.index(b"tkhd"))
    data[at : at + 36] = struct.pack(">9i", 0, one, 0, -one, 0, 0, 0, 0, 1 << 30)
    open(path, "wb").write(data)
"""
"""Writes a lossless video, its frames stored upright or sideways, with the turn that undoes it stated or not."""
TAKEN = """
import json
import sys

from senselab.multimodal import frames
from senselab.video.tasks.embeddings import transformers as worker
from senselab_worker.files import video_wire

video = video_wire(__import__("pathlib").Path(sys.argv[1]), {"clock_id": "c", "absolute_start_ns": None})
st = __import__("os").stat(sys.argv[1])
video["stamp"].update({"mtime_ns": st.st_mtime_ns, "inode": st.st_ino, "device": st.st_dev})
asked = []
engine = frames.PyAvFrames()


class Recording:
    timeline = staticmethod(engine.timeline)

    def pixels(self, item, indices):
        asked.append(indices.tolist())
        return engine.pixels(item, indices)


state = worker.State(worker.StubModel(), Recording(), "stub")
fps, per_clip = sys.argv[2], int(sys.argv[3])
params = {"fps": fps, "frames_per_clip": per_clip, "layers": "output", "pool": "mean", "backend_params": {}}
[result] = worker.handle(state, [{"id": "a", "inputs": {"video": video}}], params)
print(json.dumps({"ok": "outputs" in result, "error": str(result.get("error")), "asked": asked}))
"""


def _in_env(python: str, code: str, *args: str) -> str:
    done = subprocess.run([python, "-I", "-c", code, *args], capture_output=True, text=True, check=True, timeout=1800)
    return done.stdout


def _python(real_worker: RealWorkers) -> str:
    [backend] = [b for b in REGISTRY.backends("video.embeddings") if b.name == "transformers"]
    return str(packaged().open_env(backend, real_worker.profile, real_worker.device).python)


@pytest.fixture(scope="module")
def clip_path() -> str:
    """The public CC-BY clip, fetched by its manifest into the shared cache."""
    return str(fetch(DataManifest.load(MANIFEST), cache_root=default_cache_root())[CLIP_FILE])


def _spans(video: Video, times: list[int], length: int, count: int) -> dict[str, Any]:
    """The wire form of `count` consecutive spans of `length` frames, each from a frame's time to the next one's."""
    starts = [times[k * length] for k in range(count)]
    ends = [times[(k + 1) * length] for k in range(count)]
    step = times[1] - times[0]
    return wire_form(
        Intervals(
            start_ns=numpy.array(starts, dtype=numpy.int64),
            end_ns=numpy.array(ends, dtype=numpy.int64),
            label=numpy.arange(count),
            clock_id=video.anchor.clock_id,
            time_step_ns=step,
        )
    )


def _clips(real_worker: RealWorkers, python: str, path: str, count: int = CLIPS) -> list[Video]:
    """`count` consecutive clips of `FRAMES_PER_CLIP` frames of the clip at `path`, bound as the host binds them."""
    video = video_io.open_video(Path(path))
    times = json.loads(_in_env(python, TIMES, path))["times"]
    item = {"id": "a", "inputs": {"series": wire_form(video), "spans": _spans(video, times, FRAMES_PER_CLIP, count)}}
    [cut] = real_worker("signal.crop", "pyav").run([item], {"pad_s": 0.0, "backend_params": {}})
    assert "outputs" in cut, cut.get("error")
    held = [from_wire_form(c) for c in cut["outputs"]["clips"]]
    assert all(isinstance(c, Video) for c in held)
    return [c.model_copy(update={"stamp": video_io.stamp(c.source)}) for c in held if isinstance(c, Video)]


def _embed(
    real_worker: RealWorkers,
    clips: list[Video],
    *,
    alone: bool,
    **more: Any,  # noqa: ANN401 - a param
) -> list[numpy.ndarray]:
    """The vectors of `clips` through the default model's worker, each in a request of its own or all in one."""
    items = [{"id": f"c{i}", "inputs": {"video": wire_form(c)}} for i, c in enumerate(clips)]
    client = real_worker("video.embeddings", "transformers")
    params = {**PARAMS, **more, "backend_params": {}}
    results = [client.run([i], params)[0] for i in items] if alone else client.run(items, params)
    vectors = []
    for result in results:
        assert "outputs" in result, result.get("error")
        out = from_wire_form(result["outputs"]["embedding"])
        assert isinstance(out, Embedding)
        vectors.append(out.vector)
    return vectors


def _agree(a: numpy.ndarray, b: numpy.ndarray) -> bool:
    bound = RunConfigFile.load().thresholds.by_name["embedding"]
    return bool(numpy.isclose(a, b, rtol=bound.rtol, atol=bound.atol).all())


def test_a_clip_is_embedded_as_its_frames_read_directly(real_worker: RealWorkers, clip_path: str) -> None:
    """Each clip of the default model's worker equals the model's vector of the same frames, decoded in order."""
    python = _python(real_worker)
    clips = _clips(real_worker, python, clip_path)
    entry = CATALOGUE.default("video.embeddings")
    found = _embed(real_worker, clips, alone=True)
    for k, vector in enumerate(found):
        direct = json.loads(
            _in_env(
                python,
                DIRECT,
                clip_path,
                str(k * FRAMES_PER_CLIP),
                str(FRAMES_PER_CLIP),
                entry.id,
                entry.revision,
                real_worker.device,
            )  # fmt: skip
        )
        assert vector.shape == (1024,) and numpy.isfinite(vector).all()
        assert _agree(vector, numpy.asarray(direct)), f"clip {k}"
    assert not _agree(found[0], found[1])


def test_the_space_is_the_resolved_model_identity(real_worker: RealWorkers, clip_path: str) -> None:
    """The vector is in the space of the pinned default model: its id at its 40-hex commit."""
    [clip] = _clips(real_worker, _python(real_worker), clip_path, count=1)
    entry = CATALOGUE.default("video.embeddings")
    item = {"id": "a", "inputs": {"video": wire_form(clip)}}
    [result] = real_worker("video.embeddings", "transformers").run([item], {**PARAMS, "backend_params": {}})
    out = from_wire_form(result["outputs"]["embedding"])
    assert isinstance(out, Embedding) and out.space == f"{entry.id}@{entry.revision}"


def test_a_clip_decodes_only_its_span_in_the_worker(real_worker: RealWorkers, clip_path: str) -> None:
    """The reader seeks to a clip's span and stops after the clip's frames: far fewer frames than the video holds."""
    python = _python(real_worker)
    clips = _clips(real_worker, python, clip_path)
    total = len(json.loads(_in_env(python, TIMES, clip_path))["times"])
    found = json.loads(_in_env(python, COUNTED, json.dumps(wire_form(clips[-1])), str(FRAMES_PER_CLIP)))
    assert found["ok"], found["error"]
    assert FRAMES_PER_CLIP <= found["decoded"] < total


def test_batch_invariant_transformers_video(real_worker: RealWorkers, clip_path: str) -> None:
    """The clips of one request, embedded together, are each the vector they have in a request of their own."""
    clips = _clips(real_worker, _python(real_worker), clip_path)
    alone = _embed(real_worker, clips, alone=True)
    together = _embed(real_worker, clips, alone=False)
    assert all(_agree(a, b) for a, b in zip(alone, together, strict=True))


def test_a_rotated_clip_is_embedded_upright_next_to_others(real_worker: RealWorkers, tmp_path: Path) -> None:
    """In a batch with upright ones a rotated video's clip has the vector it has alone, that of its upright twin."""
    python = _python(real_worker)
    clips = []
    for name, stated in (("upright", "unstated"), ("sideways", "stated"), ("sideways", "unstated")):
        path = tmp_path / f"{name}-{stated}.mp4"
        _in_env(python, MAKE_TURNED, str(path), str(2 * FRAMES_PER_CLIP + 1), name, stated)
        clips += _clips(real_worker, python, str(path), count=2)
    alone = _embed(real_worker, clips, alone=True)
    together = _embed(real_worker, clips, alone=False)
    assert all(_agree(a, b) for a, b in zip(alone, together, strict=True))
    upright, turned, sideways = (together[k : k + 2] for k in (0, 2, 4))
    assert all(_agree(a, b) for a, b in zip(upright, turned, strict=True))
    assert not any(_agree(a, b) for a, b in zip(upright, sideways, strict=True))


def test_peak_device_memory_of_the_models_own_clip_length(real_worker: RealWorkers, clip_path: str) -> None:
    """One clip of the model's own 64 frames is embedded; the worker's reported device peak is written to the file."""
    python = _python(real_worker)
    video = video_io.open_video(Path(clip_path))
    times = json.loads(_in_env(python, TIMES, clip_path))["times"]
    length = MODEL_FRAMES
    item = {"id": "a", "inputs": {"series": wire_form(video), "spans": _spans(video, times, length, 1)}}
    [cut] = real_worker("signal.crop", "pyav").run([item], {"pad_s": 0.0, "backend_params": {}})
    clip = from_wire_form(cut["outputs"]["clips"][0])
    assert isinstance(clip, Video)
    held = clip.model_copy(update={"stamp": video_io.stamp(clip.source)})
    with request_reports.collected() as reports:
        [vector] = _embed(real_worker, [held], alone=True, frames_per_clip=None)
    assert vector.shape == (1024,)
    device = [r.device for r in reports if r.device is not None]
    if real_worker.device == "cuda":
        assert device, "the worker measured no device memory on a cuda device"
    if os.environ.get(PEAK):
        Path(os.environ[PEAK]).write_text(
            json.dumps({"device": real_worker.device, "frames": length, "peak_allocated_bytes": device})
        )


def _one_x_indices(n_frames: int, source_fps: float, fps: float) -> list[int]:
    """The frames 1.x takes to resample a video from `source_fps` to `fps`, as `_resample_indices` of #646."""
    n_out = int(n_frames / source_fps * fps)
    indices: list[int] = (
        numpy.minimum(numpy.floor(numpy.arange(n_out) * source_fps / fps), n_frames - 1).astype(int).tolist()
    )
    return indices


@pytest.mark.parametrize("extension", ["mp4", "mov"])
@pytest.mark.parametrize("frames", [7, 37])
def test_an_exact_third_of_ntsc_on_a_coarse_time_base_takes_the_frames_1x_takes(
    real_worker: RealWorkers, tmp_path: Path, frames: int, extension: str
) -> None:
    """On a 30000/1001 file on a 1/600 time base `10000/1001`, and near its start `9.99` and `10`, is every third."""
    python = _python(real_worker)
    path = tmp_path / f"ntsc.{extension}"
    _in_env(python, MAKE_600, str(frames), str(path))
    per_clip = frames // 3
    assert _one_x_indices(frames, 30000 / 1001, 10000 / 1001)[:per_clip] == [3 * k for k in range(per_clip)]
    for fps in ("10000/1001", "9.99", "10"):
        found = json.loads(_in_env(python, TAKEN, str(path), fps, str(per_clip)))
        assert found["ok"], found["error"]
        assert found["asked"] == [[3 * k for k in range(per_clip)]], fps


def test_an_uneven_mkv_is_embedded_by_the_times_its_frames_carry(real_worker: RealWorkers, tmp_path: Path) -> None:
    """A variable frame rate is read as it is: 5 fps takes the first frame at or after each 200 ms, once each."""
    python = _python(real_worker)
    path = tmp_path / "uneven.mkv"
    _in_env(python, MAKE_UNEVEN, json.dumps([0, 40, 130, 220, 380, 430, 610, 900, 1040]), str(path))
    found = json.loads(_in_env(python, TAKEN, str(path), "5", "5"))
    assert found["ok"], found["error"]
    assert found["asked"] == [[0, 3, 5, 6, 7]]


@pytest.mark.parametrize("frames", [7, 37, 121])
@pytest.mark.parametrize(("fps", "step"), [("20000/1001", 3), ("10000/1001", 6), ("15000/1001", 4), ("60000/1001", 1)])
def test_exact_divisors_of_a_60000_1001_mkv_take_every_dth_frame_whatever_rate_it_states(
    real_worker: RealWorkers, tmp_path: Path, frames: int, fps: str, step: int
) -> None:
    """Matroska's millisecond ticks make a container state 19001/317 for 60000/1001 frames; the divisors still work."""
    python = _python(real_worker)
    path = tmp_path / "ntsc60.mkv"
    _in_env(python, MAKE_MKV_60, str(frames), str(path))
    per_clip = frames // step
    found = json.loads(_in_env(python, TAKEN, str(path), fps, str(per_clip)))
    assert found["ok"], found["error"]
    assert found["asked"] == [[step * k for k in range(per_clip)]]
