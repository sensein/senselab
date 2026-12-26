"""A video whose file states a rotation: what the frame reader and each task over frames get, in their locked envs."""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from senselab._api.packaged import CATALOGUE  # noqa: F401 - declares the backends
from senselab.video.tasks.describe_scene.api import DescribeSceneParams
from senselab.video.tasks.embeddings.api import EmbeddingsParams
from senselab.video.tasks.frame_metrics.api import FrameMetricsParams
from senselab.video.tasks.localize_events.api import LocalizeEventsParams
from senselab.video.tasks.sample_frames.api import SampleFramesParams
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.call import packaged
from senselab_core.testing.workers import RealWorkers

pytestmark = [pytest.mark.env, pytest.mark.model]

MATRICES = {0: (1, 0, 0, 1), 90: (0, -1, 1, 0), 180: (-1, 0, 0, -1), 270: (0, 1, -1, 0)}
"""The display matrix (its first two columns of the first two rows) of each turn, in degrees counterclockwise."""
UPRIGHT = {0: "RGBW", 90: "GWRB", 180: "WBGR", 270: "BRWG"}
"""The colors of the quarters of each upright frame, by row; as stored they are red, green, blue and white."""
UNTURNED = {"mirrored": (-1, 0, 0, 1), "flipped": (1, 0, 0, -1), "turned 90 and mirrored": (0, -1, -1, 0), "30": None}
"""Display matrices no quarter turn undoes; None stands for a turn of 30 degrees."""
LAYOUTS = [("yuv420p", 64, 48), ("yuv422p", 64, 48), ("yuv420p", 63, 47), ("yuv422p", 63, 47)]
MAKE = """
import json
import struct
import sys
from fractions import Fraction

import av
import numpy

path, layout, width, height = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
matrix = json.loads(sys.argv[5])
image = numpy.zeros((height, width, 3), numpy.uint8)
image[: height // 2, : width // 2] = (220, 20, 20)
image[: height // 2, width // 2 :] = (20, 200, 20)
image[height // 2 :, : width // 2] = (20, 20, 220)
image[height // 2 :, width // 2 :] = 230
out = av.open(path, "w", format="mp4")
stream = out.add_stream("ffv1", rate=10)
stream.width, stream.height, stream.pix_fmt = width, height, layout
for i in range(16):
    image[0, i % 4] = 128
    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
    frame.pts, frame.time_base = i, Fraction(1, 10)
    out.mux(stream.encode(frame))
out.mux(stream.encode())
out.close()
data = bytearray(open(path, "rb").read())
ONE = 1 << 16
at = data.index(struct.pack(">9i", ONE, 0, 0, 0, ONE, 0, 0, 0, 1 << 30), data.index(b"tkhd"))
a, b, c, d = (round(v * ONE) for v in matrix)
data[at : at + 36] = struct.pack(">9i", a, b, 0, c, d, 0, 0, 0, 1 << 30)
open(path, "wb").write(data)
"""
"""Writes a lossless video of four colors, then states the display matrix in its track header."""
STATE = """
import json
import sys
from fractions import Fraction

import av
import numpy

SEI = {"libx264": ("06", "0a"), "libx265": ("4e01", "18")}  # the NAL unit's header, and the message's last byte
path, codec, stated = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
out = av.open(path, "w")
stream = out.add_stream(codec, rate=10, options={"g": "4", "bf": "0", "x265-params": "keyint=4:bframes=0:log-level=0"})
stream.width, stream.height, stream.pix_fmt = 320, 240, "yuv420p"
image = numpy.zeros((240, 320, 3), numpy.uint8)
image[:120, :160], image[:120, 160:] = (220, 20, 20), (20, 200, 20)
image[120:, :160], image[120:, 160:] = (20, 20, 220), 230
packets = []
for i in range(12):
    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
    frame.pts, frame.time_base = i, Fraction(1, 10)
    packets += stream.encode(frame)
for packet in [*packets, *stream.encode()]:
    if packet.dts is None:
        continue
    data, degrees = bytes(packet), stated.get(str(round(packet.pts * packet.time_base * 10)))
    if degrees is not None:
        header, last = SEI[codec]
        turn = {0: "0000", 90: "0800", 180: "1000", 270: "1800"}[degrees]
        data = bytes.fromhex("00000001" + header + "2f03" + turn + last + "80") + data
    made = av.Packet(data)
    made.pts, made.dts, made.time_base = packet.pts, packet.dts, packet.time_base
    made.stream, made.is_keyframe = stream, packet.is_keyframe
    out.mux(made)
out.close()
"""
"""Writes a video of 12 frames, a keyframe every fourth, that states a rotation in its stream at the frames named.

The message is the display orientation SEI of H.264 and HEVC (payload 47): not cancelled, no mirroring, 16 bits of the
turn counterclockwise, and that it persists.
"""
LOOK = """
import json
import sys

import numpy


def quarters(image):
    image = numpy.asarray(image)
    height, width = image.shape[:2]
    points = [image[height * r // 4, width * c // 4].astype(int) for r in (1, 3) for c in (1, 3)]
    seen = "".join("W" if p.min() > 150 else "RGB"[int(p.argmax())] for p in points)
    return [seen, width, height]


form, params = json.loads(sys.argv[1]), json.loads(sys.argv[2])
item, seen = {"id": "a", "inputs": {"video": form}}, []
"""
STATED = (
    LOOK
    + """
import av
from senselab.multimodal import frames
from senselab_worker import container
from senselab_worker.faults import UnsupportedInput
from senselab_worker.files import clip_wire

reader, span = frames.PyAvFrames(), (500_000_000, 1_200_000_000)
stated = [f.side_data.get("DISPLAYMATRIX") is not None for f in av.open(form["source"]).decode(video=0)]
found = {"stated": stated, "rotation": container.probe(open(form["source"], "rb"))[0]["rotation"]}


def seen(video):
    given = []
    reader.visit(video, lambda i, t, frame, early: given.append(quarters(frames.rgb(frame))) or True)
    return given


def late():
    [(times, root)] = reader.roots(form, [span])
    return seen({**clip_wire(form, span, root, None), "stamp": form["stamp"]})


for name, read in {"whole": lambda: seen(form), "late": late}.items():
    try:
        found[name] = read()
    except UnsupportedInput as error:
        found[name] = str(error)
print(json.dumps(found))
"""
)
COVERED = """
import io
import json
import struct
import sys

import av
import numpy
from senselab_worker import container


class Counted(io.FileIO):
    taken = 0

    def read(self, size=-1):
        data = super().read(size)
        self.taken += len(data)
        return data


path = sys.argv[1]
out = av.open(path, "w")
sound = out.add_stream("pcm_s16le", rate=48000, layout="mono")
cover = out.add_stream("png", rate=1)
cover.width, cover.height, cover.pix_fmt = 64, 48, "rgb24"
cover.disposition = av.stream.Disposition.attached_pic
[picture] = [*cover.encode(av.VideoFrame.from_ndarray(numpy.zeros((48, 64, 3), numpy.uint8))), *cover.encode()][:1]
out.mux(picture)
for i in range(60):
    frame = av.AudioFrame.from_ndarray(numpy.zeros((1, 48000), numpy.int16), format="s16", layout="mono")
    frame.rate, frame.pts = 48000, i * 48000
    out.mux(sound.encode(frame))
out.mux(sound.encode())
out.close()
found = {}
for name, read in {"streams": container.streams, "probe": container.probe}.items():
    source = Counted(path)
    found[name] = {"video": [s for s in read(source) if s["kind"] == "video"], "taken": source.taken}
    [found[name]["video"][0].pop(k) for k in ("frame_rate",)]
print(json.dumps(found))
"""
"""Reads the streams of a minute of sound with a cover, and counts the bytes read."""
READER = (
    LOOK
    + """
import av
from senselab.multimodal import frames
from senselab_worker import container
from senselab_worker.faults import UnsupportedInput

reader = frames.PyAvFrames()
found = {"probe": container.probe(open(form["source"], "rb"))[0]}
found["probe"].pop("frame_rate")
try:
    pixels = reader.pixels(form, numpy.array([0, 5]))
    found["pixels"] = quarters(pixels[1])
    found["reduced"] = quarters(reader.pixels(form, numpy.array([5]), 32)[0])
    turn = {90: "cclock", 180: None, 270: "clock"}.get(params["degrees"], None)
    first = next(av.open(form["source"]).decode(video=0)).reformat(format="rgb24")
    graph = av.filter.Graph()
    steps = [("transpose", turn)] if turn else [("hflip", None), ("vflip", None)] if params["degrees"] == 180 else []
    last = graph.add_buffer(width=first.width, height=first.height, format=first.format.name, time_base=first.time_base)
    for name, given in [*steps, ("buffersink", None)]:
        step = graph.add(name, given)
        last.link_to(step)
        last = step
    graph.configure()
    graph.push(first)
    found["as FFmpeg's"] = bool(numpy.array_equal(graph.pull().to_ndarray(), pixels[0]))
    [(times, root)] = reader.roots(form, [(0, 1_000_000_000)])
    found["root"] = root
except UnsupportedInput as error:
    found["refused"] = str(error)
print(json.dumps(found))
"""
)
CUT = """
import json
import sys

import numpy
from senselab.multimodal import frames
from senselab.signal.tasks import crop_video, windows_video

form, spans, reader = json.loads(sys.argv[1]), json.loads(sys.argv[2]), frames.PyAvFrames()
crop = {"id": "a", "inputs": {"series": form, "spans": {**spans, "clock_id": form["anchor"]["clock_id"]}}}
length = {"length_s": 0.5, "hop_s": None, "tail": "keep", "min_tail_s": 0.0, "align": "frames"}
[cropped] = crop_video.handle(reader, [crop], {"pad_s": 0.0, "backend_params": {}})
[windowed] = windows_video.handle(reader, [{"id": "a", "inputs": {"series": form}}], {**length, "backend_params": {}})
found = {"errors": [str(r.get("error", "")) for r in (cropped, windowed)]}
if "outputs" in cropped:
    [clip] = cropped["outputs"]["clips"]
    pixels = reader.pixels({**clip, "stamp": form["stamp"]}, numpy.array([0]))
    found |= {"root": clip["frames_root"], "size": [pixels.shape[2], pixels.shape[1]]}
if "outputs" in windowed:
    found["windows"] = numpy.asarray(windowed["outputs"]["windows"]["start_ns"]).tolist()
print(json.dumps(found))
"""
"""Cuts one clip and lists the windows of a video, and reads the clip again."""
TASKS: dict[tuple[str, str], tuple[Any, str]] = {
    ("video.sample_frames", "pyav"): (
        SampleFramesParams(),
        """
from senselab.multimodal import frames
from senselab.video.tasks.sample_frames import pyav as worker

plain = worker.histograms
worker.histograms = lambda image, bins: (seen.append(image), plain(image, bins))[1]
[result] = worker.handle(frames.PyAvFrames(), [item], params)
""",
    ),
    ("video.frame_metrics", "pyav"): (
        FrameMetricsParams.model_validate({"tiles": [[0, 0, 48, 64]]}),
        """
from senselab.multimodal import frames
from senselab.video.tasks.frame_metrics import pyav as worker

plain = worker.measures
worker.measures = lambda image, given: (seen.append(image), plain(image, given))[1]
[result] = worker.handle(frames.PyAvFrames(), [item], params)
""",
    ),
    ("video.embeddings", "transformers"): (
        EmbeddingsParams(),
        """
from senselab.multimodal import frames
from senselab.video.tasks.embeddings import transformers as worker

model = worker.StubModel()
plain = model.embed
model.embed = lambda clip: (seen.append(clip[0]), plain(clip))[1]
[result] = worker.handle(worker.State(model, frames.PyAvFrames(), "stub"), [item], {**params, "frames_per_clip": 16})
""",
    ),
    ("video.describe_scene", "transformers"): (
        DescribeSceneParams(),
        """
from senselab.multimodal import frames
from senselab.video.tasks.describe_scene import describe


class Model:
    def reply(self, prompt, image, params):
        if image is not None:
            seen.append(image)
        return describe.Reply("", cut_off=False)


[result] = describe.describe_items("stub", Model(), frames.PyAvFrames(), [item], params)
""",
    ),
    ("video.localize_events", "vllm"): (
        LocalizeEventsParams.model_validate({"instruction": "List them.", "labels": {"a": "b"}, "fps": "5"}),
        """
from senselab.multimodal import frames
from senselab.video.tasks.localize_events import vllm as worker

engine = worker.StubEngine()
plain = engine.answer
engine.answer = lambda window: (seen.append(window.frames[0]), plain(window))[1]
state = worker.State(None, frames.PyAvFrames())
state.engine, state.settings = engine, {}
item["inputs"]["audio"] = {"format": "absent@1.0", "cause_class": "content", "cause": "no-audio", "source": None}
[result] = worker.handle(state, [item], {**params, "backend_params": {"settings": {}}})
""",
    ),
}
"""Each task over frames: a call's params, and a script that keeps the images its measures or model are given."""
TOLD = """
error = result.get("error")
print(json.dumps({"seen": [quarters(s) for s in seen[:1]], "ok": "outputs" in result, "error": str(error)}))
"""


def _python(real_worker: RealWorkers, task: str, name: str = "pyav") -> str:
    [backend] = [b for b in REGISTRY.backends(task) if b.name == name]
    return str(packaged().open_env(backend, real_worker.profile, real_worker.device).python)


def _in_env(python: str, code: str, *args: str) -> str:
    done = subprocess.run([python, "-I", "-c", code, *args], capture_output=True, text=True, check=False, timeout=600)
    assert done.returncode == 0, done.stderr[-4000:]
    return done.stdout


def _video(python: str, path: Path, matrix: Any, layout: str = "yuv420p", size: Any = (64, 48)) -> str:  # noqa: ANN401
    """Write the video and return its wire form as JSON."""
    _in_env(python, MAKE, str(path), layout, str(size[0]), str(size[1]), json.dumps(matrix))
    video = video_io.open_video(path)
    return json.dumps(wire_form(video.model_copy(update={"stamp": video_io.stamp(video.source)})))


@pytest.mark.parametrize(("layout", "width", "height"), LAYOUTS)
def test_every_quarter_turn_is_undone_and_told_apart(
    real_worker: RealWorkers, tmp_path: Path, layout: str, width: int, height: int
) -> None:
    """Frames are upright, as FFmpeg turns them, and so is the size reported; the turn is part of a clip's root."""
    python = _python(real_worker, "video.sample_frames")
    roots = []
    for degrees, matrix in MATRICES.items():
        form = _video(python, tmp_path / f"{degrees}.mp4", matrix, layout, (width, height))
        found = json.loads(_in_env(python, READER, form, json.dumps({"degrees": degrees})))
        size = [height, width] if degrees in {90, 270} else [width, height]
        assert found["pixels"] == [UPRIGHT[degrees], *size], (degrees, found)
        assert found["reduced"][0] == UPRIGHT[degrees] and max(found["reduced"][1:]) == 32
        assert found["as FFmpeg's"] is True
        probe = found["probe"]
        assert [probe["width"], probe["height"], probe["rotation"]] == [*size, degrees]
        assert [probe["stored_width"], probe["stored_height"]] == [width, height]
        roots.append(found["root"])
    assert len(set(roots)) == len(MATRICES)


@pytest.mark.parametrize("kind", UNTURNED)
def test_a_video_no_quarter_turn_makes_upright_is_refused(real_worker: RealWorkers, tmp_path: Path, kind: str) -> None:
    """The reader refuses it before any frame is given; the probe reports the stored size and no upright one."""
    python = _python(real_worker, "video.sample_frames")
    matrix = UNTURNED[kind] or (0.866, -0.5, 0.5, 0.866)
    found = json.loads(_in_env(python, READER, _video(python, tmp_path / "a.mp4", matrix), '{"degrees": 0}'))
    assert "pixels" not in found and "display matrix" in found["refused"]
    assert ("video.standardize" in found["refused"]) is (kind != "flipped")
    probe = found["probe"]
    assert [probe["width"], probe["height"], probe["rotation"]] == [None] * 3
    assert [probe["stored_width"], probe["stored_height"]] == [64, 48]


@pytest.mark.parametrize(("task", "name"), TASKS)
def test_each_task_over_frames_gets_them_upright(
    real_worker: RealWorkers, tmp_path: Path, task: str, name: str
) -> None:
    """A task's measures or model are given the upright image, and a mirrored video is the item's typed fault."""
    params, script = TASKS[task, name]
    maker, python = _python(real_worker, "video.sample_frames"), _python(real_worker, task, name)
    given = json.dumps({**params.model_dump(mode="json"), "backend_params": {}})
    form = _video(maker, tmp_path / "a.mp4", MATRICES[90])
    found = json.loads(_in_env(python, LOOK + script + TOLD, form, given))
    assert [seen[0] for seen in found["seen"]] == [UPRIGHT[90]], found
    assert found["ok"] or task == "video.describe_scene", found
    mirrored = _video(maker, tmp_path / "b.mp4", UNTURNED["mirrored"])
    refused = json.loads(_in_env(python, LOOK + script + TOLD, mirrored, given))
    assert not refused["ok"] and not refused["seen"] and "display matrix" in refused["error"]


def test_a_clip_of_a_rotated_video_is_told_from_the_upright_ones(real_worker: RealWorkers, tmp_path: Path) -> None:
    """Its root differs and it is read again upright; windows are the same times; a mirrored video fails both tasks."""
    maker = _python(real_worker, "video.sample_frames")
    assert {_python(real_worker, task) for task in ("signal.crop", "signal.windows")} == {maker}
    spans = json.dumps({"start_ns": [200_000_000], "end_ns": [800_000_000], "label": [0]})
    found = {
        name: json.loads(_in_env(maker, CUT, _video(maker, tmp_path / f"{i}.mp4", matrix), spans))
        for i, (name, matrix) in enumerate(
            [("plain", MATRICES[0]), ("turned", MATRICES[90]), ("no", UNTURNED["mirrored"])]
        )
    }
    plain, turned = found["plain"], found["turned"]
    assert plain["size"] == [64, 48] and turned["size"] == [48, 64], found
    assert plain["root"] != turned["root"] and plain["windows"] == turned["windows"]
    assert all("display matrix" in error for error in found["no"]["errors"])


@pytest.mark.parametrize("codec", ["libx264", "libx265"])
def test_a_rotation_stated_in_the_stream_holds_between_the_frames_that_state_it(
    real_worker: RealWorkers, tmp_path: Path, codec: str
) -> None:
    """A message on some keyframes turns every frame, also after a seek past it; another rotation later is refused.

    PyAV shows the message of H.264 on the frames that carry it, and that of HEVC on those after it as well.
    """
    python = _python(real_worker, "video.sample_frames")

    def read(name: str, stated: dict[int, int]) -> dict[str, Any]:
        path = tmp_path / f"{name}.mkv"
        _in_env(python, STATE, str(path), codec, json.dumps(stated))
        video = video_io.open_video(path)
        form = json.dumps(wire_form(video.model_copy(update={"stamp": video_io.stamp(video.source)})))
        found = json.loads(_in_env(python, STATED, form, "{}"))
        if codec == "libx264":
            assert [i for i, has in enumerate(found["stated"]) if has] == list(stated), found
        return dict(found)

    for name, stated in {"each keyframe": {0: 90, 4: 90, 8: 90}, "once": {0: 90}}.items():
        found = read(name, stated)
        assert found["rotation"] == 90
        assert found["whole"] == [[UPRIGHT[90], 240, 320]] * 12 and found["late"] == [[UPRIGHT[90], 240, 320]] * 7
    found = read("changed", {0: 90, 8: 270})
    assert "rotation changes from 90 to 270" in found["whole"] and "rotation changes" in found["late"]


def test_a_cover_is_not_decoded_and_the_sound_behind_it_is_not_read(real_worker: RealWorkers, tmp_path: Path) -> None:
    """The streams of a long recording with a cover are told from its header; the cover has no upright size."""
    python = _python(real_worker, "multimodal.demux")
    path = tmp_path / "covered.mp4"
    found = json.loads(_in_env(python, COVERED, str(path)))
    assert path.stat().st_size > 5_000_000
    for told in found.values():
        [cover] = told["video"]
        assert cover["stored_width"] == 64 and cover.get("rotation") is None
        assert told["taken"] < path.stat().st_size / 4
