"""Clips of the files that phones, cameras and call recorders write, against one read of the whole, in the `av` env."""

import json
import subprocess
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from senselab._api.packaged import CATALOGUE  # noqa: F401 - declares the backends
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.call import packaged
from senselab_core.testing.workers import RealWorkers

pytestmark = [pytest.mark.env, pytest.mark.model]

FRAMES, GROUP = 40, 10


class Kind(NamedTuple):
    """How a file is written: its suffix, codec, that codec's options and the container's.

    With `packet` given, the stream is stored in packets of that many bytes, each with the time of the first frame that
    starts in it, so the file states no time for the other frames.
    """

    suffix: str
    codec: str
    options: dict[str, str]
    container: dict[str, str] = {}
    layout: str = "yuv420p"
    packet: int = 0


def _x264(more: str) -> dict[str, str]:
    return {"x264-params": f"keyint={GROUP}:min-keyint={GROUP}:scenecut=0:b-adapt=0:{more}"}


OPEN = _x264("bframes=3:open-gop=1")
HEVC = {"x265-params": f"keyint={GROUP}:min-keyint={GROUP}:scenecut=0:b-adapt=0:bframes=3:open-gop=1:log-level=0"}
FAST = {"g": str(GROUP), "deadline": "realtime", "cpu-used": "8"}
B_FRAMES = {"g": str(GROUP), "bf": "2"}
KINDS = {
    "phone, MP4 of H.264": Kind("mp4", "libx264", OPEN),
    "phone, MOV of H.264": Kind("mov", "libx264", OPEN),
    "phone, MP4 of HEVC": Kind("mp4", "libx265", HEVC),
    "phone, MOV of HEVC": Kind("mov", "libx265", HEVC),
    "phone, 3GP of MPEG-4": Kind("3gp", "mpeg4", B_FRAMES),
    "phone, MP4 of AV1": Kind("mp4", "libsvtav1", {"g": str(GROUP), "preset": "12"}),
    "camera, TS of H.264": Kind("ts", "libx264", OPEN),
    "camera, TS of H.264 in closed groups": Kind("ts", "libx264", _x264("bframes=3")),
    "camera, TS of HEVC": Kind("ts", "libx265", HEVC),
    "camera, TS of MPEG-2": Kind("ts", "mpeg2video", B_FRAMES),
    "camera, M2TS of H.264": Kind("m2ts", "libx264", OPEN),
    "camera, TS of H.264 without keyframes": Kind("ts", "libx264", _x264("bframes=0:intra-refresh=1")),
    "camera, TS of MPEG-1 with a time for some frames": Kind("ts", "mpeg1video", {"g": "7", "bf": "0"}, packet=12000),
    "camera, MPG of MPEG-2": Kind("mpg", "mpeg2video", B_FRAMES),
    "camera, AVI of H.264": Kind("avi", "libx264", _x264("bframes=0")),
    "camera, AVI of MPEG-4": Kind("avi", "mpeg4", B_FRAMES),
    "camera, AVI of JPEG": Kind("avi", "mjpeg", {}, layout="yuvj420p"),
    "recorder, MKV of H.264": Kind("mkv", "libx264", OPEN),
    "recorder, MKV of HEVC": Kind("mkv", "libx265", HEVC),
    "recorder, MP4 of H.264 in fragments": Kind("mp4", "libx264", OPEN, {"movflags": "frag_keyframe+empty_moov"}),
    "recorder, FLV of H.264": Kind("flv", "libx264", OPEN),
    "recorder, WebM of VP8": Kind("webm", "libvpx", {"g": str(GROUP), "deadline": "realtime"}),
    "recorder, WebM of VP9": Kind("webm", "libvpx-vp9", FAST),
    "recorder, WMV": Kind("wmv", "wmv2", {"g": str(GROUP)}),
}
DISORDERED = Kind("avi", "libx264", OPEN)
"""AVI states no times for B-frames, so they read in the order in which they are stored."""
MAKE = """
import itertools
import json
import sys
from fractions import Fraction

import av
import numpy

path, frames, (_, codec, options, container, layout, size) = sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3])
out = av.open(path, "w", options=container)
stream = out.add_stream(codec, rate=25, options=options)
stream.width, stream.height, stream.pix_fmt = 160, 128, layout
blocks = numpy.random.default_rng(0).integers(0, 255, (16, 40, 3), dtype=numpy.uint8)
scene = numpy.kron(blocks, numpy.ones((8, 8, 1), numpy.uint8))
packets = []
for i in range(frames):
    frame = av.VideoFrame.from_ndarray(scene[:, 3 * i : 3 * i + 160].copy(), format="rgb24")
    frame.pts, frame.time_base = i, Fraction(1, 25)
    packets += stream.encode(frame)
packets += stream.encode()
if size:
    data = b"".join(bytes(packet) for packet in packets)
    starts = [*itertools.accumulate((packet.size for packet in packets), initial=0)]
    whole, packets = packets, []
    for at in range(0, len(data), size):
        packets.append(av.Packet(data[at : at + size]))
        packets[-1].stream, packets[-1].time_base = stream, whole[0].time_base
        for start, packet in zip(starts, whole):
            if at <= start < at + size:
                packets[-1].pts, packets[-1].dts = packet.pts, packet.dts
                break
out.mux(packets)
out.close()
"""
"""Writes a scene that moves in each frame, so no two frames are equal and most are built from others."""
COMPARE = """
import json
import sys

import numpy
from senselab.multimodal import frames
from senselab_worker.faults import ContentFault
from senselab_worker.files import clip_wire

form, reader = json.loads(sys.argv[1]), frames.PyAvFrames()
LONG = 200_000_000


def shown(video):
    held = []

    def see(index, t, frame, early):
        held.append((t, frames._form(t, frame), frames.rgb(frame)))
        return True

    return reader.visit(video, see), held


try:
    _, whole = shown(form)
except ContentFault as error:
    refused = {"visit": str(error)}
    try:
        reader.roots(form, [(1, 1 << 40)])
    except ContentFault as other:
        refused["roots"] = str(other)
    print(json.dumps({"refused": refused}))
    raise SystemExit

wrong = {}
times = [t for t, _, _ in whole]
for start in sorted({t + by for t in times for by in (-1, 0, 1)}):
    span = (start, start + LONG)
    inside = [(t, pixels) for t, _, pixels in whole if span[0] <= t < span[1]]
    if start <= 0 or not inside:
        continue
    [(found, root)] = reader.roots(form, [span])
    [(_, expected)] = frames.digested([span], [stored for _, stored, _ in whole])
    clip = {**clip_wire(form, span, root, None), "stamp": form["stamp"]}
    line, held = shown(clip)
    last = numpy.array([len(inside) - 1])
    placed = []
    reader.visit_at(clip, lambda i, t, f, _: placed.append(frames.rgb(f)) or True, line, numpy.arange(len(inside)))
    checks = {
        "times": found == [t for t, _ in inside],
        "root": root == expected,
        "timeline": reader.timeline(clip).source_ns.tolist() == line.source_ns.tolist() == [t for t, _ in inside],
        "frames shown": numpy.array_equal([p for *_, p in held], [p for _, p in inside]),
        "frames at positions": numpy.array_equal(placed, [p for _, p in inside]),
        "one frame": numpy.array_equal(reader.pixels(clip, last)[0], inside[-1][1]),
    }
    if not all(checks.values()):
        wrong[start] = [name for name, right in checks.items() if not right]
print(json.dumps({"frames": len(whole), "distinct": len({p.tobytes() for *_, p in whole}), "wrong": wrong}))
"""
"""Cuts a clip at, just before and just after each frame, by every call that gives a clip's times or frames."""


def _python(real_worker: RealWorkers) -> str:
    [backend] = [b for b in REGISTRY.backends("signal.crop") if b.name == "pyav"]
    return str(packaged().open_env(backend, real_worker.profile, real_worker.device).python)


def _compared(python: str, path: Path, kind: Kind) -> dict[str, Any]:
    def run(code: str, *args: str) -> str:
        done = subprocess.run([python, "-I", "-c", code, *args], capture_output=True, text=True, check=False)
        assert done.returncode == 0, done.stderr[-4000:]
        return done.stdout

    run(MAKE, str(path), str(FRAMES), json.dumps(kind))
    video = video_io.open_video(path)
    form = json.dumps(wire_form(video.model_copy(update={"stamp": video_io.stamp(video.source)})))
    return dict(json.loads(run(COMPARE, form)))


@pytest.mark.timeout(300)
@pytest.mark.parametrize("name", KINDS)
def test_a_clip_is_the_frames_a_read_of_the_whole_file_has_in_its_span(
    real_worker: RealWorkers, tmp_path: Path, name: str
) -> None:
    """Wherever the clip starts, its times, its root and its pixels are those of the frames read in order."""
    kind = KINDS[name]
    found = _compared(_python(real_worker), tmp_path / f"a.{kind.suffix}", kind)
    assert found == {"frames": FRAMES, "distinct": FRAMES, "wrong": {}}


def test_no_clip_is_cut_from_a_file_whose_times_do_not_ascend(real_worker: RealWorkers, tmp_path: Path) -> None:
    """Its frames are not shown and no root is given, as the frames of a span are not next to each other."""
    found = _compared(_python(real_worker), tmp_path / "a.avi", DISORDERED)
    assert sorted(found["refused"]) == ["roots", "visit"]
    assert all("not in time order" in error for error in found["refused"].values())
