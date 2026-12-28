"""`video.tiles`, landmarks, gaze and affect on a video whose file states a rotation, against its upright twin.

Each file is a call of two tiles, stored without loss as RGB and turned, that states the turn which undoes it. It is as
wide as the models read it, so nothing is scaled and the upright pixels are the same in every file: the outputs must be
equal, to the last bit.
"""

import itertools
import json
from pathlib import Path
from typing import Any

import numpy
import pytest
from facial_analysis_env_test import PHOTO, _in_env, _params, _python
from senselab.video.tasks import gaze
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.media import Video
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.testing.workers import RealWorkers
from senselab_worker.files import clip_wire

pytestmark = [pytest.mark.env, pytest.mark.model]

TILES = ((3, 136), (483, 136))
SIZE = (474, 267)
"""The drawn tiles: their left and top, and their width and height."""
TURNS = {"upright": 0, "90": 90, "180": 180, "270": 270, "90, on the first keyframe": 90}
"""The files, and the degrees counterclockwise each states; the last in the H.264 stream, the others in the track."""
LATE = (1_550_000_000, 2_850_000_000)
"""The span of a clip whose frames are read from a seek to the second or the third keyframe, a second apart."""
MAKE = f"""
import json
import struct
import sys
from fractions import Fraction

import av
import numpy

photo, path, degrees, in_stream = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "True"
photo = next(av.open(photo).decode(video=0))
large = photo.reformat(width=photo.width * 9 // 4, height=photo.height * 9 // 4, format="rgb24").to_ndarray()
width, height = {SIZE}
out = av.open(path, "w")
stream = out.add_stream("libx264rgb", rate=10, options={{"qp": "0", "g": "10", "bf": "0", "preset": "ultrafast"}})
stream.width, stream.height, stream.pix_fmt = *((540, 960) if degrees % 180 else (960, 540)), "rgb24"
packets, drawn = [], []
for i in range(30):
    head = large[31 + i : 31 + i + height, 127 : 127 + width]
    canvas = numpy.full((540, 960, 3), 26, numpy.uint8)
    for (x, y), tile in zip({TILES}, (head, head[:, ::-1] if i < 24 else 120), strict=True):
        canvas[y : y + height, x : x + width] = tile
    drawn.append(canvas)
    frame = av.VideoFrame.from_ndarray(numpy.ascontiguousarray(numpy.rot90(canvas, -degrees // 90)), format="rgb24")
    frame.pts, frame.time_base = i, Fraction(1, 10)
    packets += stream.encode(frame)
for i, packet in enumerate(p for p in [*packets, *stream.encode()] if p.size):
    made = av.Packet(bytes.fromhex("00000001062f0308000a80") + bytes(packet) if in_stream and not i else bytes(packet))
    made.pts, made.dts, made.time_base = packet.pts, packet.dts, packet.time_base
    made.stream, made.is_keyframe = stream, packet.is_keyframe
    out.mux(made)
out.close()
if not in_stream:
    data, one = bytearray(open(path, "rb").read()), 1 << 16
    at = data.index(struct.pack(">9i", one, 0, 0, 0, one, 0, 0, 0, 1 << 30), data.index(b"tkhd"))
    a, b, c, d = {{0: (1, 0, 0, 1), 90: (0, -1, 1, 0), 180: (-1, 0, 0, -1), 270: (0, 1, -1, 0)}}[degrees]
    data[at : at + 36] = struct.pack(">9i", a * one, b * one, 0, c * one, d * one, 0, 0, 0, 1 << 30)
    open(path, "wb").write(data)
stored = list(av.open(path).decode(video=0))
undone = [numpy.array_equal(numpy.rot90(f.to_ndarray(format="rgb24"), degrees // 90), d) for f, d in zip(stored, drawn)]
stated = [i for i, f in enumerate(stored) if f.side_data.get("DISPLAYMATRIX") is not None]
print(json.dumps({{"undone": len(undone) == 30 and all(undone), "stated": stated}}))
"""
"""Writes a file of 30 frames, a keyframe every tenth, and tells whether the turn gives back the pixels drawn and which
frames state it. The bytes put before the first packet are H.264's display orientation message, of 90 degrees."""
ROOT = """
import json
import sys

from senselab.multimodal.frames import PyAvFrames

[(_, root)] = PyAvFrames().roots(json.loads(sys.argv[1]), [json.loads(sys.argv[2])])
print(root)
"""


def _stamped(video: Video) -> dict[str, Any]:
    return wire_form(video.model_copy(update={"stamp": video_io.stamp(video.source)}))


def _files(python: str, directory: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Each file of `TURNS`, whole and as its clip `LATE`."""
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for i, (name, degrees) in enumerate(TURNS.items()):
        in_stream = "keyframe" in name
        path = directory / f"{i}.{'mkv' if in_stream else 'mp4'}"
        made = json.loads(_in_env(python, MAKE, PHOTO, path, degrees, in_stream))
        assert made["undone"], f"{name}: the upright pixels are not the ones drawn"
        assert made["stated"] == ([0] if in_stream else [*range(30)] if degrees else made["stated"])
        whole = _stamped(video_io.open_video(path))
        root = _in_env(python, ROOT, json.dumps(whole), json.dumps(LATE)).strip()
        clip = from_wire_form(clip_wire(whole, LATE, root, None))
        assert isinstance(clip, Video)
        found |= {(name, "whole"): whole, (name, "late"): _stamped(clip)}
    return found


def _told(wire: dict[str, Any]) -> dict[str, Any]:
    """The rows of `wire` without the clock, which names the file."""
    return {name: held for name, held in wire.items() if name != "clock_id"}


def test_a_rotated_video_gives_what_its_upright_twin_does(real_worker: RealWorkers, tmp_path: Path) -> None:
    """The tiles, the layout, the landmarks, the gaze and the affect are equal, of the whole file and of a late clip."""
    videos = _files(_python(real_worker, "video.tiles"), tmp_path)

    def run(task: str, inputs: dict[tuple[str, str], dict[str, Any]], **params: str) -> dict[tuple[str, str], Any]:
        [backend] = REGISTRY.backends(task)
        given = {**_params(task), **params, "backend_params": backend.params().model_dump(mode="json")}
        items = [{"id": f"{name}, {part}", "inputs": held} for (name, part), held in inputs.items()]
        results = real_worker(task, backend.name).run(items, given)
        assert all("outputs" in r for r in results), [r.get("error") for r in results]
        return dict(zip(inputs, (r["outputs"] for r in results), strict=True))

    outputs = {"video.tiles": run("video.tiles", {key: {"video": video} for key, video in videos.items()})}
    inputs = {key: {"video": video, "tiles": outputs["video.tiles"][key]["tiles"]} for key, video in videos.items()}
    outputs["video.face_landmarks"] = run("video.face_landmarks", inputs, fps="10")
    outputs["video.facial_affect"] = run("video.facial_affect", inputs, fps="2")
    faces = [{"id": str(key), "inputs": held} for key, held in outputs["video.face_landmarks"].items()]
    looked = gaze.handle(None, faces, {**_params("video.gaze")})
    outputs["video.gaze"] = {key: r["outputs"] for key, r in zip(videos, looked, strict=True)}

    for part, taken in (("whole", 30), ("late", 13)):
        tiles = outputs["video.tiles"]["upright", part]["tiles"]
        assert tiles["label"].tolist() == ["T0", "T1"]
        assert numpy.abs(tiles["values"][:, :4] - [(*at, *SIZE) for at in TILES]).max() <= 12
        measured = outputs["video.face_landmarks"]["upright", part]["faces"]
        present = measured["values"][:, list(measured["value_names"]).index("face_present")]
        assert len(present) == 2 * taken and present[measured["label"] == "T0"].all()
        affect = outputs["video.facial_affect"]["upright", part]["affect"]
        assert affect["values"][:, list(affect["value_names"]).index("face_present")].any()
        for task, found in outputs.items():
            for name, port in itertools.product(TURNS, found["upright", part]):
                given, twin = found[name, part][port], found["upright", part][port]
                numpy.testing.assert_equal(_told(given), _told(twin), f"{task} {port} {name} {part}")
