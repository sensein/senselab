"""`video.tiles`, `video.face_landmarks` and `video.facial_affect` in their locked envs, on a call made of a photograph.

The call is two tiles on a dark canvas: a photograph of a person's head, moving slowly, and its mirror image; for the
last third the second tile is plain gray, a camera turned off. Each task runs on it once: the tests share what it gave.
"""

import pickle
import platform
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gallery_fixture as gallery
import numpy
import pytest
import senselab.video.tasks.face_landmarks.mediapipe_backend
import senselab.video.tasks.facial_affect.pyfeat_backend
import senselab.video.tasks.tiles.opencv_backend  # noqa: F401 - these declare the backends
from senselab.video.tasks import gaze
from senselab.video.tasks.facial_affect.settings import packaged_settings
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.call import packaged
from senselab_core.testing.golden import reference_python, run_golden
from senselab_core.testing.workers import RealWorkers

ROOT = Path(__file__).resolve().parents[4]
PHOTO = ROOT / "src" / "tests" / "data_for_testing" / "pose_data" / "single_person.jpg"
GENERATOR = ROOT / "benchmarks" / "video_facial_golden_1x.py"
MARK_1X = "d65b1f777eea54ae3993dfde53a434a23b7dd7aa"
VARIABLE = "VIDEO_FACIAL_1X_PYTHON"
ONE_X_MODULE = "senselab.video.tasks.facial_analysis"
FPS, FRAMES, OFF = 10, 45, 30
"""The call's frame rate and length, and the frame from which the second tile is gray."""
TILES = ((4, 182), (644, 182))
SIZE = (632, 356)
"""The drawn tiles: their left and top, and their width and height."""
CLOSE = {
    "cpu": {"deg": 5e-3, "cm": 5e-3, "1": 5e-4, "s": 1e-6},
    "cuda": {"deg": 1e-2, "cm": 1e-2, "1": 1e-2, "s": 1e-6},
}
"""How far from 1.x a measure may be, by the device it ran on and the unit of its column. Landmarks run on the CPU."""
NAMES_1X = {
    **{f"head_t{axis}": f"head_{axis}" for axis in "xyz"},
    "face_w": "face_width",
    "face_h": "face_height",
}
"""1.x's names of the columns that differ by more than `bs_` before or `_deg` after."""
ONLY_1X = {"geometry": set[str](), "affect": {"gaze_angle"}}
"""The columns of 1.x's tables that 2.x has none for: the angle of the gaze is that of its pitch and yaw."""
MAKE = f"""
import sys

import av
import numpy

photo = next(av.open(sys.argv[1]).decode(video=0))
large = photo.reformat(width=photo.width * 3, height=photo.height * 3, format="rgb24", interpolation="BICUBIC")
large = large.to_ndarray(format="rgb24")
width, height = {SIZE}
out = av.open(sys.argv[2], "w")
stream = out.add_stream("mpeg4", rate={FPS})
context = stream.codec_context
context.width, context.height, context.pix_fmt, context.bit_rate = 1280, 720, "yuv420p", 8_000_000
for i in range({FRAMES}):
    head = large[80 + i : 80 + i + height, 230 : 230 + width]
    canvas = numpy.full((720, 1280, 3), 26, numpy.uint8)
    for (x, y), tile in zip({TILES}, (head, head[:, ::-1] if i < {OFF} else 120), strict=True):
        canvas[y : y + height, x : x + width] = tile
    for packet in stream.encode(av.VideoFrame.from_ndarray(canvas, format="rgb24")):
        out.mux(packet)
for packet in stream.encode():
    out.mux(packet)
out.close()
"""
ENCODE = """
import sys

import av
import numpy

images = numpy.load(sys.argv[1])
out = av.open(sys.argv[2], "w")
stream = out.add_stream("mpeg4", rate=int(sys.argv[3]))
context = stream.codec_context
context.height, context.width = images.shape[1:]
context.pix_fmt, context.bit_rate = "yuv420p", 8_000_000
for image in images:
    for packet in stream.encode(av.VideoFrame.from_ndarray(numpy.repeat(image[..., None], 3, axis=2), format="rgb24")):
        out.mux(packet)
for packet in stream.encode():
    out.mux(packet)
out.close()
"""
"""Encodes the gray frames of an array file as MPEG-4."""
IMPORTED = """
import pickle
import sys
from pathlib import Path

from senselab.video.tasks.facial_affect import pyfeat

init, item, params = pickle.loads(Path(sys.argv[1]).read_bytes())
[result] = pyfeat.handle(pyfeat.load(init), [item], params)
assert "outputs" in result, result
assert "feat" in sys.modules
print("easing_functions" in sys.modules)
"""
"""Runs the affect worker's functions on one item, and says whether the env's GPL package was imported."""
REPORTERS = """
import importlib.metadata
import re

marks = (
    rb"play\\.googleapis\\.com|clearcut|HttpLoggingClient|TasksStats\\w*Logger"
    rb"|TasksDummyLogger|curl_easy_|NSURLSession"
)
found = set()
for file in importlib.metadata.files("mediapipe"):
    found |= {mark.decode().lower() for mark in re.findall(marks, file.locate().read_bytes(), re.IGNORECASE)}
print(*sorted(found))
"""
"""Prints which marks of MediaPipe's reporting code are in the files of the installed package."""
OFFLINE = """
import ctypes
import errno
import pickle
import struct
import sys
import time
from pathlib import Path

import numpy
from senselab.video.tasks.face_landmarks import mediapipe as worker

LOAD, EQUAL, AT_LEAST, RETURN = 0x20, 0x15, 0x35, 0x06
KILL, ALLOW, REFUSE = 0x80000000, 0x7FFF0000, 0x00050000 | errno.EACCES
FILTER = [
    (LOAD, 0, 0, 4),  # the architecture: another than x86_64 is killed
    (EQUAL, 1, 0, 0xC000003E),
    (RETURN, 0, 0, KILL),
    (LOAD, 0, 0, 0),  # the system call: one of the x32 table, or io_uring_setup, is killed
    (AT_LEAST, 7, 0, 0x40000000),
    (EQUAL, 2, 0, 41),
    (EQUAL, 5, 0, 425),
    (RETURN, 0, 0, ALLOW),
    (LOAD, 0, 0, 16),  # socket(): IPv4 and IPv6 are killed, any other family refused
    (EQUAL, 2, 0, 2),
    (EQUAL, 1, 0, 10),
    (RETURN, 0, 0, REFUSE),
    (RETURN, 0, 0, KILL),
]


class Program(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ushort), ("filter", ctypes.c_char_p)]


init, item, params = pickle.loads(Path(sys.argv[1]).read_bytes())
hold_s, attempt = float(sys.argv[2]), sys.argv[3] == "attempt"
state = worker.load(init)
assert "mediapipe" not in sys.modules
libc = ctypes.CDLL(None, use_errno=True)
code = b"".join(struct.pack("HBBI", *line) for line in FILTER)
assert libc.prctl(38, 1, 0, 0, 0) == 0  # PR_SET_NO_NEW_PRIVS
assert libc.syscall(317, 1, 1, ctypes.byref(Program(len(FILTER), code))) == 0, ctypes.get_errno()  # on every thread

[result] = worker.handle(state, [item], params)
assert "outputs" in result, result
tracker = state.model.tracker(params["backend_params"]["settings"])
tracker.detect(numpy.zeros((360, 640, 3), numpy.uint8), 0)
time.sleep(hold_s)
tracker.detect(numpy.zeros((360, 640, 3), numpy.uint8), 60_000)
tracker.close()
time.sleep(5)
print("closed", flush=True)
if attempt:
    address = struct.pack("=H2s4s8x", 2, (443).to_bytes(2, "big"), bytes([192, 0, 2, 1]))
    libc.connect(libc.socket(2, 1, 0), address, len(address))
print("finished", flush=True)
"""
"""Runs the landmark worker's functions on one item, then holds a tracker open; the kernel kills the process at
the first internet socket any of its code opens. With `attempt`, C code then opens one."""
Measured = dict[str, dict[str, numpy.ndarray]]


def _python(real_worker: RealWorkers, task: str) -> str:
    [backend] = REGISTRY.backends(task)
    return str(packaged().open_env(backend, real_worker.profile, real_worker.device).python)


def _in_env(python: str, code: str, *args: object) -> str:
    command = [python, "-I", "-c", code, *map(str, args)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout


def _given(runs: "Runs", task: str, directory: Path) -> Path:
    """A file of what the worker of `task` gets: its init, an item of the call, and params of one frame a second."""
    [backend] = REGISTRY.backends(task)
    entry = packaged().catalogue.backend_entry(backend)
    assert entry is not None
    init = {"model": {"source": "hf", "id": entry.id, "identity": entry.revision}, "device": runs.real_worker.device}
    params = {"fps": "1", "backend_params": backend.params().model_dump(mode="json")}
    given = directory / "given.pickle"
    given.write_bytes(pickle.dumps((init, {"id": "a", "inputs": runs.inputs}, params)))
    return given


def _outputs(real_worker: RealWorkers, task: str, inputs: dict[str, Any], **params: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    """The wire outputs of the item `inputs` and of its twin in the same request."""
    [backend] = REGISTRY.backends(task)
    given = {**params, "backend_params": backend.params().model_dump(mode="json")}
    results = real_worker(task, backend.name).run([{"id": i, "inputs": inputs} for i in ("a", "b")], given)
    assert all("outputs" in r for r in results), [r.get("error") for r in results]
    return [r["outputs"] for r in results]


class Runs:
    """The call and what each task gives on it, each made at its first use and kept in `held`."""

    def __init__(self, real_worker: RealWorkers, held: dict[str, Any], directory: Path) -> None:
        """Run on `real_worker`, and write the call in `directory`."""
        self.real_worker, self._held, self._directory = real_worker, held, directory

    @property
    def call(self) -> Path:
        """The synthetic call, encoded in the env of `video.tiles`."""
        path = self._directory / "call.mp4"
        if "call" not in self._held:
            _in_env(_python(self.real_worker, "video.tiles"), MAKE, PHOTO, path)
            self._held["call"] = wire_form(video_io.open_video(path))
        return path

    def outputs(self, task: str) -> list[dict[str, Any]]:
        """The wire outputs of `task` on the call and on its twin, at the call's own rate."""
        if task not in self._held:
            if task == "video.tiles":
                found = _outputs(self.real_worker, task, {"video": self.video})
            else:
                found = _outputs(self.real_worker, task, self.inputs, fps=str(FPS))
            self._held[task] = found
        kept: list[dict[str, Any]] = self._held[task]
        return kept

    @property
    def video(self) -> dict[str, Any]:
        """The wire form of the call."""
        assert self.call.is_file()
        kept: dict[str, Any] = self._held["call"]
        return kept

    @property
    def inputs(self) -> dict[str, Any]:
        """The inputs of the tasks that measure faces: the call and the tiles found in it."""
        return {"video": self.video, "tiles": self.outputs("video.tiles")[0]["tiles"]}

    def rows(self, task: str, port: str) -> Intervals:
        """The output `port` of `task` on the call."""
        return _intervals(self.outputs(task)[0][port])


@pytest.fixture(scope="module")
def held() -> dict[str, Any]:
    """What the tests of this module share."""
    return {}


@pytest.fixture
def runs(real_worker: RealWorkers, held: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Runs:
    """The tasks' runs on the call; a task that ran for an earlier test is not run again."""
    if "directory" not in held:
        held["directory"] = tmp_path_factory.mktemp("facial")
    return Runs(real_worker, held, held["directory"])


def _intervals(wire: dict[str, Any]) -> Intervals:
    found = from_wire_form(wire)
    assert isinstance(found, Intervals) and found.values is not None
    return found


def _by_tile(found: Intervals) -> Measured:
    assert found.values is not None
    return {
        tile: {n: found.values[found.label == tile, k] for k, n in enumerate(found.value_names)}
        for tile in ("T0", "T1")
    }


def _from_1x(columns: dict[str, list[float | None]], table: str, sides: tuple[int, int]) -> dict[str, numpy.ndarray]:
    """1.x's columns of one tile as 2.x has them: its names, and in `affect` its shares, presence and missing score.

    `sides` are the tile's width and height as the affect model sees it: 1.x's face boxes there are in those pixels.
    """
    out = {
        NAMES_1X.get(name, name.removeprefix("bs_").removesuffix("_deg")): numpy.array(values, dtype=float)
        for name, values in columns.items()
    }
    if table == "affect":
        score = out["face_score"]
        out["face_present"] = (score > 0).astype(float)
        out["face_score"] = numpy.where(score > 0, score, numpy.nan)
        for side, names in zip(sides, (("face_x", "face_width"), ("face_y", "face_height")), strict=True):
            out.update({name: out[name] / side for name in names if name in out})
    return out


def far_from_1x(
    found: dict[str, list[Intervals]], items: list[dict[str, Any]], bounds: dict[str, dict[str, float]]
) -> tuple[dict[str, float], list[str]]:
    """The largest difference of each column from 1.x's, and what is amiss: a column only one has, or one too far.

    `found` are the tables of 2.x whose columns are together those of one of 1.x's, `items` the tiles of the golden,
    `bounds` how far a column may be, by table and unit.
    """
    width = packaged_settings().tile_width
    scale = min(1.0, width / max(item["box"][2] for item in items))
    apart: dict[str, float] = {}
    amiss: list[str] = []
    for table, tables in found.items():
        units = {n: u for t in tables for n, u in zip(t.value_names, t.value_units, strict=True)} | {"time_s": "s"}
        measured = [_by_tile(t) for t in tables]
        for tile, item in zip(("T0", "T1"), items, strict=True):
            ours = {n: v for m in measured for n, v in m[tile].items()}
            ours["time_s"] = tables[0].start_ns[tables[0].label == tile] / 1e9
            theirs = _from_1x(item[table], table, (round(item["box"][2] * scale), round(item["box"][3] * scale)))
            amiss += [f"{table}.{n}: not in both" for n in set(ours) ^ (set(theirs) - ONLY_1X[table])]
            for name in ours.keys() & theirs.keys():
                key, a, b = f"{table}.{name}", ours[name], theirs[name]
                if a.shape != b.shape or not numpy.array_equal(numpy.isnan(a), numpy.isnan(b)):
                    amiss.append(f"{key}: other rows, or missing in other rows, of {tile}")
                    continue
                far = float(numpy.nan_to_num(numpy.abs(a - b)).max())
                apart[key] = max(apart.get(key, 0.0), far)
                if far > bounds[table][units[name]]:
                    amiss.append(f"{key}: {far:.2g} {units[name]} apart in {tile}")
    return apart, sorted(amiss)


def _check_faces(measured: Measured) -> None:
    """Every frame is a row; the first tile always has a face, the second until its camera is off."""
    first, second = measured["T0"]["face_present"], measured["T1"]["face_present"]
    assert first.size == second.size == FRAMES
    assert first.mean() > 0.9 and second[:OFF].mean() > 0.9 and not second[OFF + 1 :].any()
    assert numpy.array_equal(numpy.isnan(measured["T1"]["head_yaw"]), second == 0)
    yaw = [float(numpy.nanmedian(measured[t]["head_yaw"])) for t in ("T0", "T1")]
    assert yaw[0] < 0 < yaw[1], f"the head turned to the image's right, and its mirror image, have yaws {yaw}"


@pytest.mark.env
def test_the_tiles_are_the_drawn_ones(runs: Runs) -> None:
    """Two tiles, each inside the drawn one and at least 95 % of it a side."""
    tiles = runs.rows("video.tiles", "tiles")
    assert tiles.label.tolist() == ["T0", "T1"] and tiles.values is not None
    for (left, top), row in zip(TILES, tiles.values, strict=True):
        x, y, width, height = row[:4]
        assert left <= x and top <= y and x + width <= left + SIZE[0] and y + height <= top + SIZE[1]
        assert width >= 0.95 * SIZE[0] and height >= 0.95 * SIZE[1]


@pytest.mark.env
def test_a_shared_screen_is_another_layout(real_worker: RealWorkers, tmp_path: Path) -> None:
    """Through a codec: two tiles inside the drawn ones, and another layout while a screen is shared."""
    pair = gallery.CASES["gallery-pair"]
    shared = gallery.Case([(0, 0, gallery.WIDTH, gallery.HEIGHT)], (130,))
    images = [gallery.frame(shared if 10 <= i < 15 else pair, i)[::2, ::2] for i in range(20)]
    numpy.save(tmp_path / "images.npy", numpy.stack(images))
    path = tmp_path / "shared.mp4"
    _in_env(_python(real_worker, "video.tiles"), ENCODE, tmp_path / "images.npy", path, 10)
    [found, _] = _outputs(real_worker, "video.tiles", {"video": wire_form(video_io.open_video(path))})
    tiles, layout = _intervals(found["tiles"]), _intervals(found["layout"])
    assert tiles.values is not None
    for row, (x, y, w, h) in zip(tiles.values, pair.rects, strict=True):
        assert numpy.allclose(row[:4], [x / 2, y / 2, w / 2, h / 2], atol=10)
    assert layout.label.tolist() == ["reference", "different", "reference"]
    assert layout.start_ns.tolist() == [0, 1_000_000_000, 1_500_000_000]


@pytest.mark.env
@pytest.mark.model
@pytest.mark.parametrize(("task", "port"), [("video.face_landmarks", "faces"), ("video.facial_affect", "affect")])
def test_the_face_of_each_tile_is_measured(task: str, port: str, runs: Runs) -> None:
    """Faces, their absence and the turn of the head are as drawn; one item and its twin in a batch are equal."""
    first, twin = (_intervals(out[port]) for out in runs.outputs(task))
    numpy.testing.assert_array_equal(first.values, twin.values)
    measured = _by_tile(first)
    _check_faces(measured)
    if port == "affect":
        face = measured["T0"]
        emotions = sum(face[e] for e in ("neutral", "happy", "sad", "surprise", "fear", "disgust", "anger"))
        shown = face["face_present"] == 1
        assert numpy.allclose(numpy.asarray(emotions)[shown], 1.0, atol=1e-3)
        assert numpy.abs(face["valence"][shown]).max() <= 1 and numpy.abs(face["arousal"][shown]).max() <= 1


@pytest.mark.env
@pytest.mark.model
def test_the_affect_worker_does_not_import_the_gpl_package(runs: Runs, tmp_path: Path) -> None:
    """A model load and one item leave `easing_functions`, which a drawing helper of py-feat uses, unloaded."""
    given = _given(runs, "video.facial_affect", tmp_path)
    assert _in_env(_python(runs.real_worker, "video.facial_affect"), IMPORTED, given).split()[-1] == "False"


@pytest.mark.env
def test_no_file_of_mediapipe_holds_its_reporting_client(real_worker: RealWorkers) -> None:
    """Of the marks, only the logger that drops every event is there, which also shows that the library was read."""
    assert _in_env(_python(real_worker, "video.face_landmarks"), REPORTERS).split() == ["tasksdummylogger"]


@pytest.mark.env
@pytest.mark.model
@pytest.mark.skipif((sys.platform, platform.machine()) != ("linux", "x86_64"), reason="the filter is Linux x86_64's")
@pytest.mark.parametrize(("hold_s", "ends"), [("40", "finished"), ("0", "attempt")])
def test_the_landmark_worker_opens_no_connection(hold_s: str, ends: str, runs: Runs, tmp_path: Path) -> None:
    """Past the times MediaPipe 1.1.1 reports at, no internet socket was opened; one that is opened is caught."""
    given = _given(runs, "video.face_landmarks", tmp_path)
    command = [_python(runs.real_worker, "video.face_landmarks"), "-I", "-c", OFFLINE, str(given), hold_s, ends]
    done = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    printed, status = (["closed"], -signal.SIGSYS) if ends == "attempt" else (["closed", "finished"], 0)
    assert (done.returncode, done.stdout.split()) == (status, printed), done.stderr[-2000:]


@pytest.mark.usecase
@pytest.mark.model
def test_the_measures_are_those_of_1x(
    runs: Runs, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """At the call's own rate, so both read every frame: each column of 1.x but `ONLY_1X` is there, within `CLOSE`."""
    python = reference_python(VARIABLE, MARK_1X, ONE_X_MODULE)
    out = tmp_path / "reference.json"
    device = "cuda" if runs.real_worker.device == "cuda" else "cpu"
    golden = run_golden(python, GENERATOR, runs.call, len(TILES), out, str(float(FPS)), device)
    tiles = runs.rows("video.tiles", "tiles")
    assert tiles.values is not None
    assert tiles.values[:, :8].tolist() == [t["box"] + t["label"][0] for t in golden["items"]]
    faces = runs.outputs("video.face_landmarks")[0]["faces"]
    [looks] = gaze.handle(None, [{"id": "a", "inputs": {"faces": faces}}], {})
    found = {
        "geometry": [_intervals(faces), _intervals(looks["outputs"]["gaze"])],
        "affect": [runs.rows("video.facial_affect", "affect")],
    }
    apart, amiss = far_from_1x(found, golden["items"], {"geometry": CLOSE["cpu"], "affect": CLOSE[device]})
    worst = sorted(apart.items(), key=lambda kv: -kv[1])
    record_property("largest_differences", str(worst))
    print(f"differences from 1.x on {device}, largest first: {worst}")
    assert not amiss, amiss
