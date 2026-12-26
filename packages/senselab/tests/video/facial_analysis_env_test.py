"""`video.tiles`, `video.face_landmarks` and `video.facial_affect` in their locked envs, on a call made of a photograph.

The call is two tiles on a dark canvas: a photograph of a person's head, moving slowly, and its mirror image; for the
last third the second tile is plain gray, a camera turned off.
"""

import pickle
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy
import pytest
import senselab.video.tasks.face_landmarks.mediapipe_backend
import senselab.video.tasks.facial_affect.pyfeat_backend
import senselab.video.tasks.tiles.opencv_backend  # noqa: F401 - these declare the backends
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
CLOSE = 1e-2
"""How near 1.x a measure is, relative and absolute. It is not fitted."""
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
Measured = dict[str, dict[str, numpy.ndarray]]


@pytest.fixture(scope="module")
def call(real_worker: RealWorkers, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The synthetic call, encoded in the env of `video.tiles`."""
    path = tmp_path_factory.mktemp("facial") / "call.mp4"
    [backend] = REGISTRY.backends("video.tiles")
    python = str(packaged().open_env(backend, real_worker.profile, real_worker.device).python)
    subprocess.run([python, "-I", "-c", MAKE, str(PHOTO), str(path)], check=True, timeout=600)
    return path


def _run(real_worker: RealWorkers, task: str, name: str, inputs: dict[str, Any], **params: Any) -> dict[str, Any]:  # noqa: ANN401
    [backend] = [b for b in REGISTRY.backends(task) if b.name == name]
    given = {**params, "backend_params": backend.params().model_dump(mode="json")}
    items = [{"id": i, "inputs": inputs} for i in ("a", "b")]
    results = real_worker(task, name).run(items, given)
    assert all("outputs" in r for r in results), [r.get("error") for r in results]
    first, again = ({p: from_wire_form(v) for p, v in r["outputs"].items()} for r in results)
    for port, value in first.items():
        twin = again[port]
        assert isinstance(value, Intervals) and isinstance(twin, Intervals)
        numpy.testing.assert_array_equal(value.values, twin.values)
    return {**first, "wire": results[0]["outputs"]}


def _tiles(real_worker: RealWorkers, path: Path) -> tuple[Intervals, dict[str, Any]]:
    video = wire_form(video_io.open_video(path))
    out = _run(real_worker, "video.tiles", "opencv", {"video": video})
    return out["tiles"], {"video": video, "tiles": out["wire"]["tiles"]}


def _by_tile(found: Intervals) -> Measured:
    assert found.values is not None
    return {
        tile: {n: found.values[found.label == tile, k] for k, n in enumerate(found.value_names)}
        for tile in ("T0", "T1")
    }


def _check_faces(measured: Measured) -> None:
    """Every frame is a row; the first tile always has a face, the second until its camera is off."""
    first, second = measured["T0"]["face_present"], measured["T1"]["face_present"]
    assert first.size == second.size == FRAMES
    assert first.mean() > 0.9 and second[:OFF].mean() > 0.9 and not second[OFF + 1 :].any()
    assert numpy.array_equal(numpy.isnan(measured["T1"]["head_yaw"]), second == 0)
    yaw = [float(numpy.nanmedian(measured[t]["head_yaw"])) for t in ("T0", "T1")]
    assert yaw[0] < 0 < yaw[1], f"the head turned to the image's right, and its mirror image, have yaws {yaw}"


@pytest.mark.env
def test_the_tiles_are_the_drawn_ones(real_worker: RealWorkers, call: Path) -> None:
    """Two tiles, each inside the drawn one and at least 95 % of it a side."""
    tiles, _ = _tiles(real_worker, call)
    assert tiles.label.tolist() == ["T0", "T1"] and tiles.values is not None
    for (left, top), row in zip(TILES, tiles.values, strict=True):
        x, y, width, height = row[:4]
        assert left <= x and top <= y and x + width <= left + SIZE[0] and y + height <= top + SIZE[1]
        assert width >= 0.95 * SIZE[0] and height >= 0.95 * SIZE[1]


@pytest.mark.env
@pytest.mark.model
@pytest.mark.parametrize(
    ("task", "name", "port"),
    [("video.face_landmarks", "mediapipe", "faces"), ("video.facial_affect", "pyfeat", "affect")],
)
def test_the_face_of_each_tile_is_measured(
    task: str, name: str, port: str, real_worker: RealWorkers, call: Path
) -> None:
    """Faces, their absence and the turn of the head are as drawn; one item and its twin in a batch are equal."""
    _, inputs = _tiles(real_worker, call)
    measured = _by_tile(_run(real_worker, task, name, inputs, fps=str(FPS))[port])
    _check_faces(measured)
    if port == "affect":
        face = measured["T0"]
        emotions = sum(face[e] for e in ("neutral", "happy", "sad", "surprise", "fear", "disgust", "anger"))
        shown = face["face_present"] == 1
        assert numpy.allclose(numpy.asarray(emotions)[shown], 1.0, atol=1e-3)
        assert numpy.abs(face["valence"][shown]).max() <= 1 and numpy.abs(face["arousal"][shown]).max() <= 1


@pytest.mark.env
@pytest.mark.model
def test_the_affect_worker_does_not_import_the_gpl_package(
    real_worker: RealWorkers, call: Path, tmp_path: Path
) -> None:
    """A model load and one item leave `easing_functions`, which a drawing helper of py-feat uses, unloaded."""
    _, inputs = _tiles(real_worker, call)
    [backend] = REGISTRY.backends("video.facial_affect")
    entry = packaged().catalogue.backend_entry(backend)
    assert entry is not None
    init = {"model": {"source": "hf", "id": entry.id, "identity": entry.revision}, "device": real_worker.device}
    params = {"fps": "1", "backend_params": backend.params().model_dump(mode="json")}
    given = tmp_path / "given.pickle"
    given.write_bytes(pickle.dumps((init, {"id": "a", "inputs": inputs}, params)))
    python = str(packaged().open_env(backend, real_worker.profile, real_worker.device).python)
    command = [python, "-I", "-c", IMPORTED, str(given)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.split()[-1] == "False"


@pytest.mark.usecase
@pytest.mark.model
def test_the_measures_are_those_of_1x(
    real_worker: RealWorkers, call: Path, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """At the call's own rate, so both read every frame: the tiles, and each measure 1.x and 2.x share, agree."""
    python = reference_python(VARIABLE, MARK_1X, ONE_X_MODULE)
    out = tmp_path / "reference.json"
    device = "cuda" if real_worker.device == "cuda" else "cpu"
    golden = run_golden(python, GENERATOR, call, len(TILES), out, str(float(FPS)), device)
    tiles, inputs = _tiles(real_worker, call)
    assert tiles.values is not None and tiles.values[:, :4].tolist() == [t["box"] for t in golden["items"]]
    apart: dict[str, float] = {}
    for task, name, port, table in (
        ("video.face_landmarks", "mediapipe", "faces", "geometry"),
        ("video.facial_affect", "pyfeat", "affect", "affect"),
    ):
        measured = _by_tile(_run(real_worker, task, name, inputs, fps=str(FPS))[port])
        for ours, theirs in zip(measured.values(), golden["items"], strict=True):
            columns = theirs[table]
            named = {n: next((c for c in (n, f"{n}_deg", f"bs_{n}") if c in columns), None) for n in ours}
            assert sum(c is not None for c in named.values()) > len(ours) / 2, sorted(columns)
            for column, reference in named.items():
                if reference is not None and column != "face_score":
                    expected = numpy.array(columns[reference], dtype=float)
                    difference = numpy.nan_to_num(numpy.abs(ours[column] - expected))
                    key = f"{table}.{column}"
                    apart[key] = max(apart.get(key, 0.0), float(difference.max()))
                    if column not in ("face_x", "face_y") or table == "geometry":
                        numpy.testing.assert_allclose(ours[column], expected, CLOSE, CLOSE, err_msg=key)
    worst = sorted(apart.items(), key=lambda kv: -kv[1])[:8]
    record_property("largest_differences", str(worst))
    print(f"parity with 1.x on {device}: largest absolute differences {worst}")
