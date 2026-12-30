"""`video.face_embeddings` in its locked env with the pinned models, on videos made of one public portrait.

The portrait, of the astronaut Eileen Collins, is fetched and not kept in the repository. scikit-image ships it as
`astronaut.png` and says of it: from the NASA Great Images database, no known copyright restrictions, released into the
public domain. Source: NASA. It shows one person, from the front: no test here tells two people apart, and none shows a
face turned to the side.
"""

import hashlib
import json
import os
import re
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy
import pytest
import senselab.video.tasks.face_boxes.mediapipe_backend
import senselab.video.tasks.face_boxes.yunet_backend  # noqa: F401 - these declare the backends
import senselab.video.tasks.face_embeddings.sface_backend  # noqa: F401 - as above
from facial_analysis_env_test import MARK_1X, ONE_X_MODULE, ROOT, VARIABLE, _given_to, _in_env, _params, _python
from senselab.video.tasks.face_boxes.mediapipe_backend import MediapipeBoxesSettings
from senselab.video.tasks.face_boxes.settings import packaged_settings as boxes_settings
from senselab.video.tasks.face_embeddings.settings import packaged_settings
from senselab.video.tile_rows import BOX, rows_wire
from senselab_core.kernel.results import EmbeddingRows, Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.worker_client import WorkerClient
from senselab_core.testing.golden import reference_python, run_golden
from senselab_core.testing.workers import RealWorkers
from senselab_worker.units import NS_PER_S

import senselab as sl

pytestmark = pytest.mark.model

TASK = "video.face_embeddings"
ACCEPTED = frozenset({"opencv/face_detection_yunet", "opencv/face_recognition_sface"})
GENERATOR = ROOT / "benchmarks" / "video_face_embeddings_golden_1x.py"
PORTRAIT = (
    "https://raw.githubusercontent.com/scikit-image/scikit-image/e880b51bfb60ce339cb3931851cd035d15133519"
    "/src/_skimage2/data/astronaut.png",
    "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5",
)
"""The portrait's address and sha256."""
REQUIRED = "SENSELAB_FACE_PORTRAIT_REQUIRED"
"""The environment variable that, when set, makes a portrait that cannot be fetched a failure and not a skip."""
FPS = 10
"""The frame rate of the videos."""
CALL, TILES = (1280, 720), [(0, 180, 640, 360), (640, 180, 640, 360)]
"""The width and height of the call, and its two tiles."""
LONG, OFF = 30, 20
"""The frames of the call, and the one from which its second camera is off."""
PAIR, SHORT, ALONE = (640, 360), 15, 5
"""The size and the frames of a video of two faces; the first frames show the smaller alone, the last the larger."""
CLOSE = 1e-5
"""How far a score and a component of an embedding may be from 1.x's: the rounding of its float32."""
SIDE = 960
"""The width and height of a square picture that nothing scales."""
SIZES: dict[str, tuple[tuple[int, int], tuple[int, ...], int]] = {
    "square": ((SIDE, SIDE), (10, 20, 30, 40, 80, 160, 240, 320, 400, 480, 640, 800), 160),
    "upright": ((1080, 1920), (30, 45, 60, 80, 120, 200, 400, 600, 800, 1000, 1200, 1500), 200),
}
"""The width and height of a picture, the heights in its pixels of the face in each frame, and that of the face the
others are compared with. The portrait's own is about 115, so the larger ones are enlarged."""
NEAR = tuple(range(440, 521, 10))
"""Heights on both sides of the packaged `close_height`."""
ZOOM = tuple(range(400, 561, 8))
"""The heights of a face that comes closer from frame to frame."""
VERY_CLOSE = tuple(range(1200, 1801, 50))
"""The heights in an upright picture of faces that fill most of it or more."""
FRONT = tuple((behind, front) for behind in (900, 1000, 1100, 1200) for front in (470, 480, 490, 500))
"""The heights of a close face and of one in front of it, near the packaged `close_height`."""
CUT = tuple((height, percent) for height in (80, 160, 400) for percent in (0, 25, 50, 75))
"""The height of a face, and how many percent of its width the left edge of the frame cuts off."""
NARROW = 0.8
"""The width of the portrait's face, as a share of its height."""
DRAW = """
import sys

import av
import numpy

portrait, path, side_x, side_y, *frames = sys.argv[1:]
width, height = int(side_x), int(side_y)
portrait = next(av.open(portrait).decode(video=0))
out = av.open(path, "w")
stream = out.add_stream("mpeg4", rate=10)
context = stream.codec_context
context.width, context.height, context.pix_fmt, context.bit_rate = width, height, "yuv420p", 8_000_000
for faces in frames:
    canvas = numpy.full((height, width, 3), 90, numpy.uint8)
    for tall, x, y, *front in (map(int, face.split(":")) for face in faces.split(",") if face):
        scale = abs(tall) / 115
        size = {"width": round(portrait.width * scale), "height": round(portrait.height * scale)}
        large = portrait.reformat(**size, format="rgb24", interpolation="BICUBIC").to_ndarray()
        over, under, aside = (65, 70, 55) if front else (120, 75, 85)
        rows = slice(round((125 - over) * scale), round((125 + under) * scale))
        head = large[rows, round((223 - aside) * scale) : round((223 + aside) * scale)]
        head = head[:, ::-1] if tall < 0 else head
        top, left = y - round(over * scale), x - head.shape[1] // 2
        shown = head[max(0, -top) : height - top, max(0, -left) : width - left]
        canvas[max(0, top) :, max(0, left) :][: shown.shape[0], : shown.shape[1]] = shown
    for packet in stream.encode(av.VideoFrame.from_ndarray(canvas, format="rgb24")):
        out.mux(packet)
for packet in stream.encode():
    out.mux(packet)
out.close()
"""
"""Encodes the head of the portrait on gray, one frame per argument: its faces by commas, each `height:x:y`.

`height` is that of the face in pixels, about 115 in the portrait, and negative for the mirror image; `x` and `y` are
the middle of the face. With a fourth part, `:1`, it is the face with little of the hair, so that it covers less of one
behind it.
"""


SEARCHES = """
import json
import pickle
import sys
import time
from pathlib import Path

from senselab.video.tasks.face_embeddings import sface
from senselab.video.tile_frames import Sampling, each

init, item, params = pickle.loads(Path(sys.argv[1]).read_bytes())
state = sface.load(init)
settings = params["backend_params"]["settings"]
times = settings["close_reduction"]


def look(_, pixels):
    began = time.monotonic()
    ours = state.model.detect(pixels, settings)
    between = time.monotonic()
    copy = sface.reduced(pixels, times)
    small = state.model.detect(copy, settings)
    row = {"tile_s": round(between - began, 4), "copy_s": round(time.monotonic() - between, 4)}
    row |= {"in_tile": len(ours), "in_copy": len(small)}
    vectors = {}
    if small:
        close = sface.Face(small[0].placed * times, small[0].score, times)
        vectors["copy"] = state.model.embed(copy, small[0])
        vectors["tile_by_copy"] = state.model.embed(pixels, close)
        row["copy_height"] = round(float(close.placed[3]), 1)
    if ours:
        vectors["tile"] = state.model.embed(pixels, ours[0])
        row["tile_height"] = round(float(ours[0].placed[3]), 1)
    if ours and small:
        row["overlap"] = round(float(sface.overlap(ours[0].placed, close.placed)), 3)
        row["points_apart"] = round(float(abs(ours[0].placed[4:] - close.placed[4:]).max()), 1)
    units = {name: sface.unit(vector) for name, vector in vectors.items()}
    for one, other in (("copy", "tile_by_copy"), ("copy", "tile"), ("tile_by_copy", "tile")):
        if one in units and other in units:
            row[one + " . " + other] = round(float(units[one] @ units[other]), 3)
    print(row)


def boxes(_, pixels):
    copy = [face.placed[:4] * times for face in state.model.detect(sface.reduced(pixels, times), settings)]
    held = {
        "tile": [face.placed[:4] for face in state.model.detect(pixels, settings)],
        "copy": copy,
        "kept": [face.placed[:4] for face in sface.find(state.model, pixels, settings)],
    }
    print(json.dumps({name: [box.round().tolist() for box in found] for name, found in held.items()}))


sampling = Sampling(params["fps"], settings["max_fps"], settings["tile_width"])
shown = boxes if sys.argv[2:] else look
each(state.frames, item["inputs"]["video"], item["inputs"]["tiles"], sampling, shown)
"""
"""Prints for each frame the first face of each search, the overlap of the two and how alike their vectors are.

`tile_by_copy` is cut from the tile by the points that the copy gave, `copy` and `tile` each from its own picture.
With a second argument, prints as JSON the boxes `x, y, width, height` of each search, and of the faces kept.
"""


@pytest.fixture(scope="module")
def portrait(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The portrait, fetched once; a test is skipped where it cannot be, unless `REQUIRED` is set."""
    url, digest = PORTRAIT
    try:
        with urllib.request.urlopen(url, timeout=60) as answer:  # noqa: S310 - a pinned https address
            held = answer.read()
    except OSError as err:
        if os.environ.get(REQUIRED):
            raise
        pytest.skip(f"the portrait could not be fetched from {url}: {err}")
    assert hashlib.sha256(held).hexdigest() == digest, f"{url} is not the portrait"
    path = tmp_path_factory.mktemp("portrait") / "astronaut.png"
    path.write_bytes(held)
    return path


@pytest.fixture
def draw(real_worker: RealWorkers, portrait: Path, tmp_path: Path) -> Callable[..., Path]:
    """Return the video of a size and of frames, each the text of its faces as in `DRAW`, encoded in the task's env."""

    def drawn(size: tuple[int, int], frames: Sequence[str]) -> Path:
        path = tmp_path / "faces.mp4"
        _in_env(_python(real_worker, TASK), DRAW, portrait, path, *size, *frames)
        return path

    return drawn


def _call() -> list[str]:
    """The frames of a call: a face that moves in the first tile, its mirror image in the second until `OFF`."""
    return [f"200:{316 + i % 8}:350" + (f",-200:{956 + i % 8}:350" if i < OFF else "") for i in range(LONG)]


def _pair() -> list[str]:
    """The frames of two faces of 170 and 110 pixels in one picture."""
    return [
        ",".join([f"170:{160 + i % 8}:190"] * (i >= ALONE) + [f"110:{476 + i % 8}:190"] * (i < SHORT - ALONE))
        for i in range(SHORT)
    ]


def _inputs(path: Path, frames: int, boxes: list[tuple[int, int, int, int]]) -> dict[str, Any]:
    """The task's inputs: the video at `path`, and `boxes` over all its `frames` as tiles."""
    video = wire_form(video_io.open_video(path))
    labels, spans = [f"T{i}" for i in range(len(boxes))], [(0, frames * NS_PER_S // FPS)] * len(boxes)
    return {
        "video": video,
        "tiles": rows_wire(labels, spans, dict.fromkeys(BOX, "px"), boxes, video["anchor"]["clock_id"], 1),
    }


def _found(
    real_worker: RealWorkers, path: Path, frames: int, boxes: list[tuple[int, int, int, int]]
) -> tuple[Intervals, EmbeddingRows]:
    """The faces in `boxes` of each frame of `path`; the item's twin in the same request has the same.

    The peak memory of the worker is printed, where the system tells it.
    """
    items = [{"id": i, "inputs": _inputs(path, frames, boxes)} for i in ("a", "b")]
    given = {**_params(TASK), "fps": str(FPS)}
    given["backend_params"] = {"settings": packaged_settings().model_dump(mode="json")}
    worker = real_worker(TASK, "sface")
    results = worker.run(items, given)
    assert isinstance(worker, WorkerClient)
    status = Path(f"/proc/{worker.hello['pid']}/status")
    if status.exists():
        print("peak memory of the worker:", re.findall(r"VmHWM:\s*(.+)", status.read_text()))
    assert all("outputs" in r for r in results), [r.get("error") for r in results]
    (faces, embeddings), (other, twin) = (
        [from_wire_form(r["outputs"][port]) for port in ("faces", "embeddings")] for r in results
    )
    assert isinstance(faces, Intervals) and isinstance(embeddings, EmbeddingRows)
    assert isinstance(other, Intervals) and isinstance(twin, EmbeddingRows)
    numpy.testing.assert_array_equal(faces.values, other.values)
    numpy.testing.assert_array_equal(embeddings.vectors, twin.vectors)
    return faces, embeddings


def _columns(faces: Intervals) -> dict[str, numpy.ndarray]:
    assert faces.values is not None
    return {name: faces.values[:, k] for k, name in enumerate(faces.value_names)}


@pytest.mark.env
def test_each_tile_has_its_face_and_the_camera_that_is_off_none(
    real_worker: RealWorkers, draw: Callable[..., Path]
) -> None:
    """The points are the person's: seen from the front, the right eye is on the image's left."""
    faces, embeddings = _found(real_worker, draw(CALL, _call()), LONG, TILES)
    held, second = _columns(faces), faces.label == "T1"
    off = second & (faces.start_ns >= (OFF + 1) * NS_PER_S // FPS)
    assert held["face_present"][~off].mean() > 0.9 and not held["face_present"][off].any()
    assert [m == "no-face" for m in embeddings.missing] == (held["face_present"] == 0).tolist()
    shown = held["face_present"] == 1
    for name in ("nose", "mouth_left", "right_eye"):
        assert (held[f"{name}_x"][shown] > held["face_x"][shown]).all()
        assert (held[f"{name}_x"][shown] < (held["face_x"] + held["face_width"])[shown]).all()
    assert (held["right_eye_x"] < held["left_eye_x"])[shown].all()
    numpy.testing.assert_allclose(numpy.linalg.norm(embeddings.vectors[shown], axis=1), 1.0, atol=1e-6)
    first, mirrored = (embeddings.vectors[shown & (faces.label == tile)] for tile in ("T0", "T1"))
    print("least cosine of one face up to 7 pixels aside:", float((first @ first.T).min()))
    print("least cosine of that face and its mirror image:", float((first @ mirrored.T).min()))


@pytest.mark.env
@pytest.mark.parametrize("shape", SIZES)
def test_faces_from_far_to_close(
    shape: str,
    real_worker: RealWorkers,
    draw: Callable[..., Path],
    record_property: Callable[[str, object], None],
) -> None:
    """What is found at each height, and how alike it is to one face, is printed.

    From 80 pixels on every face is there once, however close, with a box within a tenth of the drawn height.
    """
    (across, down), heights, like = SIZES[shape]
    path = draw((across, down), [f"{height}:{across // 2}:{down // 2}" for height in heights])
    faces, embeddings = _found(real_worker, path, len(heights), [(0, 0, across, down)])
    held, frame = _columns(faces), faces.start_ns * FPS // NS_PER_S
    first = [int(numpy.flatnonzero(frame == i)[0]) for i in range(len(heights))]
    usual = embeddings.vectors[first[heights.index(like)]]
    table = [
        {
            "drawn": height,
            "seen": round(float(held["face_height_read"][row]), 1),
            "of_drawn": round(float(held["face_height"][row] / height), 2),
            "faces": int(held["n_faces"][row]),
            "score": round(float(held["face_score"][row]), 3),
            "cosine": round(float(embeddings.vectors[row] @ usual), 3),
        }
        for height, row in zip(heights, first, strict=True)
    ]
    record_property(f"faces_by_height_{shape}", str(table))
    print(f"{shape}:", *table, sep="\n")
    assert all(row["faces"] == 1 and abs(row["of_drawn"] - 1) <= 0.1 for row in table if row["drawn"] >= 80)


@pytest.mark.env
@pytest.mark.parametrize("heights", [NEAR, ZOOM], ids=["near-the-border", "coming-closer"])
def test_a_face_is_there_once_on_both_sides_of_the_border(
    heights: tuple[int, ...],
    real_worker: RealWorkers,
    draw: Callable[..., Path],
    record_property: Callable[[str, object], None],
) -> None:
    """Both searches are used; how far the box and the vector move from frame to frame is printed."""
    path = draw((SIDE, SIDE), [f"{height}:{SIDE // 2}:{SIDE // 2}" for height in heights])
    faces, embeddings = _found(real_worker, path, len(heights), [(0, 0, SIDE, SIDE)])
    held = _columns(faces)
    assert held["n_faces"].tolist() == [1] * len(heights)
    copied = held["face_height_read"] < 0.5 * held["face_height"]
    assert copied.any() and not copied.all()
    of_drawn = held["face_height"] / heights
    alike = (embeddings.vectors[1:] * embeddings.vectors[:-1]).sum(axis=1)
    steps = [
        {"drawn": h, "copy": bool(c), "of_drawn": round(float(o), 3), "cosine_with_the_last": round(float(a), 3)}
        for h, c, o, a in zip(heights, copied, of_drawn, [1.0, *alike], strict=True)
    ]
    crossing = copied[1:] != copied[:-1]
    moved = numpy.abs(numpy.diff(of_drawn))
    largest = {
        name: {"box": round(float(moved[at].max()), 3), "cosine": round(float(alike[at].min()), 3)}
        for name, at in (("across the border", crossing), ("elsewhere", ~crossing))
    }
    record_property("steps", str((largest, steps)))
    print(*steps, "largest steps:", largest, sep="\n")


@pytest.mark.env
@pytest.mark.parametrize("size", [(960, 1280), (1280, 960)], ids=["upright", "wide"])
def test_no_height_around_the_border_loses_a_face(
    size: tuple[int, int], real_worker: RealWorkers, draw: Callable[..., Path]
) -> None:
    """One face alone, from 440 to 560 pixels high, is there once in every frame."""
    heights = range(440, 561, 5)
    path = draw(size, [f"{height}:{size[0] // 2}:{size[1] // 2}" for height in heights])
    faces, _ = _found(real_worker, path, len(heights), [(0, 0, *size)])
    assert _columns(faces)["n_faces"].tolist() == [1] * len(heights)


@pytest.mark.env
def test_a_small_face_beside_or_inside_a_close_one_is_found(
    real_worker: RealWorkers, draw: Callable[..., Path]
) -> None:
    """Two faces in each frame, the close one from the copy: one of 120 beside one of 560, and of 100 inside 800."""
    path = draw((SIDE, SIDE), ["560:300:480,120:860:480", "800:480:480,100:250:760"])
    faces, _ = _found(real_worker, path, 2, [(0, 0, SIDE, SIDE)])
    held = _columns(faces)
    print("heights:", held["face_height"].round(1).tolist(), "seen:", held["face_height_read"].round(1).tolist())
    assert held["n_faces"].tolist() == [2] * 4
    assert held["face_height"] == pytest.approx([560, 120, 800, 100], rel=0.2)


@pytest.mark.env
@pytest.mark.parametrize("aside", [0, 150], ids=["in-the-middle", "to-a-side"])
def test_a_face_that_fills_an_upright_picture_is_there_once(
    aside: int, real_worker: RealWorkers, draw: Callable[..., Path]
) -> None:
    """The last one, larger than the picture, is printed only."""
    (across, down), *_ = SIZES["upright"]
    heights = (*VERY_CLOSE, 2200)
    path = draw((across, down), [f"{height}:{across // 2 + aside}:{down // 2}" for height in heights])
    faces, _ = _found(real_worker, path, len(heights), [(0, 0, across, down)])
    held, frame = _columns(faces), faces.start_ns * FPS // NS_PER_S
    found = {
        height: (int((held["face_present"][frame == i]).sum()), held["face_height"][frame == i].round())
        for i, height in enumerate(heights)
    }
    print("drawn: faces, heights:", *found.items(), sep="\n")
    assert [found[height][0] for height in VERY_CLOSE] == [1] * len(VERY_CLOSE)


@pytest.mark.env
def test_two_close_faces_side_by_side_are_two(real_worker: RealWorkers, draw: Callable[..., Path]) -> None:
    """Both are 600 pixels high, the second the mirror image."""
    path = draw((SIDE, SIDE), [f"600:240:{SIDE // 2}:1,-600:720:{SIDE // 2}:1"])
    held = _columns(_found(real_worker, path, 1, [(0, 0, SIDE, SIDE)])[0])
    print("heights:", held["face_height"].round(1).tolist(), "from:", held["face_height_read"].round(1).tolist())
    assert held["n_faces"].tolist() == [2, 2]


@pytest.mark.env
def test_a_face_in_front_of_a_close_one_stays_where_the_copy_shows_both(
    real_worker: RealWorkers, draw: Callable[..., Path], tmp_path: Path
) -> None:
    """The boxes of both searches are printed; the detector itself may find one face only."""
    size = (SIDE, 1600)
    frames = [f"{behind}:560:800,{front}:236:1000:1" for behind, front in FRONT]
    given = _given_to(real_worker, TASK, _inputs(draw(size, frames), len(frames), [(0, 0, *size)]), str(FPS), tmp_path)
    rows = [json.loads(row) for row in _in_env(_python(real_worker, TASK), SEARCHES, given, "boxes").splitlines()]
    print("(behind, in front): boxes x, y, width, height:", *zip(FRONT, rows, strict=True), sep="\n")
    both = [row for row in rows if len(row["copy"]) == 2]
    assert both and [len(row["kept"]) for row in both] == [2] * len(both)


@pytest.mark.env
@pytest.mark.parametrize("shape", SIZES)
def test_what_the_two_searches_give_for_one_face_is_printed(
    shape: str, real_worker: RealWorkers, draw: Callable[..., Path], tmp_path: Path
) -> None:
    """The overlap of the two boxes, and how alike the vectors are when cut from the tile and from the copy."""
    (across, down), heights, _ = SIZES[shape]
    drawn = [h for h in heights if h >= 320] + list(NEAR if shape == "square" else (520, 540, 560))
    path = draw((across, down), [f"{height}:{across // 2}:{down // 2}" for height in drawn])
    inputs = _inputs(path, len(drawn), [(0, 0, across, down)])
    given = _given_to(real_worker, TASK, inputs, str(FPS), tmp_path)
    rows = _in_env(_python(real_worker, TASK), SEARCHES, given).splitlines()
    print(f"{shape}:", *(f"{height}: {row}" for height, row in zip(drawn, rows, strict=True)), sep="\n")


@pytest.mark.env
def test_a_face_that_the_edge_cuts_is_measured(
    real_worker: RealWorkers, draw: Callable[..., Path], record_property: Callable[[str, object], None]
) -> None:
    """A whole face of 80 or 160 at the edge is found; what is found of a cut or larger one is printed."""
    placed = [f"{height}:{round(height * NARROW * (0.5 - percent / 100))}:{SIDE // 2}" for height, percent in CUT]
    path = draw((SIDE, SIDE), placed)
    faces, embeddings = _found(real_worker, path, len(CUT), [(0, 0, SIDE, SIDE)])
    held, frame = _columns(faces), faces.start_ns * FPS // NS_PER_S
    table = {}
    for i, (height, percent) in enumerate(CUT):
        row = int(numpy.flatnonzero(frame == i)[0])
        whole = int(numpy.flatnonzero(frame == i - i % 4)[0])
        cosine = float(embeddings.vectors[row] @ embeddings.vectors[whole])
        left = float(held["face_x"][row])
        seen = {"faces": held["n_faces"][row], "score": held["face_score"][row], "cosine": cosine}
        seen |= {"left": left, "right": left + held["face_width"][row], "seen": held["face_height_read"][row]}
        table[height, percent] = {name: round(float(value), 3) for name, value in seen.items()}
    record_property("cut_faces", str(table))
    print(
        "(height, percent cut): the face, its cosine with the whole one, and its box in pixels:",
        *table.items(),
        sep="\n",
    )
    assert table[80, 0]["faces"] == table[160, 0]["faces"] == 1


@pytest.mark.env
def test_the_task_runs_once_its_two_models_are_accepted(
    site_profile: Callable[..., ExecutionProfile], draw: Callable[..., Path]
) -> None:
    """Through the public call, with both models accepted by their names."""
    video = video_io.open_video(draw((SIDE, SIDE), [f"160:{SIDE // 2}:{SIDE // 2}"]))
    whole = Intervals(start_ns=[0], end_ns=[NS_PER_S], label=["camera"], clock_id=video.anchor.clock_id, time_step_ns=1)
    config = sl.RunConfig(licenses=sl.LicensePolicy(accept=ACCEPTED))
    with sl.use(execution=site_profile(), config=config):
        found = sl.video.face_embeddings(video, whole).outputs["embeddings"]
    assert isinstance(found, EmbeddingRows) and found.missing == (None,) and found.vectors.shape == (1, 128)


@pytest.mark.env
def test_the_face_boxes_are_the_faces_that_are_embedded(real_worker: RealWorkers, draw: Callable[..., Path]) -> None:
    """`video.face_boxes` gives the same rows on the call, with the detector alone."""
    path = draw(CALL, _call())
    faces, _ = _found(real_worker, path, LONG, TILES)
    given = {**_params("video.face_boxes"), "fps": str(FPS)}
    given["backend_params"] = {"settings": packaged_settings().model_dump(mode="json")}
    [result] = real_worker("video.face_boxes", "yunet").run([{"id": "a", "inputs": _inputs(path, LONG, TILES)}], given)
    boxes = from_wire_form(result["outputs"]["faces"])
    assert isinstance(boxes, Intervals) and boxes.value_names == faces.value_names
    numpy.testing.assert_array_equal(boxes.values, faces.values)
    numpy.testing.assert_array_equal(boxes.label, faces.label)
    numpy.testing.assert_array_equal(boxes.start_ns, faces.start_ns)


@pytest.mark.env
@pytest.mark.parametrize("shape", SIZES)
def test_mediapipes_detector_finds_a_face_from_far_to_close(
    shape: str, real_worker: RealWorkers, draw: Callable[..., Path], record_property: Callable[[str, object], None]
) -> None:
    """MediaPipe's detector gives one face a height, with its points in its box; what it finds is printed.

    From 80 pixels on every face is there once, but those that nearly fill the picture.
    """
    (across, down), heights, _ = SIZES[shape]
    path = draw((across, down), [f"{height}:{across // 2}:{down // 2}" for height in heights])
    items = [{"id": i, "inputs": _inputs(path, len(heights), [(0, 0, across, down)])} for i in ("a", "b")]
    given = {**_params("video.face_boxes"), "fps": str(FPS)}
    given["backend_params"] = {"settings": boxes_settings(MediapipeBoxesSettings).model_dump(mode="json")}
    results = real_worker("video.face_boxes", "mediapipe").run(items, given)
    assert all("outputs" in r for r in results), [r.get("error") for r in results]
    faces, twin = (from_wire_form(r["outputs"]["faces"]) for r in results)
    assert isinstance(faces, Intervals) and isinstance(twin, Intervals)
    numpy.testing.assert_array_equal(faces.values, twin.values)
    held, frame = _columns(faces), faces.start_ns * FPS // NS_PER_S
    table = {}
    for i, height in enumerate(heights):
        row = int(numpy.flatnonzero(frame == i)[0])
        seen = {"faces": held["n_faces"][row], "of_drawn": held["face_height"][row] / height}
        table[height] = {k: round(float(v), 2) for k, v in (seen | {"score": held["face_score"][row]}).items()}
    record_property(f"faces_by_height_mediapipe_{shape}", str(table))
    print(f"mediapipe, {shape}:", *table.items(), sep="\n")
    shown = held["face_present"] == 1
    for name in ("nose", "mouth", "right_eye", "left_eye"):
        assert (held[f"{name}_x"][shown] > held["face_x"][shown]).all()
        assert (held[f"{name}_x"][shown] < (held["face_x"] + held["face_width"])[shown]).all()
    assert (held["right_ear_x"] < held["right_eye_x"])[shown].all()
    assert (held["right_eye_x"] < held["left_eye_x"])[shown].all() and (held["left_eye_x"] < held["left_ear_x"])[
        shown
    ].all()
    assert all(table[height]["faces"] == 1 for height in heights if 80 <= height <= across / 2)


@pytest.mark.usecase
@pytest.mark.parametrize(("size", "drawn"), [(CALL, _call()), (PAIR, _pair())], ids=["call", "pair"])
def test_the_faces_and_their_embeddings_are_those_of_1x(  # noqa: PLR0913 - the video's two and the fixtures
    size: tuple[int, int],
    drawn: list[str],
    real_worker: RealWorkers,
    draw: Callable[..., Path],
    tmp_path: Path,
    record_property: Callable[[str, object], None],
) -> None:
    """One tile over the whole frame: the faces of every frame at 1.x's rounded boxes, once ordered by size as there."""
    python = reference_python(VARIABLE, MARK_1X, ONE_X_MODULE)
    path, frames = draw(size, drawn), len(drawn)
    golden = run_golden(python, GENERATOR, path, frames, tmp_path / "reference.json")
    faces, embeddings = _found(real_worker, path, frames, [(0, 0, *size)])
    held, frame = _columns(faces), faces.start_ns * FPS // NS_PER_S
    counts = [int(held["n_faces"][frame == i][0]) for i in range(frames)]
    assert counts == [len(item) for item in golden["items"]] and max(counts) == 2
    theirs = [face for item in golden["items"] for face in item]
    largest_first = numpy.lexsort((-held["face_width"] * held["face_height"], frame))
    shown = largest_first[held["face_present"][largest_first] == 1]
    boxes = numpy.stack([held[n][shown] for n in ("face_x", "face_y", "face_width", "face_height")], axis=1)
    boxes *= golden["size"][0] / size[0]
    far = {
        "box": float(numpy.abs(boxes - [f["box"] for f in theirs]).max()),
        "score": float(numpy.abs(held["face_score"][shown] - [f["score"] for f in theirs]).max()),
        "embedding": float(numpy.abs(embeddings.vectors[shown] - [f["embedding"] for f in theirs]).max()),
    }
    record_property("largest_differences", str(far))
    print(f"{size}: {len(theirs)} faces, largest differences from 1.x: {far}")
    assert far["box"] <= 0.5 + CLOSE and far["score"] <= CLOSE and far["embedding"] <= CLOSE, far
