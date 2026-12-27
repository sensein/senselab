"""`video.face_embeddings` in its locked env with the pinned models, on videos made of one photograph of a person.

One video is a call of two tiles, the head and its mirror image; one shows the head twice in a tile, at two sizes; one
shows it from far to close. Another person's face is not in the repository, so no test here tells two people apart.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy
import pytest
import senselab.video.tasks.face_embeddings.sface_backend  # noqa: F401 - declares the backend
from facial_analysis_env_test import (
    ALONE,
    FPS,
    FRAMES,
    MAKE,
    MAKE_PAIR,
    MARK_1X,
    OFF,
    ONE_X_MODULE,
    PAIR,
    PAIR_FRAMES,
    PHOTO,
    ROOT,
    VARIABLE,
    _in_env,
    _outputs,
    _python,
)
from senselab.video.tile_rows import BOX, rows_wire
from senselab_core.kernel.results import EmbeddingRows, Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.testing.golden import reference_python, run_golden
from senselab_core.testing.workers import RealWorkers
from senselab_worker.units import NS_PER_S

pytestmark = pytest.mark.model

TASK = "video.face_embeddings"
GENERATOR = ROOT / "benchmarks" / "video_face_embeddings_golden_1x.py"
CALL = (1280, 720)
"""The width and height of the call."""
CLOSE = 1e-5
"""How far a score and a component of an embedding may be from 1.x's: the rounding of its float32."""
SIDE = 960
"""The width and height of the frames from far to close, which nothing scales."""
HEIGHTS = (40, 80, 160, 240, 320, 400, 480, 640, 800)
"""The height in pixels of the face in each of them; the photograph's own is about 66."""
MAKE_CLOSER = """
import sys

import av
import numpy

photo, path, side, heights = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(h) for h in sys.argv[4:]]
photo = next(av.open(photo).decode(video=0))
out = av.open(path, "w")
stream = out.add_stream("mpeg4", rate=10)
context = stream.codec_context
context.width, context.height, context.pix_fmt, context.bit_rate = side, side, "yuv420p", 8_000_000
for height in heights:
    scale = height / 66
    size = {"width": round(photo.width * scale), "height": round(photo.height * scale)}
    large = photo.reformat(**size, format="rgb24", interpolation="BICUBIC").to_ndarray()
    top, left = (max(0, round(middle * scale) - side // 2) for middle in (86, 181))
    shown = large[top : top + side, left : left + side]
    canvas = numpy.full((side, side, 3), 90, numpy.uint8)
    canvas[: shown.shape[0], : shown.shape[1]] = shown
    for packet in stream.encode(av.VideoFrame.from_ndarray(canvas, format="rgb24")):
        out.mux(packet)
for packet in stream.encode():
    out.mux(packet)
out.close()
"""
"""Encodes the photograph, one frame per height of its face."""


def _made(real_worker: RealWorkers, code: str, path: Path, *args: object) -> Path:
    """The video that `code` writes at `path`, encoded in the task's env."""
    _in_env(_python(real_worker, TASK), code, PHOTO, path, *args)
    return path


def _found(
    real_worker: RealWorkers, path: Path, frames: int, boxes: list[tuple[int, int, int, int]]
) -> tuple[Intervals, EmbeddingRows]:
    """The faces in `boxes` of each frame of `path`; the item's twin in the same request has the same."""
    video = wire_form(video_io.open_video(path))
    labels, spans = [f"T{i}" for i in range(len(boxes))], [(0, frames * NS_PER_S // FPS)] * len(boxes)
    tiles = rows_wire(labels, spans, dict.fromkeys(BOX, "px"), boxes, video["anchor"]["clock_id"], 1)
    given: dict[str, Any] = {"video": video, "tiles": tiles}
    (faces, embeddings), (other, twin) = (
        [from_wire_form(out[port]) for port in ("faces", "embeddings")]
        for out in _outputs(real_worker, TASK, given, fps=str(FPS))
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
def test_each_tile_has_its_face_and_the_camera_that_is_off_none(real_worker: RealWorkers, tmp_path: Path) -> None:
    """The points are the person's: in the photograph the right eye is on the image's left; the mirror turns it."""
    path = _made(real_worker, MAKE, tmp_path / "call.mp4", OFF)
    faces, embeddings = _found(real_worker, path, FRAMES, [(4, 182, 632, 356), (644, 182, 632, 356)])
    held, second = _columns(faces), faces.label == "T1"
    off = second & (faces.start_ns >= (OFF + 1) * NS_PER_S // FPS)
    assert held["face_present"][~off].mean() > 0.9 and not held["face_present"][off].any()
    assert [m == "no-face" for m in embeddings.missing] == (held["face_present"] == 0).tolist()
    shown = held["face_present"] == 1
    for name in ("nose", "mouth_left", "right_eye"):
        assert (held[f"{name}_x"][shown] > held["face_x"][shown]).all()
        assert (held[f"{name}_x"][shown] < (held["face_x"] + held["face_width"])[shown]).all()
    assert (held["right_eye_x"] < held["left_eye_x"])[shown].all()
    vectors = embeddings.vectors[shown]
    numpy.testing.assert_allclose(numpy.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    print("least cosine between two frames of one tile:", float((vectors @ vectors.T)[: OFF // 2, : OFF // 2].min()))


@pytest.mark.env
def test_faces_from_far_to_close(
    real_worker: RealWorkers, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """The detector's card gives 10 to 300 pixels: those are found. What is found of larger ones is printed."""
    path = _made(real_worker, MAKE_CLOSER, tmp_path / "closer.mp4", SIDE, *HEIGHTS)
    faces, embeddings = _found(real_worker, path, len(HEIGHTS), [(0, 0, SIDE, SIDE)])
    held, frame = _columns(faces), faces.start_ns * FPS // NS_PER_S
    first = [int(numpy.flatnonzero(frame == i)[0]) for i in range(len(HEIGHTS))]
    like = embeddings.vectors[first] @ embeddings.vectors[first[HEIGHTS.index(160)]]
    table = [
        {"drawn": h, "faces": int(held["n_faces"][r]), "score": float(held["face_score"][r]), "cosine": float(c)}
        | {"height": float(held["face_height"][r] * SIDE)}
        for h, r, c in zip(HEIGHTS, first, like, strict=True)
    ]
    record_property("faces_by_height", str(table))
    print("faces by their height in pixels, and their cosine with the one of 160:", *table, sep="\n")
    assert all(row["faces"] == 1 for row in table if row["drawn"] <= 240), table


@pytest.mark.usecase
@pytest.mark.parametrize("name", ["call", "pair"])
def test_the_faces_and_their_embeddings_are_those_of_1x(
    name: str, real_worker: RealWorkers, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """With one tile over the whole frame: as many faces in every frame, in 1.x's order, at 1.x's rounded boxes."""
    python = reference_python(VARIABLE, MARK_1X, ONE_X_MODULE)
    if name == "call":
        path, frames, size = _made(real_worker, MAKE, tmp_path / "call.mp4", OFF), FRAMES, CALL
    else:
        width, height, sizes = PAIR
        path = _made(real_worker, MAKE_PAIR, tmp_path / "pair.mp4", width, height, *sizes.values(), PAIR_FRAMES, ALONE)
        frames, size = PAIR_FRAMES, (width, height)
    golden = run_golden(python, GENERATOR, path, frames, tmp_path / "reference.json")
    faces, embeddings = _found(real_worker, path, frames, [(0, 0, *size)])
    held, frame = _columns(faces), faces.start_ns * FPS // NS_PER_S
    counts = [int(held["n_faces"][frame == i][0]) for i in range(frames)]
    assert counts == [len(item) for item in golden["items"]] and max(counts) == 2
    theirs = [face for item in golden["items"] for face in item]
    shown = held["face_present"] == 1
    sides = [golden["size"][k % 2] for k in range(4)]
    boxes = numpy.stack([held[n][shown] for n in ("face_x", "face_y", "face_width", "face_height")], axis=1) * sides
    far = {
        "box": float(numpy.abs(boxes - [f["box"] for f in theirs]).max()),
        "score": float(numpy.abs(held["face_score"][shown] - [f["score"] for f in theirs]).max()),
        "embedding": float(numpy.abs(embeddings.vectors[shown] - [f["embedding"] for f in theirs]).max()),
    }
    record_property("largest_differences", str(far))
    print(f"{name}: {len(theirs)} faces, largest differences from 1.x: {far}")
    assert far["box"] <= 0.5 + CLOSE and far["score"] <= CLOSE and far["embedding"] <= CLOSE, far
