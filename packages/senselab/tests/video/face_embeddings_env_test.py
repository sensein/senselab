"""`video.face_embeddings` in its locked env with the pinned models, on videos made of one photograph of a person.

One video is a call of two tiles, the head and its mirror image; one shows the head twice in a tile, at two sizes; one
shows it from far to close. Another person's face is not in the repository, so no test here tells two people apart.
"""

from collections.abc import Callable
from pathlib import Path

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
    _params,
    _python,
)
from senselab.video.tasks.face_embeddings.settings import packaged_settings
from senselab.video.tile_rows import BOX, rows_wire
from senselab_core.kernel.results import EmbeddingRows, Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import video_io
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.golden import reference_python, run_golden
from senselab_core.testing.workers import RealWorkers
from senselab_worker.units import NS_PER_S

import senselab as sl

pytestmark = pytest.mark.model

TASK = "video.face_embeddings"
ACCEPTED = frozenset({"opencv/face_detection_yunet", "opencv/face_recognition_sface"})
GENERATOR = ROOT / "benchmarks" / "video_face_embeddings_golden_1x.py"
CALL = (1280, 720)
"""The width and height of the call."""
CLOSE = 1e-5
"""How far a score and a component of an embedding may be from 1.x's: the rounding of its float32."""
SIDE = 960
"""The width and height of the frames from far to close, which nothing scales."""
HEIGHTS = (10, 20, 30, 40, 80, 160, 240, 320, 400, 480, 640, 800)
"""The height in pixels of the face in each of them; the photograph's own is about 66."""
CUT = tuple((height, percent) for height in (80, 160, 400) for percent in (0, 25, 50, 75))
"""The height of a face, and how many percent of its width the left edge of the frame cuts off."""
NARROW = 0.75
"""The width of the photograph's face, as a share of its height."""
WIDTHS = (960, 640, 480, 320, 240)
"""The values of `tile_width` they are looked at with: the packaged one, and smaller ones."""
MAKE_CLOSER = """
import sys

import av
import numpy

photo, path, side = sys.argv[1], sys.argv[2], int(sys.argv[3])
faces = [tuple(map(int, face.split(":"))) for face in sys.argv[4:]]
photo = next(av.open(photo).decode(video=0))
out = av.open(path, "w")
stream = out.add_stream("mpeg4", rate=10)
context = stream.codec_context
context.width, context.height, context.pix_fmt, context.bit_rate = side, side, "yuv420p", 8_000_000
for height, middle in faces:
    scale = height / 66
    size = {"width": round(photo.width * scale), "height": round(photo.height * scale)}
    large = photo.reformat(**size, format="rgb24", interpolation="BICUBIC").to_ndarray()
    canvas = numpy.full((side, side, 3), 90, numpy.uint8)
    top, left = side // 2 - round(86 * scale), middle - round(181 * scale)
    shown = large[max(0, -top) : side - top, max(0, -left) : side - left]
    canvas[max(0, top) :, max(0, left) :][: shown.shape[0], : shown.shape[1]] = shown
    for packet in stream.encode(av.VideoFrame.from_ndarray(canvas, format="rgb24")):
        out.mux(packet)
for packet in stream.encode():
    out.mux(packet)
out.close()
"""
"""Encodes the photograph, one frame per `height:middle` of its face, the place of its middle across the frame."""


def _made(real_worker: RealWorkers, code: str, path: Path, *args: object) -> Path:
    """The video that `code` writes at `path`, encoded in the task's env."""
    _in_env(_python(real_worker, TASK), code, PHOTO, path, *args)
    return path


def _found(
    real_worker: RealWorkers, path: Path, frames: int, boxes: list[tuple[int, int, int, int]], **settings: int
) -> tuple[Intervals, EmbeddingRows]:
    """The faces in `boxes` of each frame of `path`; the item's twin in the same request has the same.

    `settings` stand in place of packaged ones.
    """
    video = wire_form(video_io.open_video(path))
    labels, spans = [f"T{i}" for i in range(len(boxes))], [(0, frames * NS_PER_S // FPS)] * len(boxes)
    tiles = rows_wire(labels, spans, dict.fromkeys(BOX, "px"), boxes, video["anchor"]["clock_id"], 1)
    items = [{"id": i, "inputs": {"video": video, "tiles": tiles}} for i in ("a", "b")]
    used = packaged_settings().model_dump(mode="json") | settings
    given = {**_params(TASK), "fps": str(FPS), "backend_params": {"settings": used}}
    results = real_worker(TASK, "sface").run(items, given)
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
    """What is found at each height and `tile_width`, and how alike it is to the face of 160, is printed.

    The detector's card gives 10 to 300 pixels: at the packaged width the faces from 80 to 240 are found.
    """
    path = _made(real_worker, MAKE_CLOSER, tmp_path / "closer.mp4", SIDE, *(f"{h}:{SIDE // 2}" for h in HEIGHTS))
    table: dict[int, list[dict[str, float]]] = {}
    for width in WIDTHS:
        faces, embeddings = _found(real_worker, path, len(HEIGHTS), [(0, 0, SIDE, SIDE)], tile_width=width)
        held, frame = _columns(faces), faces.start_ns * FPS // NS_PER_S
        first = [int(numpy.flatnonzero(frame == i)[0]) for i in range(len(HEIGHTS))]
        if width == packaged_settings().tile_width:
            usual = embeddings.vectors[first[HEIGHTS.index(160)]]
        table[width] = [
            {
                "drawn": height,
                "faces": int(held["n_faces"][row]),
                "height": round(float(held["face_height"][row] * SIDE), 1),
                "score": round(float(held["face_score"][row]), 3),
                "cosine": round(float(embeddings.vectors[row] @ usual), 3),
            }
            for height, row in zip(HEIGHTS, first, strict=True)
        ]
        print(f"tile_width {width}:", *table[width], sep="\n")
    record_property("faces_by_width_and_height", str(table))
    assert all(row["faces"] == 1 for row in table[WIDTHS[0]] if 80 <= row["drawn"] <= 240)


@pytest.mark.env
def test_a_face_that_the_edge_cuts_is_measured(
    real_worker: RealWorkers, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """A whole face of 80 or 160 at the edge is found; what is found of a cut or larger one is printed."""
    placed = [f"{height}:{round(height * NARROW * (0.5 - percent / 100))}" for height, percent in CUT]
    path = _made(real_worker, MAKE_CLOSER, tmp_path / "cut.mp4", SIDE, *placed)
    faces, embeddings = _found(real_worker, path, len(CUT), [(0, 0, SIDE, SIDE)])
    held, frame = _columns(faces), faces.start_ns * FPS // NS_PER_S
    table = {}
    for i, (height, percent) in enumerate(CUT):
        row = int(numpy.flatnonzero(frame == i)[0])
        whole = int(numpy.flatnonzero(frame == i - i % 4)[0])
        cosine = float(embeddings.vectors[row] @ embeddings.vectors[whole])
        table[height, percent] = (int(held["n_faces"][row]), round(float(held["face_score"][row]), 3), round(cosine, 3))
    record_property("cut_faces", str(table))
    print("(height, percent cut): faces, score, cosine with the whole one:", *table.items(), sep="\n")
    assert table[80, 0][0] == table[160, 0][0] == 1


@pytest.mark.env
def test_the_task_runs_once_its_two_models_are_accepted(
    site_profile: Callable[..., ExecutionProfile], real_worker: RealWorkers, tmp_path: Path
) -> None:
    """Through the public call, with both models accepted by their names."""
    path = _made(real_worker, MAKE_CLOSER, tmp_path / "one.mp4", SIDE, f"160:{SIDE // 2}")
    video = video_io.open_video(path)
    whole = Intervals(start_ns=[0], end_ns=[NS_PER_S], label=["camera"], clock_id=video.anchor.clock_id, time_step_ns=1)
    config = sl.RunConfig(licenses=sl.LicensePolicy(accept=ACCEPTED))
    with sl.use(execution=site_profile(), config=config):
        found = sl.video.face_embeddings(video, whole).outputs["embeddings"]
    assert isinstance(found, EmbeddingRows) and found.missing == (None,) and found.vectors.shape == (1, 128)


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
