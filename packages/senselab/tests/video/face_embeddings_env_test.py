"""`video.face_embeddings` in its locked env with the pinned models, on videos made of one public portrait.

The portrait, of the astronaut Eileen Collins, is fetched and not kept in the repository. scikit-image ships it as
`astronaut.png` and says of it: from the NASA Great Images database, no known copyright restrictions, released into the
public domain. Source: NASA. It shows one person, from the front: no test here tells two people apart, and none shows a
face turned to the side.
"""

import hashlib
import os
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy
import pytest
import senselab.video.tasks.face_embeddings.sface_backend  # noqa: F401 - declares the backend
from facial_analysis_env_test import MARK_1X, ONE_X_MODULE, ROOT, VARIABLE, _in_env, _params, _python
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
SIZES = {
    "square": ((SIDE, SIDE), (10, 20, 30, 40, 80, 160, 240, 320, 400, 480, 640, 800), 160),
    "upright": ((1080, 1920), (30, 45, 60, 80, 120, 200, 400, 600, 800, 1000, 1200, 1500), 200),
}
"""The width and height of a picture, the heights in its pixels of the face in each frame, and that of the face the
others are compared with. The portrait's own is about 115, so the larger ones are enlarged."""
WIDTHS = (960, 640, 540, 480, 320, 240)
"""The values of `tile_width` they are looked at with: the packaged one, and smaller ones. An upright picture has the
longer side 960 at 540."""
CUT = tuple((height, percent) for height in (80, 160, 400) for percent in (0, 25, 50, 75))
"""The height of a face, and how many percent of its width the left edge of the frame cuts off."""
NARROW = 0.8
"""The width of the portrait's face, as a share of its height."""
WIDTHS = (960, 640, 480, 320, 240)
"""The values of `tile_width` they are looked at with: the packaged one, and smaller ones."""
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
    for tall, x, y in (map(int, face.split(":")) for face in faces.split(",") if face):
        scale = abs(tall) / 115
        size = {"width": round(portrait.width * scale), "height": round(portrait.height * scale)}
        large = portrait.reformat(**size, format="rgb24", interpolation="BICUBIC").to_ndarray()
        head = large[round(5 * scale) : round(200 * scale), round(138 * scale) : round(308 * scale)]
        head = head[:, ::-1] if tall < 0 else head
        top, left = y - round(120 * scale), x - head.shape[1] // 2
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
the middle of the face.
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
    """What is found at each height and `tile_width`, and how alike it is to one face, is printed.

    Faces that are neither small nor close, 80 to 400 pixels, are found at the packaged width.
    """
    (across, down), heights, like = SIZES[shape]
    path = draw((across, down), [f"{height}:{across // 2}:{down // 2}" for height in heights])
    table: dict[int, list[dict[str, float]]] = {}
    for width in WIDTHS:
        faces, embeddings = _found(real_worker, path, len(heights), [(0, 0, across, down)], tile_width=width)
        held, frame = _columns(faces), faces.start_ns * FPS // NS_PER_S
        first = [int(numpy.flatnonzero(frame == i)[0]) for i in range(len(heights))]
        if width == packaged_settings().tile_width:
            usual = embeddings.vectors[first[heights.index(like)]]
        table[width] = [
            {
                "drawn": height,
                "seen": round(float(held["face_height_px"][row]), 1),
                "of_drawn": round(float(held["face_height"][row] * down / height), 2),
                "faces": int(held["n_faces"][row]),
                "score": round(float(held["face_score"][row]), 3),
                "cosine": round(float(embeddings.vectors[row] @ usual), 3),
            }
            for height, row in zip(heights, first, strict=True)
        ]
        print(f"{shape}, tile_width {width}:", *table[width], sep="\n")
    record_property(f"faces_by_width_and_height_{shape}", str(table))
    assert all(row["faces"] == 1 for row in table[WIDTHS[0]] if 80 <= row["drawn"] <= 400)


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
        left = float(held["face_x"][row] * SIDE)
        seen = {"faces": held["n_faces"][row], "score": held["face_score"][row], "cosine": cosine}
        seen |= {"left": left, "right": left + held["face_width"][row] * SIDE, "seen": held["face_height_px"][row]}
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
    """With one tile over the whole frame: as many faces in every frame, in 1.x's order, at 1.x's rounded boxes."""
    python = reference_python(VARIABLE, MARK_1X, ONE_X_MODULE)
    path, frames = draw(size, drawn), len(drawn)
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
    print(f"{size}: {len(theirs)} faces, largest differences from 1.x: {far}")
    assert far["box"] <= 0.5 + CLOSE and far["score"] <= CLOSE and far["embedding"] <= CLOSE, far
