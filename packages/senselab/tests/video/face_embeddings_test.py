"""`video.face_embeddings` and its backend `sface`: the faces in each tile, and a vector for each."""

import platform
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import faces_per_frame_fixture
import numpy
import pytest
from senselab._api.call import ApiError
from senselab._api.information.types import CODE_EXAMPLES
from senselab._api.packaged import CATALOGUE
from senselab.multimodal.frames import StubFrames
from senselab.video import found_faces
from senselab.video.tasks.face_embeddings import sface as worker
from senselab.video.tasks.face_embeddings.api import FaceEmbeddings
from senselab.video.tasks.face_embeddings.settings import packaged_settings
from senselab.video.tile_rows import BOX, rows_wire
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Env, Registry
from senselab_core.kernel.embedding_space import embedding_purpose
from senselab_core.kernel.results import EmbeddingRows, Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.pools import served
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_core.testing.workers import mit_lock_records
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault

import senselab as sl

logic = pytest.mark.logic
TASK = "video.face_embeddings"
SETTINGS = packaged_settings().model_dump(mode="json")
STEP = 1_000_000_000 // AVI_FPS
NAMES = list(worker.COLUMNS)
SPACE = f"{worker.MODEL_ID}@{'a' * 40}"
ONE = ("T0", (0, 3 * STEP), (0, 0, 16, 16))


def _face(x: float, y: float, width: float, height: float, score: float = 0.9) -> found_faces.Face:
    """A face as the detector gives it: its box in pixels, and its points in the middle of it."""
    middle = [x + width / 2, y + height / 2]
    return found_faces.Face(numpy.array([x, y, width, height, *middle * 5], dtype=numpy.float32), score)


class _Model:
    """A model that finds the given faces, tile by tile, and embeds each as its width and height."""

    def __init__(self, *found: Sequence[found_faces.Face], vector: numpy.ndarray | None = None) -> None:
        self.found, self.vector = list(found), vector

        self.sizes: list[tuple[int, ...]] = []

    def detect(self, pixels: numpy.ndarray, settings: Mapping[str, Any]) -> list[found_faces.Face]:
        assert pixels.dtype == numpy.uint8 and settings == SETTINGS
        self.sizes.append(pixels.shape[:2])
        return list(self.found.pop(0))

    def embed(self, pixels: numpy.ndarray, face: found_faces.Face) -> numpy.ndarray:  # noqa: ARG002 - a Model
        if self.vector is not None:
            return self.vector
        return numpy.append(face.placed[2:4], numpy.zeros(worker.SIZE - 2, dtype=numpy.float32))


def _item(name: str, rows: Sequence[tuple[str, tuple[int, int], tuple[int, ...]]]) -> dict[str, Any]:
    video = wire_form(synth_video(scratch_directory() / f"fe-{name}.avi", frames=6, seed=2))
    clock = video["anchor"]["clock_id"]
    tiles = rows_wire(
        [r[0] for r in rows], [r[1] for r in rows], dict.fromkeys(BOX, "px"), [r[2] for r in rows], clock, STEP
    )
    return {"id": name, "inputs": {"video": video, "tiles": tiles}}


def _run(items: list[dict[str, Any]], model: Any = None, **more: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    state = worker.State(worker.StubModel() if model is None else model, StubFrames(), SPACE)
    params = {"fps": str(AVI_FPS), "backend_params": {"settings": SETTINGS}}
    return worker.handle(state, items, params | more)


def _outputs(result: dict[str, Any]) -> tuple[Intervals, EmbeddingRows]:
    """The two outputs, which have a row for each of the same faces."""
    assert "outputs" in result, result.get("error")
    faces, embeddings = (from_wire_form(result["outputs"][port]) for port in worker.OUTPUTS)
    assert isinstance(faces, Intervals) and isinstance(embeddings, EmbeddingRows) and list(faces.value_names) == NAMES
    assert len(faces.start_ns) == len(embeddings.missing)
    return faces, embeddings


def _column(faces: Intervals, name: str) -> list[float]:
    assert faces.values is not None
    return faces.values[:, NAMES.index(name)].tolist()  # type: ignore[no-any-return]


@logic
def test_two_faces_in_one_tile_are_two_rows_with_their_own_vectors() -> None:
    """They are in the order they were found in, in both outputs; each vector has length 1."""
    small, large = _face(0, 0, 3, 4), _face(4, 4, 6, 8)
    faces, embeddings = _outputs(_run([_item("two", [ONE])], _Model([small, large], [large], [large, small]))[0])
    assert (faces.start_ns // STEP).tolist() == [0, 0, 1, 2, 2]
    assert _column(faces, "n_faces") == [2, 2, 1, 2, 2]
    assert _column(faces, "face_width") == [3, 6, 6, 6, 3]
    assert _column(faces, "face_height_read") == [4, 8, 8, 8, 4]
    numpy.testing.assert_allclose(embeddings.vectors[:, :2], [[0.6, 0.8]] * 5, rtol=1e-6)
    assert embeddings.missing == (None,) * 5 and embeddings.space == SPACE


def _own_rows(result: dict[str, Any]) -> list[tuple[str, int, list[int]]]:
    """The tile, the frame and the size in pixels of each face, once its vector is the one `_Model` makes of it."""
    faces, embeddings = _outputs(result)
    sizes = numpy.array([_column(faces, "face_width"), _column(faces, "face_height")]).T
    shown = numpy.array(_column(faces, "face_present")) == 1
    assert [m is None for m in embeddings.missing] == shown.tolist()
    lengths = numpy.linalg.norm(sizes[shown], axis=1, keepdims=True)
    numpy.testing.assert_allclose(embeddings.vectors[shown][:, :2], sizes[shown] / lengths, rtol=1e-6)
    return [
        (str(label), int(start) // STEP, size.round().astype(int).tolist() if there else [])
        for label, start, size, there in zip(faces.label, faces.start_ns, sizes, shown, strict=True)
    ]


@logic
def test_every_vector_is_on_the_row_of_its_face() -> None:
    """In a batch of two videos, each with two tiles, one on screen from the second frame on, the other until it.

    In the frame that shows both, the tiles are looked at in the order they are given in.
    """
    rows = [("T1", (STEP, 3 * STEP), (8, 0, 8, 8)), ("T0", (0, 2 * STEP), (0, 0, 8, 8))]
    a, b, c, d, e, f, g = (_face(0, 0, *size) for size in ((1, 7), (4, 7), (3, 7), (6, 7), (7, 5), (7, 4), (7, 2)))
    model = _Model([a], [b, c], [d], [], [e], [], [c, f], [g])
    first, second = (_own_rows(result) for result in _run([_item(n, rows) for n in ("one", "two")], model))
    in_first = [("T0", 0, [1, 7]), ("T1", 1, [4, 7]), ("T1", 1, [3, 7]), ("T0", 1, [6, 7]), ("T1", 2, [])]
    in_second = [("T0", 0, [7, 5]), ("T1", 1, []), ("T0", 1, [3, 7]), ("T0", 1, [7, 4]), ("T1", 2, [7, 2])]
    assert first == in_first and second == in_second


@logic
def test_a_tile_without_a_face_keeps_its_row_and_says_so() -> None:
    """The row has no measures and no vector, between rows that have them."""
    face = _face(2, 2, 8, 8)
    faces, embeddings = _outputs(_run([_item("gap", [ONE])], _Model([face], [], [face]))[0])
    assert _column(faces, "face_present") == [1, 0, 1] and embeddings.missing == (None, "no-face", None)
    assert faces.values is not None
    assert numpy.isnan(faces.values[1, 2:]).all() and numpy.isnan(embeddings.vectors[1]).all()


@logic
@pytest.mark.parametrize("value", [0.0, numpy.nan])
@pytest.mark.parametrize(("spread", "cause"), [(0.0, "too-small"), (0.9, "too-small"), (3.0, "invalid-vector")])
def test_a_face_that_cannot_be_embedded_keeps_its_measures(value: float, spread: float, cause: str) -> None:
    """The model's answer, all zeros or no numbers, is no embedding; only points in one pixel make it `too-small`."""
    face = _face(2, 2, 8, 8)
    face.placed[4] += spread
    model = _Model([face], [], [], vector=numpy.full(worker.SIZE, value, numpy.float32))
    faces, embeddings = _outputs(_run([_item("tiny", [ONE])], model)[0])
    assert _column(faces, "face_present")[0] == 1 and embeddings.missing[0] == cause


@logic
def test_a_face_cut_by_the_edge_of_its_tile_keeps_its_box() -> None:
    """The detector places the part it does not see, so a box can start before the tile and end after it."""
    right = ("T0", (0, 3 * STEP), (8, 0, 8, 16))
    faces, embeddings = _outputs(_run([_item("edge", [right])], _Model([_face(-4, 8, 8, 16)], [], []))[0])
    assert [_column(faces, n)[0] for n in ("face_x", "face_y", "face_width", "face_height")] == [4, 8, 8, 16]
    assert embeddings.missing[0] is None


@logic
def test_the_points_are_named_in_the_detectors_order() -> None:
    """Each point goes to its own two columns, in the video's pixels: here twice those read, from (300, 50) on."""
    placed = numpy.arange(14, dtype=numpy.float32)
    [row] = found_faces.rows_of([found_faces.Face(placed, 0.5)], (10, 100), (300, 50, 200, 20), worker.COLUMNS)
    held = dict(zip(NAMES, row, strict=True))
    points = [n for n in NAMES if n.endswith(("_x", "_y")) and not n.startswith("face")]
    assert points[:4] == ["right_eye_x", "right_eye_y", "left_eye_x", "left_eye_y"] and len(points) == 10
    assert [held[n] for n in points] == pytest.approx([(300, 50)[v % 2] + 2 * v for v in range(4, 14)])
    assert [held[n] for n in ("face_x", "face_y", "face_width", "face_height", found_faces.SEEN)] == [300, 52, 4, 6, 3]


LARGE = numpy.zeros((900, 600, 3), numpy.uint8)
"""A tile in which a face can be close."""


def _joined(in_tile: Sequence[found_faces.Face], in_copy: Sequence[found_faces.Face]) -> list[tuple[float, float, int]]:
    """The left, the height and the reduction of each face `find` gives for what each search found."""
    found = worker.find(_Model(in_tile, in_copy), LARGE, SETTINGS)
    return [(float(f.placed[0]), float(f.placed[3]), f.reduction) for f in found]


@logic
def test_only_a_tile_higher_than_a_close_face_is_searched_twice() -> None:
    """The second search is of a third of the picture."""
    low, high = _Model([]), _Model([], [])
    worker.find(low, LARGE[: SETTINGS["close_height"]], SETTINGS)
    worker.find(high, LARGE, SETTINGS)
    assert low.sizes == [(480, 600)] and high.sizes == [(900, 600), (300, 200)]


@logic
def test_a_close_face_comes_from_the_copy_in_the_tiles_pixels() -> None:
    """Its box and points are three times those of the copy, its height the one it had there."""
    [face] = worker.find(_Model([_face(90, 60, 390, 400)], [_face(30, 20, 130, 200)]), LARGE, SETTINGS)
    assert face.placed.tolist() == [90, 60, 390, 600, *[285, 360] * 5]
    [row] = found_faces.rows_of([face], LARGE.shape, (0, 0, 600, 900), worker.COLUMNS)
    assert row[NAMES.index("face_height")] == 600 and row[NAMES.index("face_height_read")] == 200


@logic
@pytest.mark.parametrize(
    ("in_tile", "in_copy", "taken"),
    [(462, 161, (483, 3)), (462, 159, (462, 1)), (500, 159, (500, 1)), (500, 161, (483, 3))],
)
def test_a_face_near_the_border_is_there_once(in_tile: int, in_copy: int, taken: tuple[float, int]) -> None:
    """The copy's height decides; the tile's own face stays when the copy says that it is not close."""
    [found] = _joined([_face(90, 60, 350, in_tile)], [_face(30, 20, 117, in_copy)])
    assert found[1:] == taken


@logic
def test_a_small_face_beside_or_inside_a_close_one_stays() -> None:
    """So does a face that the copy missed, however large; the close one is there once."""
    close, beside, inside = _face(30, 20, 130, 200), _face(500, 100, 60, 80), _face(150, 400, 160, 200)
    assert _joined([_face(95, 70, 380, 590), beside, inside], [close]) == [(90, 600, 3), (500, 80, 1), (150, 200, 1)]
    assert _joined([_face(90, 60, 390, 600)], []) == [(90, 600, 1)]


@logic
@pytest.mark.parametrize(
    ("copy", "width", "tile", "overlap"),
    [(773, 540, 567, 0.64), (880, 570, 638, 0.59), (1385, 705, 650, 0.30)],
    ids=["800", "1000", "1500"],
)
def test_a_box_too_low_for_a_close_face_is_not_a_second_face(copy: int, width: int, tile: int, overlap: float) -> None:
    """The boxes measured for faces of 800, 1000 and 1500 pixels; a small face in front of one stays."""
    close, low = _face(0, 0, 0.8 * copy / 3, copy / 3), _face(20, 60, width, tile)
    small = _face(200, 300, 100, 125)
    tripled = found_faces.Face(close.placed * 3, close.score, 3)
    assert found_faces.overlap(low.placed, tripled.placed) == pytest.approx(overlap, abs=0.03)
    if copy == 1385:
        assert found_faces.overlap(low.placed, tripled.placed) < SETTINGS["face_overlap"]
    assert [reduction for *_, reduction in _joined([low], [close])] == [3]
    in_copy = _face(200 / 3, 100, 100 / 3, 125 / 3)
    assert [round(height) for _, height, _ in _joined([low, small], [close, in_copy])] == [copy, 125]


@logic
@pytest.mark.parametrize("parent", [900, 1000, 1100, 1200])
@pytest.mark.parametrize("child", [470, 480, 490, 500])
@pytest.mark.parametrize("left", [0, 200])
def test_a_face_in_front_that_the_copy_puts_below_the_border_stays(parent: int, child: int, left: int) -> None:
    """The copy sees both faces, that in front 20 pixels lower than the tile does and so not as a close one."""
    behind, front = _face(200, 0, 0.8 * parent, parent), _face(left, 300, 0.85 * child, child)
    in_copy = [_face(200 / 3, 0, 0.8 * parent / 3, parent / 3), _face(left / 3, 100, 0.8 * child / 3, (child - 20) / 3)]
    assert [round(height) for _, height, _ in _joined([behind, front], in_copy)] == [parent, child]


@logic
@pytest.mark.parametrize("height", range(150, 171, 2))
def test_a_face_that_only_the_copy_shows_is_there_once(height: int) -> None:
    """On both sides of `close_height`, alone and beside a face that the tile shows."""
    alone, beside = _face(30, 20, 120, height), _face(460, 100, 100, 130)
    assert _joined([], [alone]) == [(90, 3 * height, 3)]
    assert sorted(_joined([beside], [alone])) == [(90, 3 * height, 3), (460, 130, 1)]


@logic
def test_a_low_box_that_only_the_copy_shows_is_no_face() -> None:
    """The tile shows a face of that height, so one it does not show is an error of the copy."""
    assert _joined([], [_face(30, 20, 20, 25)]) == []


@logic
def test_two_faces_of_the_copy_that_overlap_a_little_stay() -> None:
    """The detector took them for two: a face not close is kept beside a close one that touches it."""
    close, other = _face(20, 20, 110, 200), _face(115, 60, 80, 140)
    assert sorted(_joined([], [close, other])) == [(60, 600, 3), (345, 420, 3)]


@logic
def test_a_wrong_box_of_the_tile_is_not_a_second_face_of_the_copys() -> None:
    """The face of the copy, 470 high, has a box in the tile that is too low, and overlaps it by less than the limit."""
    face, low = _face(30, 20, 125, 470 / 3), _face(110, 80, 260, 140)
    assert found_faces.overlap(low.placed, face.placed * 3) < SETTINGS["face_overlap"]
    assert _joined([low], [face]) == [(110, 140, 1)]


@logic
def test_a_high_box_mostly_outside_a_close_face_stays() -> None:
    """Two close faces side by side are two, also when the copy misses one of them."""
    left, right = _face(0, 100, 480, 600), _face(300, 100, 480, 600)
    assert len(_joined([left, right], [_face(0, 100 / 3, 160, 200)])) == 2
    assert len(_joined([left, right], [_face(0, 100 / 3, 160, 200), _face(100, 100 / 3, 160, 200)])) == 2


@logic
def test_the_copy_has_the_mean_of_each_square() -> None:
    """What is left over at the right and the bottom is cut off."""
    pixels = numpy.arange(4 * 7 * 3, dtype=numpy.uint8).reshape(4, 7, 3)
    assert worker.reduced(pixels, 3).tolist() == [[[24, 25, 26], [33, 34, 35]]]


@logic
def test_an_injected_fault_is_its_items_alone() -> None:
    """The item made to fail leaves the other as it was."""
    fault: dict[str, Any] = {FAULT_KEY: {"fail_items": ["a"]}}
    results = _run([_item(n, [ONE]) for n in ("a", "b")], **fault)
    assert isinstance(results[0]["error"], ContentFault) and len(_outputs(results[1])[1].missing) == 3


@logic
def test_no_tile_gives_no_rows() -> None:
    """An empty `tiles` finds nothing and has every column and the space."""
    faces, embeddings = _outputs(_run([_item("none", [])], _Model())[0])
    assert len(faces.start_ns) == 0 and embeddings.space == SPACE


class _Net:
    """A network of cv2 whose layers hold the weights `blobs`."""

    def __init__(self, *blobs: list[numpy.ndarray]) -> None:
        self.layers = [type("Layer", (), {"blobs": b})() for b in blobs]
        self.dnn = self

    def readNet(self, _: str) -> "_Net":  # noqa: N802 - cv2's name
        return self

    def getLayerNames(self) -> list[str]:  # noqa: N802 - as above
        return [str(i) for i in range(len(self.layers))]

    def getLayerId(self, name: str) -> int:  # noqa: N802 - as above
        return int(name)

    def getLayer(self, at: int) -> object:  # noqa: N802 - as above
        return self.layers[at]


@logic
def test_the_dtype_of_every_weight_is_read() -> None:
    """A layer without weights gives none, one with two gives two."""
    net = _Net([numpy.zeros(1, "f4"), numpy.zeros(1, "i1")], [], [numpy.zeros(1, "f4")])
    assert list(worker.computed(net, "a.onnx")) == ["float32", "int8", "float32"]


@logic
def test_the_model_and_the_detector_are_pinned_and_their_licenses_shown() -> None:
    """The embeddings are said to tell people apart; both licenses are shown, with why the terms are unclear."""
    [backend] = REGISTRY.backends(TASK)
    entry = CATALOGUE.default(TASK)
    assert (backend.name, backend.devices, backend.models) == ("sface", ("cpu",), (entry.id,))
    assert embedding_purpose(f"{entry.id}@{entry.revision}", REGISTRY) == "tells-people-apart"
    [companion] = backend.companions
    detector = CATALOGUE.entry(companion.model.id)
    assert companion.role == worker.DETECTOR and companion.model.ref == detector.revision
    assert entry.license.expression == "Apache-2.0" and "non-commercial" in str(entry.unclear)
    assert detector.license.expression == "MIT" and "non-commercial" in str(detector.unclear)


@pytest.mark.contract
def test_a_direct_call_gives_a_vector_for_every_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real worker, through the public call, on frames with no, one and three faces: the rows match one by one."""
    n_faces = [0, 1, 3, 3, 3]
    [real], registry = REGISTRY.backends(TASK), Registry()
    registry.add_task(REGISTRY.spec(TASK))
    module = faces_per_frame_fixture.__name__
    registry.add_backend(
        BackendSpec(
            task=TASK,
            name="counted",
            version="1",
            stack="dsp",
            env=Env.host(),
            devices=("cpu",),
            batch_invariant=True,
            worker=module,
            load_stub={},
            params=real.params,
            reads_clips=True,
        )
    )
    env = EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)
    empty = Catalogue.load("format: catalogue@2.0\nentries: []\n")
    monkeypatch.setenv("SENSELAB_CACHE", str(tmp_path / "cache"))
    video = synth_video(scratch_directory() / "fe-direct.avi", frames=3)
    whole = Intervals(start_ns=[0], end_ns=[3 * STEP], label=["camera"], clock_id=video.anchor.clock_id, time_step_ns=1)
    previous = use_packaged(Packaged(empty, lambda *_: env, registry, mit_lock_records))
    try:
        with served(tmp_path / "pool") as (session, _), sl.use(pool=session, execution=session.profile):
            outputs = sl.video.face_embeddings(video, whole, fps=str(AVI_FPS)).outputs
    finally:
        use_packaged(previous)
    faces, embeddings = outputs["faces"], outputs["embeddings"]
    assert isinstance(faces, Intervals) and isinstance(embeddings, EmbeddingRows)
    assert _column(faces, "n_faces") == n_faces
    assert len(embeddings.missing) == len(embeddings.vectors) == len(faces.start_ns) == len(n_faces)
    assert [m is None for m in embeddings.missing] == [n > 0 for n in n_faces]
    shown = numpy.array(n_faces) > 0
    assert faces.values is not None
    heights = faces.values[shown, NAMES.index("face_height_read")].round().astype(int).tolist()
    assert embeddings.vectors[shown].argmax(axis=1).tolist() == heights


@logic
def test_a_call_is_refused_until_both_models_are_accepted() -> None:
    """The last line of the error is the one to copy, with both ids."""
    video = synth_video(scratch_directory() / "fe-refused.avi", frames=2)
    whole = Intervals(start_ns=[0], end_ns=[STEP], label=["camera"], clock_id=video.anchor.clock_id, time_step_ns=1)
    with sl.use(config=sl.RunConfig()), pytest.raises(ApiError) as refused:
        sl.video.face_embeddings(video, whole)
    assert refused.value.envelope.code == "license_refused"
    line = str(refused.value).splitlines()[-1]
    assert 'accept={"opencv/face_detection_yunet", "opencv/face_recognition_sface"}' in line


@logic
def test_the_task_states_the_packaged_settings_it_names() -> None:
    """The rate, the tile width and the height of a close face in the description are the settings'."""
    said = " ".join(str(FaceEmbeddings.__doc__).split())
    assert f"{SETTINGS['max_fps']:g} frames a second when none is given" in said
    assert all(f"`{name}` ({SETTINGS[name]})" in said for name in ("tile_width", "close_height"))


@logic
def test_the_example_leaves_out_the_faces_that_the_edge_of_their_tile_cuts() -> None:
    """A call of two tiles, the second at the right and lower edge: faces at three edges, and one inside each."""
    code = CODE_EXAMPLES[TASK]
    lines = code[code.index("measure = {") : code.index("# A low score")]
    tiles = {"T0": (0, 0, 640, 360), "T1": (640, 360, 640, 360)}
    placed = [
        ("T0", 100, 100),
        ("T0", 540, 100),
        ("T0", 100, 260),
        ("T1", 640, 500),
        ("T1", 700, 360),
        ("T1", 800, 500),
    ]
    values = numpy.zeros((len(placed), len(NAMES)))
    values[:, [NAMES.index(f"face_{name}") for name in BOX]] = [(x, y, 100, 100) for _, x, y in placed]
    values[:, NAMES.index("face_height_read")] = 100
    held: dict[str, Any] = {
        "numpy": numpy,
        "faces": _rows([tile for tile, *_ in placed], NAMES, values),
        "tiles": _rows(list(tiles), BOX, list(tiles.values())),
    }
    exec(lines, held)  # noqa: S102 - the example's own lines
    assert held["kept"].tolist() == [0, 5]


def _rows(labels: list[str], names: Sequence[str], values: Any) -> Intervals:  # noqa: ANN401 - rows of numbers
    count = len(labels)
    return Intervals(
        start_ns=[0] * count,
        end_ns=[STEP] * count,
        label=labels,
        clock_id="sample",
        time_step_ns=1,
        value_names=tuple(names),
        value_units=("px",) * len(names),
        values=values,
    )


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith((TASK, "sface"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()
