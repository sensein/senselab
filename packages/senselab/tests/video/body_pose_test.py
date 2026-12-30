"""`video.body_pose` and its backends `movenet`, `mediapipe`, and `rtmw`: the named points of the person in each box."""

import hashlib
import sys
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy
import pytest
import senselab.video.tasks.body_pose.mediapipe_backend
import senselab.video.tasks.body_pose.movenet_backend
import senselab.video.tasks.body_pose.rtmw_backend  # noqa: F401 - these declare the backends
from huggingface_hub import constants
from senselab._api.call import ApiError
from senselab._api.describe import describe
from senselab._api.packaged import CATALOGUE
from senselab.multimodal.frames import StubFrames
from senselab.reference._catalog import task_entry
from senselab.video.tasks.body_pose import mediapipe, movenet, movenet_backend, rtmw
from senselab.video.tasks.body_pose.boxes import LEFT_OUT, LONG_ROWS, NO_FRAME, NOT_SQUARE, crop_of, posed
from senselab.video.tasks.body_pose.settings import packaged_mediapipe, packaged_movenet, packaged_rtmw
from senselab.video.tile_rows import BOX, rows_wire
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.identity import ModelRef
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.call import pin_model
from senselab_core.runtime.licenses import license_class, packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_worker.faults import UnsupportedInput

import senselab as sl

logic = pytest.mark.logic
STEP = 1_000_000_000 // AVI_FPS
NAN = float("nan")
FRAMES = 6
ADDED = {"mean": "1", "left": "px"}
COCO = (
    "nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow right_elbow left_wrist "
    "right_wrist left_hip right_hip left_knee right_knee left_ankle right_ankle"
).split()


@pytest.fixture(scope="module")
def video() -> dict[str, Any]:
    """A video of random pixels, as a worker gets it."""
    return dict(wire_form(synth_video(scratch_directory() / "body-pose.avi", frames=FRAMES, seed=3)))


def _rows(video: dict[str, Any], spans: list[tuple[float, float]], boxes: list[list[float]], unit: str = "px") -> Any:  # noqa: ANN401
    """Return rows over `spans`, in frames, with a column `track` before the box."""
    held = [(round(a * STEP), round(b * STEP)) for a, b in spans]
    columns = {"track": "1", **dict.fromkeys((f"person_{side}" for side in BOX), unit)}
    values = [[number, *box] for number, box in enumerate(boxes)]
    return rows_wire([f"p{n}" for n in range(len(boxes))], held, columns, values, video["anchor"]["clock_id"], STEP)


def _measure(pixels: numpy.ndarray, box: numpy.ndarray) -> list[float]:
    return [float(pixels.mean()), float(box[0])]


@logic
def test_each_row_is_kept_with_the_pose_of_its_own_frame(video: dict[str, Any]) -> None:
    """In the order given, not in time order, with the columns that were there."""
    rows = _rows(video, [(4, 5), (0, 1), (0, 1)], [[1, 2, 5, 6], [3, 2, 5, 6], [0, 0, 2, 2]])
    wire, counts = posed(StubFrames(), video, rows, None, ADDED, _measure)
    found = from_wire_form(wire)
    assert isinstance(found, Intervals) and found.values is not None
    assert found.value_names == ("track", *(f"person_{side}" for side in BOX), *ADDED)
    assert found.value_units[-2:] == ("1", "px")
    assert found.label.tolist() == ["p0", "p1", "p2"] and (found.start_ns // STEP).tolist() == [4, 0, 0]
    frames = StubFrames().pixels(video, numpy.array([4, 0]))
    numpy.testing.assert_allclose(found.values[:, 5], [frames[0].mean(), frames[1].mean(), frames[1].mean()])
    assert found.values[:, 0].tolist() == [0, 1, 2] and found.values[:, 6].tolist() == [1, 3, 0]
    assert counts == {LONG_ROWS: 0, LEFT_OUT: 0, NO_FRAME: 0, NOT_SQUARE: 0}


@logic
def test_the_boxes_in_a_video_of_pixels_that_are_not_square_are_counted(video: dict[str, Any]) -> None:
    """The model sees such a person squeezed or stretched."""

    class Wide(StubFrames):
        def square(self, video: Mapping[str, Any]) -> bool:
            return False

    rows = _rows(video, [(0, 1), (1, 2), (2, 3)], [[1, 1, 4, 4], [1, 1, 4, 4], [NAN] * 4])
    assert posed(Wide(), video, rows, None, ADDED, _measure)[1][NOT_SQUARE] == 2


@logic
def test_what_was_not_measured_is_counted_and_has_no_pose(video: dict[str, Any]) -> None:
    """A row of three frames is read in its first; one with no frame, and one with no box, are NaN."""
    boxes: list[list[float]] = [[1, 1, 4, 4], [1, 1, 4, 4], [NAN] * 4]
    rows = _rows(video, [(1, 4), (2.2, 2.6), (0, 1)], boxes)
    wire, counts = posed(StubFrames(), video, rows, None, ADDED, _measure)
    values = numpy.asarray(wire["values"], dtype=float)
    assert values[0, 5] == pytest.approx(StubFrames().pixels(video, numpy.array([1]))[0].mean())
    assert numpy.isnan(values[1:, 5:]).all()
    assert counts == {LONG_ROWS: 1, LEFT_OUT: 2, NO_FRAME: 1, NOT_SQUARE: 0}


@logic
def test_no_rows_give_no_rows(video: dict[str, Any]) -> None:
    """A finder that found nobody is no fault."""
    wire, _ = posed(StubFrames(), video, _rows(video, [], []), None, ADDED, _measure)
    found = from_wire_form(wire)
    assert isinstance(found, Intervals) and found.label.size == 0 and found.value_names[-2:] == tuple(ADDED)


@logic
@pytest.mark.parametrize(
    ("box", "unit", "columns", "said"),
    [
        ([1, 1, 4, 4], "1", ADDED, "a pose is read in pixels"),
        ([5000, 1, 4, 4], "px", ADDED, "lies outside the video's frames"),
        ([-4, 1, 4, 4], "px", ADDED, "lies outside the video's frames"),
        ([1, 1, 4, 4], "px", {"track": "1"}, r"have the columns \['track'\] already"),
    ],
)
def test_boxes_that_cannot_be_read_are_refused(
    video: dict[str, Any], box: list[float], unit: str, columns: dict[str, str], said: str
) -> None:
    """Not in pixels, outside the frame, or rows that a pose was added to before."""
    with pytest.raises(UnsupportedInput, match=said):
        posed(StubFrames(), video, _rows(video, [(0, 1)], [box], unit), None, columns, _measure)


@logic
def test_the_crop_holds_the_box_at_the_shape_of_the_network() -> None:
    """A wide and a tall box, twice as large as needed, around the same middle."""
    for box, width in (([10, 20, 60, 30], 120), ([10, 20, 30, 80], 120)):
        middle, found = crop_of(numpy.array(box, dtype=float), 2.0, 0.75)
        assert found == pytest.approx(width) and middle.tolist() == [10 + box[2] / 2, 20 + box[3] / 2]


@logic
def test_points_of_one_name_are_the_same_in_all_backends() -> None:
    """COCO's 17 are in all and the heels in two; a thumb of a hand's 21 is not `left_thumb`."""
    assert len(set(mediapipe.POINTS)) == 33 and len(set(rtmw.POINTS)) == 133
    assert list(rtmw.POINTS[:17]) == COCO == list(movenet.POINTS)
    assert set(mediapipe.POINTS) & set(rtmw.POINTS) == {*COCO, "left_heel", "right_heel"}


class _Leaning:
    """A network that sees a leaning person: the head up and to the right of the hips in the picture."""

    side = 256

    def __init__(self) -> None:
        self.crops: list[mediapipe.Crop] = []

    def look(self, pixels: numpy.ndarray, crop: mediapipe.Crop) -> mediapipe.Raw:
        self.crops.append(crop)
        picture = numpy.full((39, 2), 40.0)
        picture[mediapipe.MIDDLE], picture[mediapipe.EDGE] = [50, 60], [74, 28]
        shares = (picture - crop.middle) @ mediapipe.turning(crop.turn) / crop.side + 0.5
        points = numpy.column_stack([shares * self.side, numpy.zeros(39), numpy.full(39, 2.0), numpy.full(39, -2.0)])
        world = numpy.column_stack([numpy.tile([1.0, 0.0], (39, 1)) @ mediapipe.turning(crop.turn), numpy.full(39, 3)])
        return mediapipe.Raw(points, 0.75, numpy.full((64, 64, 39), -9.0), world)


@logic
def test_the_second_look_is_turned_with_the_body_and_its_answer_turned_back() -> None:
    """The square is around the body's circle, and the pose is in the picture, in pixels and in meters."""
    network, box = _Leaning(), numpy.array([30.0, 40, 40, 20])
    values = mediapipe.pose_in(network, numpy.zeros((99, 99, 3), numpy.uint8), box, {"box_scale": 1.5, "looks": 2})
    first, second = network.crops
    assert first.middle.tolist() == [50, 50] and (first.side, first.turn) == (60, 0)
    assert second.middle == pytest.approx([50, 60]) and second.side == pytest.approx(100)
    assert second.turn == pytest.approx(numpy.arctan2(24, 32))
    assert len(values) == len(mediapipe.COLUMNS) and values[0] == 0.75
    held = numpy.array(values[1:]).reshape(33, 7)
    numpy.testing.assert_allclose(held[:, :2], 40, atol=1e-9)
    numpy.testing.assert_allclose(held[:, 2:4], [[1 / (1 + numpy.exp(-2)), 1 / (1 + numpy.exp(2))]] * 33)
    numpy.testing.assert_allclose(held[:, 4:], [[1, 0, 3]] * 33, atol=1e-9)


@logic
def test_a_place_is_refined_only_where_the_map_is_sure() -> None:
    """The mean of the cells around it, weighted by the map, and unchanged below a peak of a half."""
    maps = numpy.full((64, 64, 2), -50.0)
    maps[20, 11:13, 0], maps[20, 11:13, 1] = 0.5, -0.5
    places = numpy.array([[10.2 / 64, 20.7 / 64]] * 2)
    numpy.testing.assert_allclose(mediapipe.refined(places, maps) * 64, [[11.5, 20], [10.2, 20.7]], atol=1e-6)


class _Corner:
    """A model whose points are a quarter down and halfway across the square around the box, and one past its edge."""

    def look(self, pixels: numpy.ndarray, corners: numpy.ndarray) -> numpy.ndarray:
        numpy.testing.assert_allclose(corners, [[2, 12], [98, 12], [2, 108]])
        return numpy.array([[0.25, 0.5, 0.7]] * 16 + [[1.25, -0.5, 0.1]])


@logic
def test_a_share_of_the_square_is_a_place_in_the_picture() -> None:
    """`movenet` gives how far down first; a place past the square is kept."""
    box = numpy.array([26.0, 20, 48, 80])
    values = movenet.pose_in(_Corner(), numpy.zeros((99, 99, 3), numpy.uint8), box, {"box_scale": 1.2})
    held = numpy.array(values).reshape(17, 3)
    numpy.testing.assert_allclose(held, [[50, 36, 0.7]] * 16 + [[-46, 132, 0.1]])


@logic
def test_the_model_of_a_call_that_names_none_is_movenet() -> None:
    """Google's file, pinned by its digest; its license is not refused."""
    entry = CATALOGUE.default("video.body_pose")
    assert entry.backends == ("movenet",) and license_class(entry.license, entry.unclear) is None
    assert entry.id == movenet_backend.MODEL_ID and entry.ref.source == "url" and len(entry.revision) == 64


class _Interpreter:
    """LiteRT's interpreter, holding what the network was given."""

    paths: list[str] = []
    given: list[numpy.ndarray] = []

    def __init__(self, model_path: str, num_threads: int | None) -> None:
        self.paths.append(model_path)

    def allocate_tensors(self) -> None:
        pass

    def get_input_details(self) -> list[dict[str, Any]]:
        return [{"index": 0, "dtype": numpy.uint8}]

    def get_output_details(self) -> list[dict[str, Any]]:
        return [{"index": 1, "dtype": numpy.float32}]

    def set_tensor(self, index: int, value: numpy.ndarray) -> None:
        self.given.append(value)

    def invoke(self) -> None:
        pass

    def get_tensor(self, index: int) -> numpy.ndarray:
        return numpy.full((1, 1, 17, 3), 0.5, numpy.float32)


@logic
def test_movenet_loads_the_kept_file_of_its_digest_and_gives_it_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The network takes the picture as 8-bit pixels; a file that is kept is not fetched again."""
    sha256 = hashlib.sha256(b"network").hexdigest()
    kept = tmp_path / "senselab" / f"{sha256}.tflite"
    kept.parent.mkdir()
    kept.write_bytes(b"network")
    monkeypatch.setattr(constants, "HF_HOME", str(tmp_path))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    library = types.ModuleType("ai_edge_litert.interpreter")
    library.Interpreter = _Interpreter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ai_edge_litert", types.ModuleType("ai_edge_litert"))
    cv2 = types.ModuleType("cv2")
    cv2.BORDER_CONSTANT = cv2.INTER_LINEAR = cv2.WARP_INVERSE_MAP = 0  # type: ignore[attr-defined]
    cv2.warpAffine = lambda pixels, matrix, size, **_: numpy.zeros((size[1], size[0], 3), numpy.uint8)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", library)
    model = {"source": "url", "id": movenet_backend.MODEL_ID, "identity": sha256}
    state = movenet.load({"model": model, "device": "cpu", "dtype": "float32"})
    corners = numpy.array([[0.0, 0.0], [9.0, 0.0], [0.0, 9.0]])
    found = state.model.look(numpy.zeros((9, 9, 3), numpy.uint8), corners)
    assert _Interpreter.paths == [str(kept)] and found.shape == (17, 3)
    assert _Interpreter.given[-1].shape == (1, 256, 256, 3) and _Interpreter.given[-1].dtype == numpy.uint8


@logic
@pytest.mark.parametrize(
    "init",
    [
        {"model": {"source": "hf", "id": "a/b", "identity": "a" * 40}, "dtype": "float32"},
        {"model": {"source": "url", "id": "https://x/w.tflite", "identity": "main"}, "dtype": "float32"},
        {"model": {"source": "url", "id": "https://x/w.tflite", "identity": "a" * 64}},
        {"model": {"source": "url", "id": "https://x/w.tflite", "identity": "a" * 64}, "stub": True},
        {"stub": True, "other": 1},
    ],
)
def test_movenet_takes_only_a_file_pinned_by_its_digest(init: dict[str, Any]) -> None:
    """Anything else is refused before it is fetched."""
    with pytest.raises(ValueError, match="movenet"):
        movenet.load(init)


class _Peaks:
    """A model whose every point is in one cell of each axis."""

    def look(self, pixels: numpy.ndarray, middle: numpy.ndarray, width: float) -> rtmw.Axes:
        assert middle.tolist() == [50, 60] and width == pytest.approx(72)
        across, down = numpy.zeros((133, 576)), numpy.zeros((133, 768))
        across[:, 288 + 8], down[:, 384 - 16] = 5.0, 3.0
        return rtmw.Axes(across, down)


@logic
def test_a_peak_of_the_axes_is_a_place_in_the_picture() -> None:
    """Two cells are a pixel of the model's picture, and the lower of the two peaks is the score."""
    box = numpy.array([26.0, 20, 48, 80])
    values = rtmw.pose_in(_Peaks(), numpy.zeros((99, 99, 3), numpy.uint8), box, {"box_scale": 1.2})
    held = numpy.array(values).reshape(133, 3)
    numpy.testing.assert_allclose(held, [[50 + 4 * 72 / 288, 60 - 8 * 72 / 288, 3]] * 133)


@logic
def test_the_model_gets_a_thread_for_each_cpu_the_process_may_use() -> None:
    """Not for each of the computer's, which are more in a job on a shared one; 0 leaves it to the library."""
    assert rtmw.threads(lambda _: {3, 4, 9}) == 3
    assert rtmw.threads(None) == 0


@logic
@pytest.mark.parametrize(
    ("worker", "settings"), [(mediapipe, packaged_mediapipe), (movenet, packaged_movenet), (rtmw, packaged_rtmw)]
)
def test_a_worker_answers_with_the_rows_and_a_note(video: dict[str, Any], worker: Any, settings: Any) -> None:  # noqa: ANN401
    """Each backend adds its own columns, with the packaged settings."""
    rows = _rows(video, [(0, 2)], [[1, 2, 5, 6]])
    params = {"box": "person_", "backend_params": {"settings": settings().model_dump(mode="json")}}
    state = worker.load({"stub": True})
    [result] = worker.handle(state, [{"id": "one", "inputs": {"video": video, "boxes": rows}}], params)
    found = from_wire_form(result["outputs"]["poses"])
    assert isinstance(found, Intervals) and found.values is not None
    assert found.value_names[5:] == tuple(worker.COLUMNS) and numpy.isfinite(found.values).all()
    [note] = result["notes"]
    assert note["counts"] == {LONG_ROWS: 1, LEFT_OUT: 1, NO_FRAME: 0, NOT_SQUARE: 0}


@logic
def test_rtmw_is_refused_until_its_terms_are_accepted(tmp_path: Path) -> None:
    """It was trained on labels for non-commercial use."""
    clip = synth_video(tmp_path / "one.avi", frames=2)
    rows = from_wire_form(_rows(dict(wire_form(clip)), [(0, 1)], [[1, 1, 4, 4]]))
    assert isinstance(rows, Intervals)
    with sl.use(config=sl.RunConfig()), pytest.raises(ApiError) as refused:
        sl.video.body_pose(clip, rows, model=f"{rtmw.MODEL_ID}@{'0' * 40}")
    assert refused.value.envelope.code == "license_refused"
    assert 'accept={"Tau-J/RTMPose"}' in str(refused.value).splitlines()[-1]


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if "body_pose" in name
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backends satisfy the generated contract."""
    case()


@logic
def test_the_default_keeps_its_license_and_is_described_by_a_reference_that_reads_back() -> None:
    """A model at a URL, as a call that names none pins it and as `describe` names it."""
    model, entry = pin_model("video.body_pose", None, CATALOGUE)
    assert model is not None and entry is not None
    assert (model.identity, model.license) == (entry.revision, entry.license)
    described = describe("video.body_pose")
    assert ModelRef.parse(described["default_model"]) == entry.ref
    allowed = described["call"]["model"]["allowed"]
    assert described["default_model"] in allowed and [ModelRef.parse(one).id for one in allowed][0] == entry.id
    assert [m["id"] for m in task_entry("video.body_pose")["models"] if m["default"]] == [entry.id]
