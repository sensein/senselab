"""`video.face_landmarks` and its backend `mediapipe`: the measures of a face, and a row per tile and analyzed frame."""

import importlib.metadata
import sys
import zipfile
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.multimodal.frames import StubFrames, timeline_of
from senselab.video.tasks.face_landmarks import mediapipe as worker
from senselab.video.tasks.face_landmarks import pose
from senselab.video.tasks.face_landmarks.api import FaceLandmarks
from senselab.video.tasks.face_landmarks.settings import packaged_settings
from senselab.video.tile_rows import BOX, rows_wire
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.envs import read_lock_inputs
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault
from senselab_worker.precision import PrecisionMismatch

import senselab

logic = pytest.mark.logic
TASK = "video.face_landmarks"
LOCK_RECORDS = packaged_lock_records("senselab")
SETTINGS = packaged_settings().model_dump(mode="json")
STEP = 1_000_000_000 // AVI_FPS
NAMES = list(worker.COLUMNS)
POSE = ("head_pitch", "head_yaw", "head_roll", "head_x", "head_y", "head_z")
FIT = worker.Fit(67.0, pose.stub_face())
PARAMS: dict[str, Any] = {"fps": str(AVI_FPS), "backend_params": {"settings": SETTINGS}}


def _points(iris: tuple[float, float] = (0.0, 0.0), gap: float = 0.0) -> numpy.ndarray:
    """A mesh whose eyes are 0.1 wide with the iris `iris` eye widths off center, and a mouth 0.2 wide open `gap`."""
    points = numpy.full((478, 3), 0.5)
    for eye, x in ((worker.EYES[0], 0.3), (worker.EYES[1], 0.6)):
        points[eye[1]], points[eye[2]] = (x, 0.4, 0), (x + 0.1, 0.4, 0)
        points[eye[0]] = (x + 0.05 + 0.1 * iris[0], 0.4 + 0.1 * iris[1], 0)
    top, bottom, left, right = worker.MOUTH
    points[left], points[right] = (0.4, 0.8, 0), (0.6, 0.8, 0)
    points[top], points[bottom] = (0.5, 0.8 - gap / 2, 0), (0.5, 0.8 + gap / 2, 0)
    return points


def _geometry() -> bytes:
    """A `GeometryPipelineMetadata` of a canonical face with every point at 0 and weight on the first."""

    def field(number: int, payload: bytes) -> bytes:
        size, length = len(payload), bytearray()
        while size > 127:
            length.append(size & 127 | 128)
            size >>= 7
        return bytes([number << 3 | 2, *length, size]) + payload

    mesh = field(3, numpy.zeros((pose.POINTS, 5), dtype="<f4").tobytes())
    return field(1, mesh) + field(2, bytes([2 << 3 | 5]) + numpy.float32(1).tobytes())


@logic
def test_the_head_is_fitted_to_the_mesh_in_the_tile_with_the_settings_field_of_view() -> None:
    """The canonical face drawn facing the camera, 50 cm ahead, has no angles there and is found at its place.

    The mesh is in shares of a tile of 640 by 360, so the fit must read it in the tile's pixels.
    """
    face, size = FIT.face, numpy.array([640.0, 360.0])
    origin = (0, 0, -50) - face.weights @ face.points / face.weights.sum()
    ahead = face.points + origin
    focal = max(size) / 2 / numpy.tan(numpy.radians(FIT.long_side_fov_deg) / 2)
    mesh = numpy.zeros((478, 3))
    mesh[: len(ahead), :2] = (ahead[:, :2] / -ahead[:, 2:] * focal * (1, -1) + size / 2) / size
    seen = worker.Face(mesh, dict.fromkeys(worker.BLENDSHAPES, 0.5))
    [row] = worker.rows_of([seen], 1, 0.0, (100, 50, 640, 360), FIT)
    found = dict(zip(NAMES, row, strict=True))
    assert [found[n] for n in POSE] == pytest.approx([0, 0, 0, *origin], abs=0.05)


@logic
def test_a_mesh_that_fits_no_head_has_no_pose() -> None:
    """The angles and the position are missing, never 0; the other measures are there."""
    face = worker.Face(numpy.full((478, 3), 0.5), dict.fromkeys(worker.BLENDSHAPES, 0.5))
    [row] = worker.rows_of([face], 1, 0.0, (0, 0, 64, 64), FIT)
    found = dict(zip(NAMES, row, strict=True))
    assert numpy.isnan([found[n] for n in POSE]).all() and found["face_present"] == 1 and found["face_width"] == 0


@logic
def test_the_field_of_view_is_a_setting_of_67_degrees_along_the_longer_side() -> None:
    """The setting stands in the backend's params, so a result records it; another value changes the pose."""
    assert SETTINGS["long_side_fov_deg"] == 67
    item = _item("a", [("T0", (0, STEP), (0, 0, 16, 16))])
    wide = {"backend_params": {"settings": SETTINGS | {"long_side_fov_deg": 90.0}}}
    narrow, broad = (_faces(_run([item], None, **more)[0]) for more in ({}, wide))
    assert _column(narrow, "head_z") != _column(broad, "head_z")


@logic
def test_the_iris_offset_is_in_eye_widths_along_and_across_the_eye() -> None:
    """Both eyes count; an eye of no width gives no offset."""
    assert worker.eye_offset(_points(iris=(0.2, -0.1))) == pytest.approx((0.2, -0.1))
    assert numpy.isnan(worker.eye_offset(numpy.full((478, 3), 0.5))).all()


@logic
@pytest.mark.parametrize("turn", [20.0, 85.0, 180.0, -45.0])
def test_the_iris_offset_turns_with_the_eyes(turn: float) -> None:
    """A tilted head with the same eyes has the same offset, along and across the line between the corners."""
    a = numpy.radians(turn)
    mesh = _points(iris=(0.2, -0.1)) * 200
    mesh[:, :2] = mesh[:, :2] @ numpy.array([[numpy.cos(a), numpy.sin(a)], [-numpy.sin(a), numpy.cos(a)]])
    assert worker.eye_offset(mesh) == pytest.approx((0.2, -0.1))


@logic
def test_the_offsets_of_the_eyes_are_summed_over_their_widths() -> None:
    """An eye seen nearly edge on counts by its width, not as much as the other: no ratio of its own."""
    mesh = _points(iris=(0.2, -0.1)) * 100
    iris, left, right = worker.EYES[1]
    mesh[right] = mesh[left] + (0.001, 0, 0)
    mesh[iris] = mesh[left] + (3.0, 0, 0)
    across, down = worker.eye_offset(mesh)
    assert across == pytest.approx((2.0 + 2.9995) / 10.001) and down == pytest.approx(-1.0 / 10.001)


@logic
def test_the_mouth_aspect_is_its_opening_over_its_width() -> None:
    """A mouth open a quarter of its width; a mouth of no width has no aspect."""
    assert worker.mouth_aspect(_points(gap=0.05)) == pytest.approx(0.25)
    assert numpy.isnan(worker.mouth_aspect(numpy.full((478, 3), 0.5)))


@logic
@pytest.mark.parametrize("tile", [(640, 360), (480, 480), (360, 640)])
def test_a_face_has_the_same_measures_in_a_tile_of_any_shape(tile: tuple[int, int]) -> None:
    """The eye offset and the mouth's opening are ratios of pixels, so they do not depend on the tile's sides."""
    pixels = _points(iris=(0.2, -0.075), gap=0.05) * 200
    shares = pixels / [*tile, 1]
    face = worker.Face(shares, dict.fromkeys(worker.BLENDSHAPES, 0.5))
    [row] = worker.rows_of([face], 1, 0.0, (0, 0, *tile), FIT)
    found = dict(zip(NAMES, row, strict=True))
    assert [found[n] for n in ("eye_horizontal", "eye_vertical", "mouth_aspect")] == pytest.approx([0.2, -0.075, 0.25])
    assert found["face_width"] == pytest.approx(float(numpy.ptp(pixels[:, 0])))


class _Tracker:
    """A tracker that finds the faces of a script, one entry per frame, and records its timestamps."""

    made: list["_Tracker"] = []

    def __init__(self, faces: list[int], counted: list[int]) -> None:
        self.faces, self.counted, self.closed = list(faces), list(counted), False
        self.times: list[int] = []
        _Tracker.made.append(self)

    def detect(self, pixels: numpy.ndarray, time_ms: int) -> list[worker.Face]:
        self.times.append(time_ms)
        scores = dict.fromkeys(worker.BLENDSHAPES, 0.25)
        sizes = [0.5 + 0.5 * i for i in range(self.faces.pop(0))]
        return [worker.Face(_points() * size, scores) for size in sizes]

    def count(self, pixels: numpy.ndarray) -> int:
        return self.counted.pop(0)

    def close(self) -> None:
        self.closed = True


class _Model:
    """Trackers of a script: the faces measured in each frame, and the ones counted, as many unless given."""

    face = FIT.face

    def __init__(self, faces: list[int], counted: list[int] | None = None) -> None:
        self.faces, self.counted = faces, faces if counted is None else counted
        self.most: list[int] = []

    def tracker(self, settings: Any) -> _Tracker:  # noqa: ANN401
        self.most.append(settings["num_faces"])
        return _Tracker(self.faces, self.counted)


def _item(name: str, rows: Sequence[tuple[str, tuple[int, int], tuple[int, ...]]], frames: int = 4) -> dict[str, Any]:
    video = wire_form(synth_video(scratch_directory() / f"lm-{name}-{frames}.avi", frames=frames, seed=2))
    clock = video["anchor"]["clock_id"]
    tiles = rows_wire(
        [r[0] for r in rows], [r[1] for r in rows], dict.fromkeys(BOX, "px"), [r[2] for r in rows], clock, STEP
    )
    return {"id": name, "inputs": {"video": video, "tiles": tiles}}


def _run(items: list[dict[str, Any]], model: Any = None, **more: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    state = worker.load({"stub": True, "device": "cpu"}) if model is None else worker.State(model, StubFrames())
    return worker.handle(state, items, {**PARAMS, **more})


def _faces(result: dict[str, Any]) -> Intervals:
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["faces"])
    assert isinstance(out, Intervals) and out.values is not None
    return out


def _column(out: Intervals, name: str) -> list[float]:
    assert out.values is not None
    return out.values[:, out.value_names.index(name)].tolist()  # type: ignore[no-any-return]


@logic
def test_a_frame_with_no_face_is_a_row_and_a_frame_not_analyzed_is_none() -> None:
    """A row with `face_present` 0 has its counts and motion, every measure missing; an unread frame has no row."""
    out = _faces(_run([_item("a", [("T0", (0, 3 * STEP), (0, 0, 16, 16))])], _Model([1, 0, 2]))[0])
    assert (out.start_ns // STEP).tolist() == [0, 1, 2, 2] and out.label.tolist() == ["T0"] * 4
    assert _column(out, "face_present") == [1, 0, 1, 1] and _column(out, "n_faces") == [1, 0, 2, 2]
    assert out.values is not None
    measures = out.values[:, NAMES.index("motion_energy") + 1 :]
    assert numpy.isnan(measures[1]).all() and numpy.isfinite(measures[[0, 2, 3]]).all()
    motion = _column(out, "motion_energy")
    assert numpy.isnan(motion[0]) and 0 < motion[1] <= 1


@logic
def test_a_face_counted_but_not_measured_shows_in_its_row() -> None:
    """The count is the detector's, and never below the faces measured; a face with no measures is not present."""
    item = _item("a", [("T0", (0, 4 * STEP), (0, 0, 16, 16))])
    out = _faces(_run([item], _Model([1, 0, 1, 0], [2, 1, 0, 0]))[0])
    assert _column(out, "n_faces") == [2, 1, 1, 0] and _column(out, "face_present") == [1, 0, 1, 0]
    assert numpy.isnan(_column(out, "head_yaw")).tolist() == [False, True, False, True]


@logic
def test_every_face_is_a_row_in_the_models_order() -> None:
    """Each has the tile's count and motion; nothing is left out, so nothing is noted."""
    [result] = _run([_item("a", [("T0", (0, 2 * STEP), (0, 0, 16, 16))])], _Model([3, 1]))
    out = _faces(result)
    one = float(numpy.ptp(_points()[:, 0])) * 16
    assert worker.OVER not in result["notes"][0]["counts"] and _column(out, "n_faces") == [3, 3, 3, 1]
    assert _column(out, "face_width") == pytest.approx([one * s for s in (0.5, 1.0, 1.5, 0.5)])
    assert numpy.isnan(_column(out, "motion_energy")).tolist() == [True, True, True, False]


@logic
def test_a_limit_is_the_models_and_the_frames_over_it_are_noted() -> None:
    """A frame with more faces than the limit counts, with none measured too; without a limit it is not in the note."""
    rows = [(tile, (0, 4 * STEP), (0, 0, 16, 16)) for tile in ("T0", "T1")]
    item, limited = _item("a", rows), {"backend_params": {"settings": SETTINGS | {"num_faces": 2}}}
    found, counted = [2, 0, 2, 1], [3, 4, 2, 3]
    model = _Model(found, counted)
    [over] = _run([item], model, **limited)
    [note] = over["notes"]
    assert note["backend"] == "mediapipe" and note["counts"]["frames_over_num_faces"] == 3
    assert model.most == [2, 2] and SETTINGS["num_faces"] is None
    for result in _run([item], _Model([2, 1, 0, 1], [2, 2, 1, 1]), **limited) + _run([item], _Model(found, counted)):
        assert worker.OVER not in result["notes"][0]["counts"]


@logic
def test_motion_is_read_at_the_same_width_whatever_the_tile() -> None:
    """A tile is thinned to about `motion_width` pixels across by whole strides, and never below its own pixels."""
    assert worker.thinned(numpy.zeros((90, 320, 3), numpy.uint8), 160).shape == (45, 160)
    assert worker.thinned(numpy.full((9, 16, 3), 255, numpy.uint8), 160).tolist() == numpy.ones((9, 16)).tolist()


@logic
def test_a_face_box_is_at_its_place_in_the_video() -> None:
    """The box bounds the mesh, in the video's pixels, whatever the tile's place."""
    out = _faces(_run([_item("a", [("T0", (0, STEP), (8, 4, 8, 12))])], _Model([1]))[0])
    points = _points()[:, :2] * 0.5 * (8, 12) + (8, 4)
    low, high = points.min(axis=0), points.max(axis=0)
    assert [_column(out, n)[0] for n in ("face_x", "face_y", "face_width", "face_height")] == pytest.approx(
        [*low, *(high - low)]
    )


@logic
def test_each_place_of_a_tile_has_its_own_tracker_closed_at_the_end() -> None:
    """A person who moves to another box is tracked afresh; timestamps ascend; every tracker is closed."""
    _Tracker.made.clear()
    rows = [("P0", (0, 2 * STEP), (0, 0, 8, 8)), ("P0", (2 * STEP, 4 * STEP), (8, 8, 8, 8))]
    _faces(_run([_item("a", rows)], _Model([1, 1]))[0])
    assert [t.times for t in _Tracker.made] == [[0, 40], [80, 120]] and all(t.closed for t in _Tracker.made)


class _Counting:
    """A model that counts its trackers which are open."""

    face = FIT.face

    def __init__(self) -> None:
        self.open = self.most = self.made = 0

    def tracker(self, _: Any) -> "_Counting":  # noqa: ANN401
        self.made += 1
        self.open += 1
        self.most = max(self.most, self.open)
        return self

    def detect(self, pixels: numpy.ndarray, time_ms: int) -> list[worker.Face]:  # noqa: ARG002
        return []

    def count(self, pixels: numpy.ndarray) -> int:  # noqa: ARG002
        return 0

    def close(self) -> None:
        self.open -= 1


@logic
def test_a_tracker_is_held_only_while_its_place_may_be_seen_again() -> None:
    """Of 250 boxes of one frame each, one tracker is open at a time; a place that returns keeps its own."""
    moving = [("P0", (i * STEP, (i + 1) * STEP), (i % 5, i // 5 % 5, 1 + i // 25, 8)) for i in range(250)]
    model = _Counting()
    _faces(_run([_item("many", moving, frames=250)], model)[0])
    assert (model.made, model.most, model.open) == (250, 1, 0)
    here, there = (0, 0, 8, 8), (8, 8, 8, 8)
    model = _Counting()
    rows = [("P0", (i * STEP, (i + 1) * STEP), box) for i, box in enumerate((here, there, here))]
    _faces(_run([_item("a", rows)], model)[0])
    assert (model.made, model.most, model.open) == (2, 2, 0)


@logic
def test_motion_is_not_read_across_an_absence() -> None:
    """A tile back at an old place has no motion in its first frame there; one whose next row starts there has."""
    here, there = (0, 0, 8, 8), (8, 8, 8, 8)
    rows = [("T0", (0, 2 * STEP), here), ("T0", (2 * STEP, 3 * STEP), there), ("T0", (3 * STEP, 5 * STEP), here)]
    motion = _column(_faces(_run([_item("a", rows, frames=5)], _Model([0] * 5))[0]), "motion_energy")
    assert numpy.isnan(motion).tolist() == [True, False, True, True, False]
    split = STEP + STEP // 2
    joined = [("T0", (0, split), here), ("T0", (split, 3 * STEP), here)]
    motion = _column(_faces(_run([_item("a", joined)], _Model([0] * 3))[0]), "motion_energy")
    assert numpy.isnan(motion).tolist() == [True, False, False]


@logic
def test_two_frames_within_a_millisecond_have_two_times() -> None:
    """A tracker's clock is in whole milliseconds and always goes on."""

    class Fast(StubFrames):
        def timeline(self, video: Any) -> Any:  # noqa: ANN401, ARG002
            return timeline_of([0, 300_000, 600_000, 5_000_000], None)

    _Tracker.made.clear()
    item = _item("a", [("T0", (0, STEP), (0, 0, 16, 16))])
    [result] = worker.handle(worker.State(_Model([1] * 4), Fast()), [item], {**PARAMS, "fps": "10000"})
    assert "outputs" in result and [t.times for t in _Tracker.made] == [[0, 1, 2, 5]]


@logic
def test_a_failed_item_closes_its_trackers_and_faults_alone() -> None:
    """A tracker that runs out of script faults its item; the next item is analyzed."""
    _Tracker.made.clear()
    tile = [("T0", (0, 2 * STEP), (0, 0, 16, 16))]
    results = _run([_item("a", tile), _item("b", [("T0", (0, STEP), (0, 0, 16, 16))])], _Model([1]))
    assert "error" in results[0] and "outputs" in results[1] and all(t.closed for t in _Tracker.made)


@logic
def test_an_injected_fault_and_a_missing_blendshape_are_typed() -> None:
    """The stub honors an injected failure; a model with other blendshapes than the columns is refused."""
    [result] = _run([_item("a", [])], None, **{FAULT_KEY: {"fail_items": ["a"]}})
    assert isinstance(result["error"], ContentFault)
    with pytest.raises(ValueError, match="blendshapes"):
        worker.rows_of([worker.Face(_points(), {"jawOpen": 1.0})], 1, 0.0, (0, 0, 8, 8), FIT)


@logic
def test_without_tiles_the_whole_frame_is_one_tile() -> None:
    """Left out, `tiles` is the whole frame from the start to past the last frame, as a row without columns gives it."""
    item = _item("a", [])
    whole = rows_wire(
        ["T0"], [(0, 1 << 62)], {}, numpy.zeros((1, 0)), item["inputs"]["video"]["anchor"]["clock_id"], STEP
    )
    given, left_out = (
        _faces(_run([{"id": "a", "inputs": {**item["inputs"], "tiles": tiles}}])[0]) for tiles in (whole, None)
    )
    assert left_out.label.size and set(left_out.label.tolist()) == {"T0"}
    assert wire_form(left_out).keys() == wire_form(given).keys() and left_out == given


@logic
def test_no_tile_gives_no_row() -> None:
    """An empty `tiles` is an empty result with every column."""
    out = _faces(_run([_item("a", [])])[0])
    assert out.label.size == 0 and out.value_names == tuple(NAMES)


@logic
def test_with_no_rate_it_is_the_settings_one() -> None:
    """A second at 25 frames has eight at the settings' 8 a second, as when 8 is asked for."""
    item = _item("a", [("T0", (0, 25 * STEP), (0, 0, 16, 16))], frames=25)
    given, asked = (_faces(_run([item], fps=fps)[0]) for fps in (None, "8"))
    assert given.label.size == 8 == SETTINGS["max_fps"] and numpy.array_equal(given.start_ns, asked.start_ns)


@logic
def test_the_task_states_the_rate_used_when_none_is_given() -> None:
    """The description names the settings' rate."""
    assert f"{SETTINGS['max_fps']:g} frames a second when none is given" in " ".join(str(FaceLandmarks.__doc__).split())


@logic
def test_the_task_the_backend_and_the_model_are_declared() -> None:
    """`mediapipe` runs the pinned Face Landmarker on the CPU; its catalogue entry is pinned and licensed."""
    spec = REGISTRY.spec(TASK)
    assert dict(spec.inputs) == {"video": "Video", "tiles": "Intervals"} and spec.optional == ("tiles",)
    [backend] = REGISTRY.backends(TASK)
    assert (backend.name, backend.env.name, backend.devices) == ("mediapipe", "mediapipe-face", ("cpu",))
    entry = CATALOGUE.default(TASK)
    assert backend.models == (entry.id,) and len(entry.revision) == 40
    assert entry.license.expression == "Apache-2.0" and not entry.license.gated
    assert len(worker.BLENDSHAPES) == 52 and len(set(NAMES)) == len(NAMES)


@logic
@pytest.mark.parametrize("installed", ["1.1.1", "0.10.35", None])
def test_a_release_that_may_report_use_is_refused(installed: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Any release but the pinned one, or none where it has no wheel, stops the worker before a model is fetched."""

    def version(name: str) -> str:
        if installed is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed

    monkeypatch.setattr(importlib.metadata, "version", version)
    model = {"source": "hf", "id": worker.MODEL_ID, "identity": "0" * 40}
    with pytest.raises(RuntimeError, match=r"0\.10\.33.*usage figures to Google.*Linux on aarch64"):
        worker.load({"model": model, "device": "cpu", "dtype": "float32"})


@logic
def test_a_bundle_that_computes_in_another_dtype_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The inputs and outputs of every network in the bundle are read, and the one in another dtype is named."""

    def network(held: bytes, _: int) -> Any:  # noqa: ANN401 - the parts of a TFLite model that are read
        graph = SimpleNamespace(
            InputsAsNumpy=lambda: [0],
            OutputsAsNumpy=lambda: [1],
            Tensors=lambda at: SimpleNamespace(Type=lambda: held[at]),
        )
        return SimpleNamespace(Subgraphs=lambda _: graph)

    kinds = SimpleNamespace(FLOAT32=0, FLOAT16=1)
    schema = SimpleNamespace(TensorType=kinds, Model=SimpleNamespace(GetRootAs=network))
    bundle = tmp_path / worker.MODEL_FILE
    hub = SimpleNamespace(hf_hub_download=lambda *_, **__: str(bundle))
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.metadata", SimpleNamespace(schema_py_generated=schema))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(importlib.metadata, "version", lambda _: worker.RELEASE)
    init = {"model": {"source": "hf", "id": worker.MODEL_ID, "identity": "0" * 40}, "device": "cpu", "dtype": "float32"}
    for last in (0, 1):
        with zipfile.ZipFile(bundle, "w") as held:
            held.writestr("a.tflite", bytes([0, 0]))
            held.writestr("b.tflite", bytes([0, last]))
            held.writestr(pose.GEOMETRY_FILE, _geometry())
        with pytest.raises(PrecisionMismatch, match="float16, float32") if last else nullcontext():
            worker.load(init)


@pytest.mark.contract
def test_the_env_locks_the_release_the_worker_asks_for() -> None:
    """The env's inputs and its lock name `RELEASE` exactly, and nothing for Linux on aarch64."""
    locks = Path(senselab.__file__).parent / "data" / "env_locks"
    asked = [r for r in read_lock_inputs(locks / "inputs.yaml")["mediapipe-face"].requirements if "mediapipe" in r]
    assert asked == [f"mediapipe=={worker.RELEASE} ; sys_platform != 'linux' or platform_machine != 'aarch64'"]
    pins = [line for line in (locks / "mediapipe-face.txt").read_text().splitlines() if line.startswith("mediapipe")]
    assert len(pins) == 1 and pins[0].startswith(f"mediapipe=={worker.RELEASE} ;") and "aarch64" in pins[0]


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith((TASK, "mediapipe"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()
