"""`video.facial_affect` and its backend `pyfeat`: the expression of each face in each tile, frame by frame."""

import importlib.util
import sys
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy
import pandas
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.multimodal.frames import StubFrames
from senselab.video.tasks.facial_affect import pyfeat as worker
from senselab.video.tasks.facial_affect.api import FacialAffect
from senselab.video.tasks.facial_affect.settings import packaged_settings
from senselab.video.tile_frames import Sample
from senselab.video.tile_rows import BOX, Placement, rows_wire
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.hardware import GpuInfo, HardwareInfo
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile, resource_class
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault

logic = pytest.mark.logic
TASK = "video.facial_affect"
SETTINGS = packaged_settings().model_dump(mode="json")
STEP = 1_000_000_000 // AVI_FPS
NAMES = list(worker.COLUMNS)


def _face(width: float, height: float, value: float = 0.5) -> list[float]:
    """A face as the detector gives it: its box at (4, 2), a score of 0.9 and `value` in every other column."""
    row = dict.fromkeys(worker.DETECTED, value) | {"FaceRectX": 4.0, "FaceRectY": 2.0, "FaceScore": 0.9}
    row |= {"FaceRectWidth": width, "FaceRectHeight": height}
    return [row[n] for n in worker.DETECTED]


def _table(*faces: list[float]) -> numpy.ndarray:
    return numpy.array(faces, dtype=float).reshape(-1, len(worker.DETECTED))


@logic
def test_a_face_is_given_in_degrees_and_pixels_of_the_video() -> None:
    """Its angles are degrees and its box is at its place in the video."""
    [values] = worker.rows_of(_table(_face(8, 4, 0.5)), (8, 16), (100, 60, 32, 24))
    row = dict(zip(NAMES, values, strict=True))
    assert (row["face_present"], row["n_faces"], row["face_score"]) == (1, 1, 0.9)
    assert [row[n] for n in ("face_x", "face_y", "face_width", "face_height")] == [108, 66, 16, 12]
    for name in ("head_pitch", "head_yaw", "head_roll", "gaze_pitch", "gaze_yaw"):
        assert row[name] == pytest.approx(numpy.degrees(0.5)) and worker.COLUMNS[name] == "deg"
    assert row["happy"] == row["valence"] == row["AU12"] == 0.5


@logic
def test_each_column_holds_the_measure_it_names() -> None:
    """A table with another value in every column of py-feat gives each to the column of its name, and no other."""
    named = {
        "Pitch": "head_pitch", "Yaw": "head_yaw", "Roll": "head_roll", "gaze_pitch": "gaze_pitch",
        "gaze_yaw": "gaze_yaw", "FaceScore": "face_score", "Neutral": "neutral", "Happy": "happy", "Sad": "sad",
        "Surprise": "surprise", "Fear": "fear", "Disgust": "disgust", "Anger": "anger",
    }  # fmt: skip
    given = {n: 0.01 * k for k, n in enumerate(worker.DETECTED, 1)}
    [values] = worker.rows_of(_table(list(given.values())), (1, 1), (0, 0, 1, 1))
    row = dict(zip(NAMES, values, strict=True))
    for name, value in given.items():
        if name.startswith("FaceRect"):
            continue
        column = named.get(name, name)
        assert row[column] == pytest.approx(numpy.degrees(value) if worker.COLUMNS[column] == "deg" else value), name


@logic
def test_no_face_is_a_row_of_missing_measures() -> None:
    """The counts are 0, and every measure is missing; the detector's placeholder for no face is no face."""
    placeholder = _table([numpy.nan] * len(worker.DETECTED))
    for found in (_table(), placeholder):
        [row] = worker.rows_of(found, (8, 16), (0, 0, 16, 8))
        assert row[:2] == [0, 0] and numpy.isnan(row[2:]).all() and len(row) == len(NAMES)


@logic
def test_every_face_is_a_row_in_the_detectors_order() -> None:
    """Three faces are three rows, whatever their sizes."""
    faces = _table(_face(2, 2, 0.1), _face(8, 4, 0.5), _face(4, 1, 0.3))
    rows = [dict(zip(NAMES, r, strict=True)) for r in worker.rows_of(faces, (8, 16), (0, 0, 16, 8))]
    assert [(r["n_faces"], r["AU12"]) for r in rows] == [(3, 0.1), (3, 0.5), (3, 0.3)]


class _Model:
    """A detector that finds a face in the crops not listed as empty, two in `pairs`, and records its batches."""

    def __init__(self, empty: Sequence[int] = (), pairs: Sequence[int] = ()) -> None:
        self.empty, self.pairs, self.batches = set(empty), set(pairs), []
        self.seen = 0

    batches: list[int]

    def detect(self, crops: list[numpy.ndarray], settings: Any) -> list[numpy.ndarray]:  # noqa: ANN401
        assert settings["face_detection_threshold"] == SETTINGS["face_detection_threshold"]
        self.batches.append(len(crops))
        first, self.seen = self.seen, self.seen + len(crops)
        two = (_face(2, 2), _face(4, 4))
        return [
            _table() if i in self.empty else _table(*(two if i in self.pairs else two[1:]))
            for i in range(first, self.seen)
        ]


def _item(name: str, rows: Sequence[tuple[str, tuple[int, int], tuple[int, ...]]], frames: int = 6) -> dict[str, Any]:
    video = wire_form(synth_video(scratch_directory() / f"fa-{name}-{frames}.avi", frames=frames, seed=2))
    clock = video["anchor"]["clock_id"]
    tiles = rows_wire(
        [r[0] for r in rows], [r[1] for r in rows], dict.fromkeys(BOX, "px"), [r[2] for r in rows], clock, STEP
    )
    return {"id": name, "inputs": {"video": video, "tiles": tiles}}


def _run(items: list[dict[str, Any]], model: Any = None, batch: int = 16, **more: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    state = worker.load({"stub": True, "device": "cpu"}) if model is None else worker.State(model, StubFrames())
    params = {"fps": str(AVI_FPS), "backend_params": {"settings": SETTINGS | {"batch_size": batch}}}
    return worker.handle(state, items, params | more)


def _affect(result: dict[str, Any]) -> Intervals:
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["affect"])
    assert isinstance(out, Intervals) and out.values is not None and list(out.value_names) == NAMES
    return out


@logic
def test_batches_run_across_frames_and_tiles_and_rows_keep_their_order() -> None:
    """Six crops of two tiles in batches of four: four, then the rest; the crop with no face is the row of its own."""
    tiles = [("T0", (0, 3 * STEP), (0, 0, 8, 16)), ("T1", (0, 3 * STEP), (8, 0, 8, 16))]
    model = _Model(empty=[3])
    out = _affect(_run([_item("a", tiles)], model, batch=4)[0])
    assert model.batches == [4, 2] and out.values is not None
    assert list(zip(out.label.tolist(), (out.start_ns // STEP).tolist(), strict=True)) == [
        (t, i) for i in range(3) for t in ("T0", "T1")
    ]
    assert out.values[:, 0].tolist() == [1, 1, 1, 0, 1, 1]


class _Shapes(_Model):
    """A detector that records the shapes of the crops of each batch, and gives as a face's width that of its crop."""

    def __init__(self) -> None:
        super().__init__()
        self.shapes: list[list[tuple[int, int]]] = []

    def detect(self, crops: list[numpy.ndarray], settings: Any) -> list[numpy.ndarray]:  # noqa: ANN401, ARG002
        self.shapes.append([(c.shape[1], c.shape[0]) for c in crops])
        return [_table(_face(c.shape[1] / 2, 2, c.shape[0] / 100)) for c in crops]


@logic
def test_a_batch_has_crops_of_one_size_and_the_rows_keep_their_order() -> None:
    """A small tile beside a large one is given to the model as it is when alone, with nothing drawn beside it."""
    large, small = ("T0", (0, 4 * STEP), (0, 0, 16, 16)), ("T1", (0, 4 * STEP), (0, 0, 8, 4))
    model = _Shapes()
    both = _affect(_run([_item("a", [large, small])], model, batch=3)[0])
    assert model.shapes == [[(16, 16)] * 3, [(8, 4)] * 2, [(8, 4)] * 2, [(16, 16)]]
    assert list(zip((both.start_ns // STEP).tolist(), both.label.tolist(), strict=True)) == [
        (i, t) for i in range(4) for t in ("T0", "T1")
    ]
    for tile in (large, small):
        alone = _affect(_run([_item("a", [tile])], _Shapes(), batch=3)[0])
        assert both.values is not None and alone.values is not None
        numpy.testing.assert_array_equal(both.values[both.label == tile[0]], alone.values)


@logic
def test_a_batch_has_no_more_pixels_than_the_settings_allow() -> None:
    """Crops of 256 pixels in batches of at most 600 are taken by two; one larger than that is a batch alone."""
    item = _item("a", [("T0", (0, 5 * STEP), (0, 0, 16, 16))])
    for pixels, sizes in ((600, [2, 2, 1]), (512, [2, 2, 1]), (511, [1] * 5), (10, [1] * 5), (10**6, [4, 1])):
        model = _Model()
        settings = SETTINGS | {"batch_size": 4, "batch_pixels": pixels}
        _affect(_run([item], model, backend_params={"settings": settings})[0])
        assert model.batches == sizes, pixels


@logic
def test_the_packaged_batch_holds_the_measured_shape_and_fewer_upright_frames() -> None:
    """The memory was measured on 16 crops of 480 x 270: an upright phone video has no more pixels in a batch."""
    assert SETTINGS["batch_size"] * 480 * 270 == SETTINGS["batch_pixels"]
    assert [worker.batch_of((h, 480), SETTINGS) for h in (270, 360, 853)] == [16, 12, 5]


@logic
def test_few_crops_are_held_when_each_has_a_size_of_its_own() -> None:
    """A box that grows with each frame: no size fills a batch, and the crops held stay few."""
    rows = [("P0", (i * STEP, (i + 1) * STEP), (0, 0, 16, 4 + i)) for i in range(12)]
    model = _Shapes()
    out = _affect(_run([_item("grow", rows, frames=12)], model, batch=4)[0])
    held: list[int] = []
    place = Placement("P0", 0, STEP, None, None)
    batches = worker._Batches(model, SETTINGS | {"batch_size": 4})
    for i in range(12):
        batches.visit(Sample(place, 0, STEP, i, True, (0, 0, 16, 4 + i)), numpy.zeros((4 + i, 16, 3), numpy.uint8))
        held.append(batches.held())
    assert max(held) <= 4 and (out.start_ns // STEP).tolist() == list(range(12))


@logic
def test_a_frame_has_a_row_for_each_face_of_each_tile() -> None:
    """The rows keep the order of the frames and the tiles, also across batches."""
    item = _item("a", [(t, (0, 3 * STEP), (0, 0, 8, 16)) for t in ("T0", "T1")])
    [result] = _run([item], _Model(pairs=[2, 3, 4]), batch=4)
    out = _affect(result)
    assert result["notes"][0]["counts"]["covered_ns"] == 3 * STEP and out.values is not None
    assert out.label.tolist() == ["T0", "T1", "T0", "T0", "T1", "T1", "T0", "T0", "T1"]
    assert (out.start_ns // STEP).tolist() == [0, 0, 1, 1, 1, 1, 2, 2, 2]
    assert out.values[:, NAMES.index("n_faces")].tolist() == [1, 1, 2, 2, 2, 2, 2, 2, 1]


@logic
def test_items_are_never_batched_together_and_an_injected_fault_is_its_items_alone() -> None:
    """Two items of two crops are two batches; the item made to fail leaves the other as it was."""
    items = [_item(n, [("T0", (0, 2 * STEP), (0, 0, 16, 16))]) for n in ("a", "b")]
    model = _Model()
    _run(items, model)
    assert model.batches == [2, 2]
    fault: dict[str, Any] = {FAULT_KEY: {"fail_items": ["a"]}}
    results = _run(items, None, **fault)
    assert isinstance(results[0]["error"], ContentFault) and _affect(results[1]).label.size == 2


@logic
def test_without_tiles_the_whole_frame_is_one_tile() -> None:
    """Left out, `tiles` is the whole frame from the start to past the last frame, as a row without columns gives it."""
    item = _item("a", [])
    whole = rows_wire(
        ["T0"], [(0, 1 << 62)], {}, numpy.zeros((1, 0)), item["inputs"]["video"]["anchor"]["clock_id"], STEP
    )
    given, left_out = (
        _affect(_run([{"id": "a", "inputs": {**item["inputs"], "tiles": tiles}}])[0]) for tiles in (whole, None)
    )
    assert left_out.label.size and set(left_out.label.tolist()) == {"T0"}
    assert wire_form(left_out).keys() == wire_form(given).keys() and left_out == given


@logic
def test_no_tile_and_no_rate() -> None:
    """An empty `tiles` runs no model and has every column; with no rate it is at most 2 of 25 a second, every 13th."""
    model = _Model()
    assert _affect(_run([_item("a", [])], model)[0]).label.size == 0 and model.batches == []
    item = _item("b", [("T0", (0, 25 * STEP), (0, 0, 16, 16))], frames=25)
    assert _affect(_run([item], fps=None)[0]).label.size == SETTINGS["max_fps"] == 2


class _Finder:
    """py-feat's detection in one crop: its own `detection_threshold` first, then the one given; faces of set scores."""

    detection_threshold = 0.5
    nms_threshold = 0.4
    scores = (0.2, 0.4, 0.7)

    def __init__(self) -> None:
        self.face_detector = self

    def detect_faces(self, _: Any, face_detection_threshold: float) -> list[dict[str, numpy.ndarray]]:  # noqa: ANN401
        bar = max(self.detection_threshold, face_detection_threshold)
        return [{"scores": numpy.array([s for s in self.scores if s >= bar])}]

    def forward(self, faces: list[dict[str, numpy.ndarray]], _: Any) -> pandas.DataFrame:  # noqa: ANN401
        return pandas.DataFrame(dict.fromkeys(worker.DETECTED, faces[0]["scores"]))


@logic
@pytest.mark.parametrize(("threshold", "faces"), [(0.1, 3), (0.3, 2), (0.5, 1), (0.9, 0)])
def test_the_detection_threshold_acts_below_the_one_py_feat_applies_itself(threshold: float, faces: int) -> None:
    """The faces found are those of the threshold asked for, on either side of py-feat's own 0.5."""
    detector = worker.Detector.__new__(worker.Detector)
    detector._torch, detector._library, detector._detector = MagicMock(), SimpleNamespace(), _Finder()
    settings = SETTINGS | {"face_detection_threshold": threshold}
    [found] = detector.detect([numpy.zeros((4, 4, 3), dtype=numpy.uint8)], settings)
    assert len(found) == faces


class _Several(_Finder):
    """py-feat's detection with as many faces in the crops as `counts`, each row's values its own number."""

    counts = (2, 0, 1, 3)

    def detect_faces(self, _: Any, face_detection_threshold: float) -> list[dict[str, numpy.ndarray]]:  # noqa: ANN401, ARG002
        return [{"scores": numpy.ones(n)} for n in self.counts]

    def forward(self, faces: list[dict[str, numpy.ndarray]], _: Any) -> pandas.DataFrame:  # noqa: ANN401, ARG002
        return pandas.DataFrame(dict.fromkeys(worker.DETECTED, numpy.arange(sum(self.counts), dtype=float)))


@logic
def test_each_crop_of_a_batch_gets_its_own_faces() -> None:
    """py-feat gives one table for the batch; its rows are the crops' faces, one crop after the other."""
    detector = worker.Detector.__new__(worker.Detector)
    detector._torch, detector._library, detector._detector = MagicMock(), SimpleNamespace(), _Several()
    found = detector.detect([numpy.zeros((4, 4, 3), dtype=numpy.uint8)] * 4, SETTINGS)
    assert [f[:, 0].tolist() for f in found] == [[0, 1], [], [2], [3, 4, 5]]


@logic
def test_py_feat_finds_the_video_decoder_it_imports_and_its_env_does_not_have(monkeypatch: pytest.MonkeyPatch) -> None:
    """The import that two of its modules start with gives a name, and torchcodec is not in the lock."""
    monkeypatch.setattr(sys, "modules", {n: m for n, m in sys.modules.items() if n.partition(".")[0] != "torchcodec"})
    worker.stand_in_for_torchcodec()
    assert hasattr(importlib.import_module("torchcodec.decoders"), "VideoDecoder")
    assert importlib.util.find_spec("torchcodec") is not None
    [backend] = [b for b in REGISTRY.backends(TASK) if b.name == "pyfeat"]
    assert "torchcodec" not in packaged_lock_records("senselab")(backend)


@logic
def test_a_detector_of_other_columns_is_refused_when_it_is_built() -> None:
    """The names the weights state must be the declared ones, in order."""
    worker.check_names(list(worker.EMOTIONS), list(worker.ACTION_UNITS))
    with pytest.raises(ValueError, match="AU99"):
        worker.check_names(list(worker.EMOTIONS), [*worker.ACTION_UNITS[:-1], "AU99"])


@logic
def test_the_task_states_the_rate_used_when_none_is_given() -> None:
    """The description names the settings' rate."""
    assert f"{SETTINGS['max_fps']:g} frames a second when none is given" in " ".join(str(FacialAffect.__doc__).split())


@logic
def test_the_task_the_backend_and_its_models_are_declared() -> None:
    """`pyfeat` runs two pinned models; neither license grants commercial use, and neither is gated."""
    [backend] = [b for b in REGISTRY.backends(TASK) if b.name == "pyfeat"]
    assert (backend.name, backend.env.name, backend.devices) == ("pyfeat", "pyfeat", ("cuda", "cpu"))
    entry = CATALOGUE.default(TASK)
    assert backend.models == (entry.id,) and entry.license.commercial_use == "no"
    [companion] = backend.companions
    detector = CATALOGUE.entry(companion.model.id)
    assert companion.role == worker.DETECTOR and detector.license.commercial_use == "unknown"
    assert not entry.license.gated and not detector.license.gated
    assert len(worker.ACTION_UNITS) == 20 and len(set(NAMES)) == len(NAMES)


@logic
def test_a_gpu_with_less_memory_than_the_measured_peak_is_not_used() -> None:
    """The backend declares its packaged figure, a file it reads: a smaller card leaves the worker on the CPU."""
    [backend] = [b for b in REGISTRY.backends(TASK) if b.name == "pyfeat"]
    assert "data/device_memory/facial_affect_pyfeat.yaml" in backend.data_sources
    need = backend.device_memory_bytes
    assert need == 2118189056
    for memory, device in ((need, "cuda"), (need - 1, "cpu")):
        card = GpuInfo(name="H100", memory_bytes=memory, driver=None, index=0, uuid="GPU-0", compute_capability="9.0")
        host = HardwareInfo(cpu_count=1, memory_bytes=2**34, gpus=(card,), apple_silicon=False, platform="linux-x86_64")
        found = resource_class(backend, ExecutionProfile.load("laptop"), host, need_bytes=need)
        assert found is not None and found[1].device == device


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith((TASK, "pyfeat"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()
