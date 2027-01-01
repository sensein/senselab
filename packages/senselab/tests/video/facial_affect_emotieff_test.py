"""Backend `emotieff` of `video.facial_affect`: Metrika's face boxes, then an EfficientNet-B0 on each crop."""

import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy
import pytest
import senselab.video.tasks.facial_affect.emotieff_backend  # noqa: F401 - declares the backend
from senselab._api.call import ApiError
from senselab._api.packaged import CATALOGUE
from senselab.multimodal.frames import StubFrames
from senselab.video.found_faces import Face
from senselab.video.tasks.facial_affect import emotieff as worker
from senselab.video.tasks.facial_affect import pyfeat
from senselab.video.tile_rows import BOX, rows_wire
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, scratch_directory, synth_video

import senselab as sl

logic = pytest.mark.logic
TASK = "video.facial_affect"
STEP = 1_000_000_000 // AVI_FPS
NAMES = list(worker.COLUMNS)


def _settings() -> dict[str, Any]:
    [backend] = [b for b in REGISTRY.backends(TASK) if b.name == "emotieff"]
    return dict(backend.params().model_dump(mode="json")["settings"])


@logic
def test_the_emotions_shared_with_pyfeat_have_its_names_and_there_are_no_action_units() -> None:
    """The seven shared emotions, `contempt`, `valence` and `arousal`; no head pose, gaze or action unit."""
    shared = [e.lower() for e in pyfeat.EMOTIONS]
    assert NAMES == ["face_present", "n_faces", "face_score", "face_x", "face_y", "face_width", "face_height"] + [
        *shared,
        "contempt",
        "valence",
        "arousal",
    ]
    assert worker.COLUMNS["face_x"] == "px" and worker.COLUMNS["contempt"] == "1"


@logic
def test_a_crop_is_the_box_cut_to_whole_pixels_inside_the_picture() -> None:
    """As the library's examples cut it: the corners truncated, then kept inside the picture."""
    assert worker.crop_of(numpy.array([2.9, 3.2, 5.0, 4.0]), (20, 30)) == (2, 3, 7, 7)
    assert worker.crop_of(numpy.array([-4.0, -1.5, 40.0, 30.0]), (20, 30)) == (0, 0, 30, 20)
    assert worker.crop_of(numpy.array([4.1, 4.1, 0.5, 0.5]), (20, 30)) is None
    assert worker.crop_of(numpy.array([31.0, 2.0, 5.0, 5.0]), (20, 30)) is None


class _Picture:
    """PIL's image of one array, recording how it is resized."""

    calls: list[tuple[tuple[int, int], Any]] = []

    def __init__(self, pixels: numpy.ndarray) -> None:
        self.pixels = pixels

    def resize(self, size: tuple[int, int], method: Any) -> numpy.ndarray:  # noqa: ANN401
        self.calls.append((size, method))
        return numpy.full((size[1], size[0], 3), self.pixels[0, 0], numpy.uint8)


@pytest.fixture
def pil(monkeypatch: pytest.MonkeyPatch) -> list[tuple[tuple[int, int], Any]]:
    """Stand in for PIL, which only the worker's env has."""
    image = ModuleType("PIL.Image")
    image.fromarray = _Picture  # type: ignore[attr-defined]
    image.Resampling = type("R", (), {"BILINEAR": "bilinear"})  # type: ignore[attr-defined]
    package = ModuleType("PIL")
    package.Image = image  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "PIL", package)
    monkeypatch.setitem(sys.modules, "PIL.Image", image)
    _Picture.calls = []
    return _Picture.calls


@logic
def test_a_crop_is_prepared_as_the_library_prepares_it_and_scores_go_to_their_columns(
    pil: list[tuple[tuple[int, int], Any]],
) -> None:
    """PIL's bilinear resize to 224, ImageNet's mean and spread; 8 logits in the model's order, then V and A."""
    torch = pytest.importorskip("torch")
    given = []

    def net(batch: Any) -> Any:  # noqa: ANN401 - torch tensors
        given.append(batch)
        return torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, -0.25, 1.5]])

    scored = worker.Scorer(net, "cpu")(numpy.full((10, 6, 3), (255, 128, 0), numpy.uint8))
    assert pil == [((224, 224), "bilinear")]
    [batch] = given
    assert tuple(batch.shape) == (1, 3, 224, 224) and batch.dtype == torch.float32
    expected = [(v / 255 - m) / s for v, m, s in zip((255, 128, 0), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    assert batch[0, :, 7, 9].tolist() == pytest.approx(expected, abs=1e-6)
    order = ("anger", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise")
    logits = numpy.arange(8.0)
    probabilities = dict(zip(order, numpy.exp(logits) / numpy.exp(logits).sum(), strict=True))
    found = dict(zip(NAMES[7:], scored, strict=True))
    for name, value in probabilities.items():
        assert found[name] == pytest.approx(value, rel=1e-6), name
    assert (found["valence"], found["arousal"]) == (-0.25, 1.5)
    assert sum(found[name] for name in order) == pytest.approx(1)


class _Finder:
    """Finds the given boxes in every picture."""

    def __init__(self, *boxes: Sequence[float]) -> None:
        self.boxes = boxes

    def detect(self, pixels: numpy.ndarray, settings: Any) -> list[Face]:  # noqa: ANN401, ARG002
        return [Face(numpy.array(box, float), 0.9 - 0.1 * i) for i, box in enumerate(self.boxes)]


def _item(region: tuple[int, int, int, int]) -> dict[str, Any]:
    video = wire_form(synth_video(scratch_directory() / "emotieff.avi", frames=2, seed=2))
    clock = video["anchor"]["clock_id"]
    tiles = rows_wire(["T0"], [(0, 2 * STEP)], dict.fromkeys(BOX, "px"), [region], clock, STEP)
    return {"id": "a", "inputs": {"video": video, "tiles": tiles}}


def _run(state: worker.State, region: tuple[int, int, int, int] = (0, 0, 16, 16)) -> Intervals:
    params = {"fps": str(AVI_FPS), "backend_params": {"settings": _settings()}}
    [result] = worker.handle(state, [_item(region)], params)
    assert "outputs" in result, result.get("error")
    out = from_wire_form(result["outputs"]["affect"])
    assert isinstance(out, Intervals) and out.values is not None and list(out.value_names) == NAMES
    return out


@logic
def test_each_face_is_a_row_with_the_box_of_the_crop_it_was_read_from() -> None:
    """The crop is given to the model and its box is the row's; a box with no pixel in the picture is no face."""
    crops = []

    def score(crop: numpy.ndarray) -> list[float]:
        crops.append(crop.shape)
        return [0.125] * 10

    finder = _Finder((1.6, 2.2, 8.0, 4.0), (6.0, 6.0, 0.2, 0.2), (0.0, 0.0, 4.0, 4.0))
    out = _run(worker.State(finder, score, StubFrames()))
    assert out.values is not None and crops == [(4, 8, 3), (4, 4, 3)] * 2
    rows = [dict(zip(NAMES, row, strict=True)) for row in out.values]
    assert [(r["n_faces"], r["face_x"], r["face_y"], r["face_width"], r["face_height"]) for r in rows[:2]] == [
        (2, 1, 2, 8, 4),
        (2, 0, 0, 4, 4),
    ]
    assert rows[0]["face_score"] == pytest.approx(0.9) and rows[1]["face_score"] == pytest.approx(0.7)


@logic
def test_no_face_is_a_row_of_missing_measures() -> None:
    """The counts are 0 and every measure is missing."""
    out = _run(worker.State(_Finder(), lambda crop: [0.0] * 10, StubFrames()))
    assert out.values is not None and out.values[:, :2].tolist() == [[0, 0]] * 2
    assert numpy.isnan(out.values[:, 2:]).all()


@logic
def test_the_stub_needs_no_weights() -> None:
    """The fake stack gives a face with probabilities that sum to 1."""
    out = _run(worker.load({"stub": True, "device": "cpu"}))
    assert out.values is not None and out.values[:, 7:15].sum(axis=1).tolist() == pytest.approx([1, 1])


@logic
def test_weights_are_taken_only_from_the_pinned_file() -> None:
    """A hub model, a file without its digest, an unknown key, or a stub with a model is refused."""
    url = {"source": "url", "id": "https://example.org/w.onnx", "identity": "0" * 64}
    for init in (
        {"model": {"source": "hf", "id": "a/b", "identity": "0" * 40}, "dtype": "float32"},
        {"model": url | {"identity": "main"}, "dtype": "float32"},
        {"model": url},
        {"model": url, "dtype": "float32", "revision": "main"},
        {"stub": True, "model": url},
    ):
        with pytest.raises(ValueError, match="emotieff"):
            worker.load(init)


@logic
def test_the_weights_are_one_pinned_file_of_unclear_terms_and_pyfeat_stays_the_default() -> None:
    """The stated license is kept and the model is marked unclear; the face finder is Metrika's."""
    [backend] = [b for b in REGISTRY.backends(TASK) if b.name == "emotieff"]
    assert (backend.env.name, backend.devices) == ("torch-face", ("cuda", "cpu"))
    [url] = backend.models
    entry = CATALOGUE.entry(url)
    assert entry.ref.source == "url" and len(entry.revision) == 64
    assert "/8de2d590c5d6174cd6c381848db64da54daff46f/" in url
    assert entry.license.expression == "Apache-2.0" and "AffectNet" in str(entry.unclear)
    assert entry.default_for == () and CATALOGUE.default(TASK).backends == ("pyfeat",)
    [companion] = backend.companions
    assert companion.role == worker.DETECTOR and companion.model.id == "metrika-labs/FaceDetector-medium"


@logic
def test_naming_the_file_runs_the_backend_once_its_terms_are_accepted(tmp_path: Path) -> None:
    """The refusal names the training data and ends with the line that accepts it."""
    video = synth_video(tmp_path / "one.avi", frames=2)
    [backend] = [b for b in REGISTRY.backends(TASK) if b.name == "emotieff"]
    [url] = backend.models
    entry = CATALOGUE.entry(url)
    model = f"url:{url}#sha256={entry.revision}"
    with sl.use(config=sl.RunConfig()), pytest.raises(ApiError) as refused:
        sl.video.facial_affect(video, model=model)
    assert refused.value.envelope.code == "license_refused"
    assert "AffectNet" in str(refused.value) and f'accept={{"{url}"}}' in str(refused.value).splitlines()[-1]
    accepted = sl.RunConfig(licenses=sl.LicensePolicy(accept=frozenset({url})))
    records = sl.Dataset.from_mapping({"a": {"video": video}})
    planned = sl.plan(sl.video.FacialAffect(model=model), records, config=accepted)
    [node] = planned.placement.nodes.values()
    assert node.backend == "emotieff"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith("emotieff")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The backend satisfies the generated contract."""
    case()
