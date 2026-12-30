"""Backends `metrika` and `retinaface` of `video.face_boxes`: their networks' output as faces, and the default."""

from pathlib import Path
from typing import Any

import numpy
import pytest
import senselab.video.tasks.face_boxes.metrika_backend
import senselab.video.tasks.face_boxes.retinaface_backend  # noqa: F401 - these declare the backends
from senselab._api.call import ApiError
from senselab.video.tasks.face_boxes import metrika, retinaface
from senselab.video.tasks.face_boxes.metrika_backend import MetrikaBoxesSettings
from senselab.video.tasks.face_boxes.parts import find
from senselab.video.tasks.face_boxes.retinaface_backend import RetinafaceBoxesSettings
from senselab.video.tasks.face_boxes.settings import (
    BoxesSettings,
    packaged_settings,
)
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.call import packaged
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.synth_video import AVI_FPS, synth_video

import senselab as sl

logic = pytest.mark.logic
STEP = 1_000_000_000 // AVI_FPS


def _settings(kind: type[BoxesSettings], **changed: float) -> dict[str, Any]:
    return {**packaged_settings(kind).model_dump(mode="json"), **changed}


def _whole(video: Any) -> Intervals:  # noqa: ANN401 - a Video
    """One row over the whole frame of `video`."""
    return Intervals(start_ns=[0], end_ns=[STEP], label=["camera"], clock_id=video.anchor.clock_id, time_step_ns=1)


@logic
def test_metrikas_boxes_are_placed_in_the_picture_before_it_was_made_640_wide() -> None:
    """The second place of the second row of the middle grid, in a 1280 x 720 picture: twice as far and as large."""
    torch = pytest.importorskip("torch")
    given = []

    def net(picture: Any) -> list[Any]:  # noqa: ANN401 - a torch tensor
        given.append(picture)
        cells = [(metrika.SIDE // stride) ** 2 * metrika.ANCHORS for stride in metrika.STRIDES]
        scores, sides = ([torch.zeros(1, n, of) for n in cells] for of in (1, 4))
        at = (metrika.SIDE // 16 + 1) * metrika.ANCHORS
        scores[1][0, at], scores[1][0, at + 1] = 0.75, 0.5
        sides[1][0, at] = torch.tensor([0.5, 1.0, 1.5, 2.0])
        sides[1][0, at + 1] = torch.tensor([0.5, 1.0, 1.5, 1.9])
        return [*scores, *sides]

    detector = metrika.Medium(net, "cpu")
    pixels = numpy.full((720, 1280, 3), 255, dtype=numpy.uint8)
    [face] = find(detector, pixels, _settings(MetrikaBoxesSettings))
    assert face.score == 0.75
    numpy.testing.assert_allclose(face.placed, [(16 - 8) * 2, (16 - 16) * 2, 32 * 2, 48 * 2])
    [picture] = given
    white, black = (255 - 127.5) / 128, -127.5 / 128
    assert picture.shape == (1, 3, 640, 640)
    assert torch.allclose(picture[..., :360, :], torch.tensor(white)) and (picture[..., 360:, :] == black).all()
    assert len(find(detector, pixels, _settings(MetrikaBoxesSettings, score_threshold=0.8))) == 0


@logic
def test_retinafaces_boxes_and_points_start_from_its_squares() -> None:
    """The larger square at the third place of the first row of the second map, moved, grown, and with its points."""
    torch = pytest.importorskip("torch")
    height, width = 50, 70
    given = []

    def net(picture: Any) -> list[Any]:  # noqa: ANN401 - a torch tensor
        given.append(picture)
        cells = [-(-height // stride) * -(-width // stride) for stride in retinaface.SIDES]
        boxes, classes, points = (torch.zeros(2 * sum(cells), of) for of in (4, 2, 10))
        classes[:, 0] = 20.0
        at = 2 * cells[0] + 2 * 2 + 1
        classes[at] = torch.tensor([0.0, 20.0])
        boxes[at] = torch.tensor([1.0, -1.0, 0.0, 5 * numpy.log(2)])
        points[at] = torch.arange(10.0)
        return [boxes, classes, points]

    pixels = numpy.zeros((height, width, 3), dtype=numpy.uint8)
    pixels[..., 0] = 200
    [face] = find(retinaface.Resnet50(net, "cpu"), pixels, _settings(RetinafaceBoxesSettings))
    assert face.score == pytest.approx(1)
    side, (x, y) = 128, (40, 8)
    placed = [x + 12.8 - 64, y - 12.8 - 128, side, 2 * side]
    marks = [[x + 12.8 * n, y + 12.8 * (n + 1)] for n in range(0, 10, 2)]
    numpy.testing.assert_allclose(face.placed, [*placed, *numpy.ravel(marks)], rtol=1e-5)
    assert given[0][0, :, 0, 0].tolist() == [-104, -117, 200 - 123]


@logic
def test_metrika_is_the_default_and_runs_without_a_permission(tmp_path: Path) -> None:
    """A call that names nothing plans this backend and its model, under the default license policy."""
    video = synth_video(tmp_path / "one.avi", frames=2)
    records = sl.Dataset.from_mapping({"a": {"video": video}})
    planned = sl.plan(sl.video.FaceBoxes(), records, inputs={"tiles": _whole(video)}, config=sl.RunConfig())
    [node] = planned.placement.nodes.values()
    assert node.backend == "metrika"


@logic
def test_retinaface_is_refused_with_the_line_that_accepts_it(tmp_path: Path) -> None:
    """The refusal says what is unknown and on what it was trained, and its last line allows it."""
    video = synth_video(tmp_path / "one.avi", frames=2)
    [spec] = [b for b in REGISTRY.backends("video.face_boxes") if b.name == "retinaface"]
    entry = packaged().catalogue.backend_entry(spec)
    assert entry is not None
    with sl.use(config=sl.RunConfig()), pytest.raises(ApiError) as refused:
        sl.video.face_boxes(video, _whole(video), model=f"{entry.id}@{entry.revision}")
    assert refused.value.envelope.code == "license_refused"
    said = str(refused.value)
    assert "LicenseRef-none-stated" in said and "WIDER FACE" in said
    assert 'accept={"akhaliq/RetinaFace-R50"}' in said.splitlines()[-1]


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if name.startswith(("metrika", "retinaface"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """Each backend satisfies the generated contract."""
    case()
