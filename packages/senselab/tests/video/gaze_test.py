"""`video.gaze`: where a face looks, from its head pose and the place of the iris, and how far off the camera."""

import sys
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from senselab._api.information import ABOUT
from senselab.signal.tasks import select_rows
from senselab.signal.tasks.columns import rows_of
from senselab.video.tasks import gaze
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

logic = pytest.mark.logic
LEVEL = -0.107
"""The iris height of a level gaze in the packaged settings."""
TURN = 141.571
"""The degrees the eye turns per eye width of iris, in the packaged settings."""
HEAD = 0.662
"""The share of the head's angle in the gaze, in the packaged settings."""


def _faces(rows: Sequence[tuple[float, ...]], names: tuple[str, ...] = gaze.READS) -> Intervals:
    starts = numpy.arange(len(rows), dtype=numpy.int64) * 100
    return Intervals(
        start_ns=starts,
        end_ns=starts + 100,
        label=numpy.array([f"T{i}" for i in range(len(rows))], dtype=str),
        clock_id="c",
        time_step_ns=100,
        value_names=names,
        value_units=("deg", "deg", *("1",) * len(names))[: len(names)],
        values=numpy.array(rows, dtype=float).reshape(len(rows), -1),
    )


def _run(faces: Intervals, **params: Any) -> dict[str, Any]:  # noqa: ANN401
    gaze.load({})
    [result] = gaze.handle(None, [{"id": "a", "inputs": {"faces": wire_form(faces)}}], params)
    return result


def _looks(rows: Sequence[tuple[float, ...]], **params: Any) -> numpy.ndarray:  # noqa: ANN401
    out = from_wire_form(_run(_faces(rows), **params)["outputs"]["gaze"])
    assert isinstance(out, Intervals) and out.values is not None
    assert out.value_names == ("gaze_pitch", "gaze_yaw", "gaze_off_camera") and out.label.size == len(rows)
    assert out.value_units == ("deg",) * 3
    return out.values


@logic
def test_a_level_head_with_level_eyes_looks_at_the_camera() -> None:
    """Head and eye add up: eyes turned back undo a turned head."""
    looks = _looks([(0.0, 0.0, 0.0, LEVEL), (0.0, 12.0, HEAD * 12.0 / TURN, LEVEL)])
    assert looks == pytest.approx(numpy.zeros((2, 3)), abs=0.01)


@logic
def test_the_packaged_constants_are_those_of_the_eye() -> None:
    """A share of the head's angle, less the iris off its level place by the degrees an eye width stands for."""
    looks = _looks([(10.0, 20.0, 0.1, LEVEL + 0.05)])
    assert looks[0, :2] == pytest.approx([HEAD * 10 - TURN * 0.05, HEAD * 20 - TURN * 0.1], abs=0.01)


@logic
def test_the_angle_off_the_camera_is_that_between_the_gaze_and_the_camera() -> None:
    """It is the angle of the direction, not the sum of pitch and yaw."""
    looks = _looks([(30.0, 40.0, 0.0, 0.0)], head_gain=1.0, eye_vertical_neutral=0.0)
    cosine = numpy.cos(numpy.radians(30)) * numpy.cos(numpy.radians(40))
    assert looks[0] == pytest.approx([30, 40, numpy.degrees(numpy.arccos(cosine))])


@logic
def test_the_params_replace_the_packaged_constants() -> None:
    """Pitch falls as the iris goes down, by the gain, from the neutral height given."""
    looks = _looks([(10.0, 0.0, 0.1, 0.1)], eye_gain_deg=30.0, eye_vertical_neutral=0.0, head_gain=0.5)
    assert looks[0, :2] == pytest.approx([2.0, -3.0])


@logic
@pytest.mark.parametrize("gone", ["sigma_deg", "target_pitch_deg", "target_yaw_deg"])
def test_no_param_sets_a_limit_or_a_target(gone: str) -> None:
    """A limit of how near is a look is a pipeline's."""
    with pytest.raises(ValueError, match=gone):
        gaze.GazeParams(**{gone: 1.0})


def _example(faces: Intervals, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Run the packaged example on `faces` and return its names."""

    def call(faces: Intervals, **params: Any) -> SimpleNamespace:  # noqa: ANN401
        return SimpleNamespace(outputs={"gaze": gaze.gaze_of(faces, gaze.GazeParams(**params))})

    def select(rows: Intervals, **rule: Any) -> SimpleNamespace:  # noqa: ANN401
        kept = select_rows.selected(rows, select_rows.SelectRowsParams(**rule))
        return SimpleNamespace(outputs={"rows": rows_of(rows, kept)})

    tools = {"video": SimpleNamespace(gaze=call), "signal": SimpleNamespace(select_rows=select)}
    monkeypatch.setitem(sys.modules, "senselab", SimpleNamespace(**tools))
    names: dict[str, Any] = {"faces": faces}
    exec(ABOUT["video.gaze"].example, names)  # noqa: S102 - the package's own example
    return names


def _call_of_two(measured: int) -> Intervals:
    """12 seconds of two tiles at 8 frames a second: the left face of T0 looks at the camera, and away after 10 seconds.

    It is there in the first `measured` frames of the 80 of the stretch, and in all after it. A second face at the right
    of T0, and the one of T1, look elsewhere all the time.
    """
    left, right = (200.0, 200.0, 100.0, 100.0), (900.0, 200.0, 100.0, 100.0)
    look, away = (-12.0, -26.0, 0.02, LEVEL, *left), (0.0, 38.0, 0.0, LEVEL, *left)
    none = (numpy.nan,) * 8
    others = [(0.0, 40.0, 0.0, LEVEL, *right), (5.0, 40.0, 0.0, LEVEL, *left)]
    person = [(look if i < measured else none) if i < 80 else away for i in range(96)]
    rows = [row for mine in person for row in (mine, *others)]
    starts = numpy.repeat(numpy.arange(96, dtype=numpy.int64) * 125_000_000, 3)
    return _faces(rows, (*gaze.READS, *gaze.KEPT[1:])).model_copy(
        update={"start_ns": starts, "end_ns": starts + 125_000_000, "label": numpy.array(["T0", "T0", "T1"] * 96)}
    )


@logic
def test_the_example_judges_looks_by_a_persons_own_median(monkeypatch: pytest.MonkeyPatch) -> None:
    """The median is that of one face in the stretch: neither the others nor its rows after it move it."""
    names = _example(_call_of_two(80), monkeypatch)
    assert names["own"].tolist() == [True] * 80 + [False] * 16
    assert not names["at_camera"].any()


@logic
@pytest.mark.parametrize("measured", [0, 1, 39])
def test_the_example_refuses_a_stretch_with_too_few_faces(measured: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """No face, one blink or under 5 seconds of faces is no target."""
    with pytest.raises(ValueError, match=f"in only {measured} frames of the stretch: choose another"):
        _example(_call_of_two(measured), monkeypatch)


@logic
def test_the_example_refuses_two_faces_in_one_place(monkeypatch: pytest.MonkeyPatch) -> None:
    """Medians over two people are the direction of neither."""
    faces = _call_of_two(80)
    assert faces.values is not None
    values = faces.values.copy()
    values[:, faces.value_names.index("face_x")] = 200.0
    with pytest.raises(ValueError, match="two faces"):
        _example(faces.model_copy(update={"values": values}), monkeypatch)


@logic
def test_which_face_and_where_it_is_are_kept() -> None:
    """The count and the box of the faces are in the gaze, so that its rows can be told apart."""
    names = (*gaze.READS, "n_faces", "face_x", "face_y", "face_width", "face_height", "jawOpen")
    row = (1.0, 2.0, 0.0, LEVEL, 2.0, 0.1, 0.2, 0.3, 0.4, 0.9)
    out = from_wire_form(_run(_faces([row], names))["outputs"]["gaze"])
    assert isinstance(out, Intervals) and out.values is not None
    assert out.value_names == ("gaze_pitch", "gaze_yaw", "gaze_off_camera", *names[4:9])
    assert out.values[0, 3:].tolist() == [2.0, 0.1, 0.2, 0.3, 0.4]


@logic
def test_a_tile_with_no_face_has_no_gaze() -> None:
    """A row whose measures are missing keeps its row, with its gaze missing."""
    assert numpy.isnan(_looks([(numpy.nan,) * 4])).all()


@logic
def test_faces_without_the_columns_are_refused() -> None:
    """The fault names the missing columns."""
    error = _run(_faces([(1.0, 2.0)], names=("head_pitch", "head_yaw")))["error"]
    assert isinstance(error, ContentFault) and "eye_horizontal" in str(error)


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=n)
        for n, c in contract_cases(REGISTRY, lock_records=packaged_lock_records("senselab"))
        if n.startswith("video.gaze")
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and its backend satisfy the generated contract."""
    case()
