"""`video.gaze`: where a face looks, from its head pose and the place of the iris, and whether that is the camera."""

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
from senselab_worker.faults import ContentFault, UnsupportedInput

logic = pytest.mark.logic
LEVEL = -0.056
"""The iris height of a level gaze in the packaged settings."""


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
    assert out.value_names == ("gaze_pitch", "gaze_yaw", "toward_camera") and out.label.size == len(rows)
    return out.values


@logic
def test_a_level_head_with_level_eyes_looks_at_the_camera() -> None:
    """Head and eye add up: eyes turned back undo a turned head, and both score 1."""
    looks = _looks([(0.0, 0.0, 0.0, LEVEL), (0.0, 12.0, 0.2, LEVEL)])
    assert looks == pytest.approx(numpy.array([[0, 0, 1], [0, 0, 1]]), abs=1e-9)


@logic
def test_the_score_falls_as_a_gaussian_of_the_angle() -> None:
    """At one `sigma_deg` off the score is exp(-1/2), and a wider sigma scores the same angle higher."""
    row = [(10.0, 0.0, 0.0, LEVEL)]
    assert _looks(row)[0, 2] == pytest.approx(numpy.exp(-0.5))
    assert _looks(row, sigma_deg=20.0)[0, 2] == pytest.approx(numpy.exp(-0.125))


@logic
def test_the_params_replace_the_packaged_gain_and_neutral() -> None:
    """Pitch falls as the iris goes down, by the gain, from the neutral height given."""
    looks = _looks([(0.0, 0.0, 0.1, 0.1)], eye_gain_deg=30.0, eye_vertical_neutral=0.0)
    assert looks[0, :2] == pytest.approx([-3.0, -3.0])


@logic
def test_the_score_is_highest_at_the_target() -> None:
    """A gaze 10 degrees down and 5 to the right scores 1 for a target there; the angles do not change."""
    row = [(-10.0, 5.0, 0.0, LEVEL)]
    assert _looks(row, target_pitch_deg=-10.0, target_yaw_deg=5.0)[0] == pytest.approx([-10, 5, 1])
    assert _looks(row)[0, 2] == pytest.approx(numpy.exp(-0.625))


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
    look, away = (-8.0, -17.0, 0.02, LEVEL, *left), (0.0, 25.0, 0.0, LEVEL, *left)
    none = (numpy.nan,) * 8
    others = [(0.0, 40.0, 0.0, LEVEL, *right), (5.0, 40.0, 0.0, LEVEL, *left)]
    person = [(look if i < measured else none) if i < 80 else away for i in range(96)]
    rows = [row for mine in person for row in (mine, *others)]
    starts = numpy.repeat(numpy.arange(96, dtype=numpy.int64) * 125_000_000, 3)
    return _faces(rows, (*gaze.READS, *gaze.KEPT[1:])).model_copy(
        update={"start_ns": starts, "end_ns": starts + 125_000_000, "label": numpy.array(["T0", "T0", "T1"] * 96)}
    )


@logic
def test_the_example_scores_known_looks_from_one_place_near_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """The target is that of one face in the stretch: neither the others nor its rows after it move it."""
    faces = _call_of_two(80)
    toward = _example(faces, monkeypatch)["toward_camera"]
    assert toward == pytest.approx([1] * 80 + [0] * 16, abs=0.01)
    assert _looks([(-8.0, -17.0, 0.02, LEVEL)])[0, 2] < 0.2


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
@pytest.mark.parametrize("target", ["target_pitch_deg", "target_yaw_deg"])
def test_one_target_for_two_cameras_is_refused(target: str) -> None:
    """A target is a direction from one camera; a second tile counts when a face was measured in it."""
    looks, none = (0.0, 0.0, 0.0, LEVEL), (numpy.nan,) * 4
    error = _run(_faces([looks, looks, none]), **{target: -5.0})["error"]
    assert isinstance(error, UnsupportedInput)
    assert "T0, T1" in str(error) and "T2" not in str(error) and "signal.select_rows" in str(error)
    assert "outputs" in _run(_faces([looks, none, none]), **{target: -5.0})


@logic
@pytest.mark.parametrize("seconds", [0, 1, 2])
def test_the_result_counts_the_tiles_with_a_face(seconds: int) -> None:
    """Without a target each row is of its own camera, and the note says how many there are."""
    looks, none = (0.0, 0.0, 0.0, LEVEL), (numpy.nan,) * 4
    result = _run(_faces([looks] * seconds + [none]))
    [note] = result["notes"]
    assert note["counts"] == {gaze.TILES: seconds} and "outputs" in result


@logic
def test_which_face_and_where_it_is_are_kept() -> None:
    """The count and the box of the faces are in the gaze, so that its rows can be told apart."""
    names = (*gaze.READS, "n_faces", "face_x", "face_y", "face_width", "face_height", "jawOpen")
    row = (1.0, 2.0, 0.0, LEVEL, 2.0, 0.1, 0.2, 0.3, 0.4, 0.9)
    out = from_wire_form(_run(_faces([row], names))["outputs"]["gaze"])
    assert isinstance(out, Intervals) and out.values is not None
    assert out.value_names == ("gaze_pitch", "gaze_yaw", "toward_camera", *names[4:9])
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
