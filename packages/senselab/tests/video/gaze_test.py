"""`video.gaze`: where a face looks, from its head pose and the place of the iris, and whether that is the camera."""

import sys
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from senselab._api.information import ABOUT
from senselab.video.tasks import gaze
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.testing.contracts import contract_cases
from senselab_worker.faults import ContentFault

logic = pytest.mark.logic
LEVEL = -0.056
"""The iris height of a level gaze in the packaged settings."""


def _faces(rows: list[tuple[float, float, float, float]], names: tuple[str, ...] = gaze.READS) -> Intervals:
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


def _looks(rows: list[tuple[float, float, float, float]], **params: Any) -> numpy.ndarray:  # noqa: ANN401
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


@logic
def test_the_example_scores_known_looks_from_one_place_near_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """The packaged example takes its target from the first 10 seconds; the rows after it do not move the target."""
    rows = [(-8.0 + d, -17.0 - d, 0.02, LEVEL) for d in (-1.0, 0.0, 1.0)]
    seconds = numpy.array([0, 5, 9, 10, 20], dtype=numpy.int64) * 1_000_000_000
    faces = _faces([*rows, rows[1], (0.0, 25.0, 0.0, LEVEL)]).model_copy(
        update={"start_ns": seconds, "end_ns": seconds + 100}
    )

    def call(faces: Intervals, **params: Any) -> SimpleNamespace:  # noqa: ANN401
        return SimpleNamespace(outputs={"gaze": gaze.gaze_of(faces, gaze.GazeParams(**params))})

    monkeypatch.setitem(sys.modules, "senselab", SimpleNamespace(video=SimpleNamespace(gaze=call)))
    names: dict[str, Any] = {"faces": faces}
    exec(ABOUT["video.gaze"].example, names)  # noqa: S102 - the package's own example
    assert _looks(rows)[1, 2] < 0.2
    assert names["gaze"].values[:, 2] == pytest.approx([0.99, 1, 0.99, 1, 0], abs=0.01)


@logic
def test_which_face_and_where_it_is_are_kept() -> None:
    """The count, the rank and the box of the faces are in the gaze, so that its rows can be told apart."""
    names = (*gaze.READS, "n_faces", "face", "face_x", "face_y", "face_width", "face_height", "jawOpen")
    row = (1.0, 2.0, 0.0, LEVEL, 2.0, 1.0, 0.1, 0.2, 0.3, 0.4, 0.9)
    out = from_wire_form(_run(_faces([row], names))["outputs"]["gaze"])  # type: ignore[list-item]
    assert isinstance(out, Intervals) and out.values is not None
    assert out.value_names == ("gaze_pitch", "gaze_yaw", "toward_camera", *names[4:10])
    assert out.values[0, 3:].tolist() == [2.0, 1.0, 0.1, 0.2, 0.3, 0.4]


@logic
def test_a_tile_with_no_face_has_no_gaze() -> None:
    """A row whose measures are missing keeps its row, with its gaze missing."""
    assert numpy.isnan(_looks([(numpy.nan,) * 4])).all()


@logic
def test_faces_without_the_columns_are_refused() -> None:
    """The fault names the missing columns."""
    error = _run(_faces([(1.0, 2.0)], names=("head_pitch", "head_yaw")))["error"]  # type: ignore[list-item]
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
