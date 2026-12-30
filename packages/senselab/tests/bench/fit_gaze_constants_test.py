"""`benchmarks/fit_gaze_constants.py`: the eye constants of a set of measured faces with known gazes."""

import importlib.util
from pathlib import Path

import numpy
import pytest
from senselab.video.tasks import gaze

SCRIPT = Path(__file__).resolve().parents[4] / "benchmarks" / "fit_gaze_constants.py"
logic = pytest.mark.logic


def _script() -> object:
    spec = importlib.util.spec_from_file_location("fit_gaze_constants", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@logic
def test_the_fit_finds_the_constants_of_made_gazes() -> None:
    """Gazes made with three constants give them back, leaving out a face not measured and one turned too far."""
    rng = numpy.random.default_rng(0)
    measured = rng.uniform((-15, -20, -60, -0.1, -0.2), (15, 20, 60, 0.1, 0.0), (20, 5))
    gain, neutral, head = numpy.radians(100), -0.1, 0.5
    right, up = (gaze.terms(*measured.T) @ (gain, gain * neutral, head)).T
    pitch, yaw = numpy.degrees(numpy.arcsin(up)), numpy.degrees(numpy.arcsin(-right / numpy.sqrt(1 - up**2)))
    measured = numpy.vstack([measured, numpy.full(5, numpy.nan), (0, 80, 0, 0, -0.1)])
    known = numpy.vstack([numpy.column_stack([pitch, yaw]), (0, 0), (0, 0)])
    found = _script().fitted(measured, known)  # type: ignore[attr-defined]
    assert found == pytest.approx({"eye_gain_deg": 100, "eye_vertical_neutral": -0.1, "head_gain": 0.5})


@logic
def test_the_field_of_view_of_the_pictures_can_be_given() -> None:
    """The faces are measured with the field of view the user states, else with the packaged one."""
    parser = _script().arguments()  # type: ignore[attr-defined]
    assert parser.parse_args(["t.csv", "--long-side-fov-deg", "49"]).long_side_fov_deg == 49
    assert parser.parse_args(["t.csv"]).long_side_fov_deg is None


@logic
def test_too_few_faces_are_refused() -> None:
    """Three constants need more than one face."""
    with pytest.raises(ValueError, match="measured"):
        _script().fitted(numpy.full((3, 5), numpy.nan), numpy.zeros((3, 2)))  # type: ignore[attr-defined]
