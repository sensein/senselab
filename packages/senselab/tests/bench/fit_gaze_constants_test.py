"""`benchmarks/fit_gaze_constants.py`: the eye constants of a set of measured faces with known gazes."""

import importlib.util
from pathlib import Path

import numpy
import pytest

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
    """Gazes made with three constants give them back, leaving out a face that was not measured."""
    measured = numpy.random.default_rng(0).uniform((-20, -30, -0.1, -0.2), (20, 30, 0.1, 0.0), (20, 4))
    pitch = 0.5 * measured[:, 0] - 100 * (measured[:, 3] + 0.1)
    yaw = 0.5 * measured[:, 1] - 100 * measured[:, 2]
    measured = numpy.vstack([measured, numpy.full(4, numpy.nan)])
    known = numpy.vstack([numpy.column_stack([pitch, yaw]), (0, 0)])
    found = _script().fitted(measured, known)  # type: ignore[attr-defined]
    assert found == pytest.approx({"eye_gain_deg": 100, "eye_vertical_neutral": -0.1, "head_gain": 0.5})


@logic
def test_too_few_faces_are_refused() -> None:
    """Three constants need more than one face."""
    with pytest.raises(ValueError, match="measured"):
        _script().fitted(numpy.full((3, 4), numpy.nan), numpy.zeros((3, 2)))  # type: ignore[attr-defined]
