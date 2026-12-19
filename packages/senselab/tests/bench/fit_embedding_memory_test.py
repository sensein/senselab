"""The fit of `data/embedding_memory.yaml` from measured peaks: a line above every point, from lines of a run's log."""

import importlib.util
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[4] / "benchmarks" / "fit_embedding_memory.py"


def _script() -> Any:  # noqa: ANN401 - the script as a module
    spec = importlib.util.spec_from_file_location("fit_embedding_memory", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.logic
def test_the_line_lies_above_every_measured_point() -> None:
    """Noisy points give a line none of them is above, with a non-negative fixed part."""
    points = [(30.0, 1400), (60.0, 2500), (90.0, 3700), (120.0, 4700)]
    fixed, slope = _script().fit(points)
    assert fixed >= 0 and slope > 0
    assert all(b <= fixed + slope * s + 1e-6 for s, b in points)  # invariant: float error of the line
    assert any(b > 0.95 * (fixed + slope * s) for s, b in points)


@pytest.mark.logic
def test_points_on_a_line_give_that_line() -> None:
    """Exact points recover their intercept and slope."""
    fixed, slope = _script().fit([(10.0, 600), (20.0, 1100), (40.0, 2100)])
    assert (fixed, round(slope, 6)) == (100, 50.0)


@pytest.mark.logic
def test_one_length_is_not_a_fit() -> None:
    """A slope needs two lengths."""
    with pytest.raises(ValueError, match="two"):
        _script().fit([(30.0, 1000), (30.0, 1100)])


@pytest.mark.logic
def test_the_profile_is_built_from_the_log_lines_of_the_ladder_and_nothing_else() -> None:
    """Lines tagged `embedding-memory` give each model, device and `layers` a cost; other lines are ignored."""
    lines = [
        "noise",
        "embedding-memory m/a cpu all 10 600",
        "embedding-memory m/a cpu all 20 1100",
        "embedding-memory m/a cuda all 10 300",
        "embedding-memory m/a cuda all 20 500",
        "embedding-memory m/a cpu output 10 100",
        "embedding-memory m/a cpu output 20 150",
    ]
    built = _script().build(lines, default_pass_bytes=1000, headroom=0.9)
    assert built["format"] == "embedding-memory@1"
    assert built["default_pass_bytes"] == 1000 and built["headroom"] == 0.9
    modes = built["models"]["m/a"]
    assert set(modes) == {"cpu", "cuda"} and set(modes["cpu"]) == {"all", "output"} and set(modes["cuda"]) == {"all"}
    assert modes["cpu"]["all"]["measured"] == [[10.0, 600], [20.0, 1100]]
