"""`benchmarks/qwen_aligner_times.py`: which class a word is in, and the table of the classes."""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy
import pytest

pytestmark = pytest.mark.logic

SCRIPT = Path(__file__).resolve().parents[4] / "benchmarks" / "qwen_aligner_times.py"


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("qwen_aligner_times", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = _module()


@pytest.mark.parametrize(
    ("given", "times", "expected"),
    [
        pytest.param([1, 2, 2, 3, 4, 5], [1, 2, 2, 3, 4, 5], ["own", "own", "own"], id="as-given"),
        pytest.param([1, 2, 2, 2, 2, 3], [1, 2, 2, 2, 2, 3], ["beside own", "zero own", "beside own"], id="model-zero"),
        pytest.param(
            [1, 2, 3, 2, 2, 3], [1, 2, 2, 2, 2, 3], ["beside changed", "zero changed", "beside changed"], id="made-zero"
        ),
        pytest.param([1, 2, 3, 3, 9, 4], [1, 2, 3, 3, 3, 4], ["own", "zero own", "changed beside"], id="made-beside"),
        pytest.param([1, 2, 9, 3, 4, 5], [1, 2, 2, 3, 4, 5], ["own", "changed", "own"], id="changed"),
        pytest.param([0, 2, 3, 4, 6, 9], [0, 2, 3, 4, 6, 9], ["edge", "own", "edge"], id="edge"),
    ],
)
def test_each_word_is_in_one_class(given: list[int], times: list[int], expected: list[str]) -> None:
    """The segment lasts from 1 to 5; `beside` is a word that shares a time with one of no length."""
    assert bench.classes(given, times, 1, 5) == [bench.CLASSES[name] for name in expected]


def test_the_table_has_each_class_and_the_share_wholly_outside() -> None:
    """Of two words of the model's own times one is a second late, so 0.3 s do not reach it."""
    own = bench.CLASSES["own"]
    found = {own: [(1.0, 1.5, 1.0, 1.5), (3.0, 3.5, 2.0, 2.5)], bench.CLASSES["edge"]: [(5.0, 6.0, 5.0, 5.8)]}
    rows = [line.strip("| ").split(" | ") for line in bench.table(found).splitlines()]
    assert [own, "2", "66.7 %", "0.50 / 0.95 s", "0.50 / 0.95 s", "50.0 %"] in rows
    assert [bench.CLASSES["edge"], "1", "33.3 %", "0.00 / 0.00 s", "0.20 / 0.20 s", "0.0 %"] in rows
    assert not [row for row in rows if row[0] == bench.CLASSES["changed"]]


def test_a_segment_is_cut_with_half_a_second_on_each_side_as_the_tool_does() -> None:
    """The second value is where the cut starts, in seconds of the recording."""
    samples = numpy.arange(3 * bench.RATE)
    cut, origin = bench.window(samples, 1.0, 2.8)
    assert (cut[0], cut[-1], origin) == (bench.RATE // 2, 3 * bench.RATE - 1, 0.5)
