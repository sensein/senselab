"""`benchmarks/datapath/coordinator_cost.py`: the per-length table and the constant-bytes verdict."""

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pytestmark = pytest.mark.logic

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "benchmarks" / "datapath" / "coordinator_cost.py"
CONFIG = ROOT / "benchmarks" / "datapath" / "datapath.yaml"
TOLERANCE = 0.05


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("coordinator_cost", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _doc(length_s: float, payload: int, read: int, *, done: bool = True) -> dict[str, Any]:
    return {
        "length_s": length_s,
        "done": done,
        "jobs": 100,
        "per_job": {"cpu_s": 0.01, "payload_bytes": payload, "read_bytes": read},
        "rss_growth_bytes": 1 << 20,
    }


def test_bytes_within_the_tolerance_are_constant() -> None:
    """Payload and read bytes per job that move less than the tolerance across lengths are constant."""
    docs = [_doc(1, 1000, 2000), _doc(10, 1010, 2010), _doc(100, 1020, 2040)]
    found = _module().verdict(docs, TOLERANCE)
    assert found["done"] and found["constant"]


@pytest.mark.parametrize("grows", ["payload", "read"])
def test_bytes_that_grow_with_length_are_not_constant(grows: str) -> None:
    """Either measure growing past the tolerance with the recording's length fails the constant check."""
    long = _doc(100, 5000, 2000) if grows == "payload" else _doc(100, 1000, 9000)
    found = _module().verdict([_doc(1, 1000, 2000), _doc(10, 1000, 2000), long], TOLERANCE)
    assert found["done"] and not found["constant"]


def test_a_run_not_done_fails_the_verdict() -> None:
    """A length whose run did not finish leaves the verdict not done."""
    found = _module().verdict([_doc(1, 1000, 2000), _doc(10, 1000, 2000, done=False)], TOLERANCE)
    assert not found["done"]


def test_the_table_has_a_row_per_length_in_order() -> None:
    """The table lists each length once, shortest first, with its four measures."""
    table = _module().table([_doc(100, 3, 4), _doc(1, 1, 2)])
    lines = table.splitlines()
    assert len(lines) == 4
    assert lines[2].startswith("| 1 |") and lines[3].startswith("| 100 |")


def test_the_packaged_config_names_three_lengths() -> None:
    """The config gives three increasing lengths and a tolerance."""
    config = _module().load_config(CONFIG)
    assert len(config["lengths_s"]) == 3 and config["lengths_s"] == sorted(config["lengths_s"])
    assert 0 < config["constant_tolerance"] < 1
