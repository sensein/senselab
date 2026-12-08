"""`benchmarks/scale/one_load.py`: the pool facts of a run are read from the entries its results name."""

import importlib.util
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from senselab_core.kernel.dataset import Record
from senselab_core.runtime.execution.executor import EntryAddress
from senselab_core.runtime.execution.run import NotRun, Output

pytestmark = pytest.mark.logic

SCRIPT = Path(__file__).resolve().parents[4] / "benchmarks" / "scale" / "one_load.py"
ENTRY = EntryAddress(checksum="python-" + "1" * 64, fingerprint="2" * 64)
FACTS = {"scheme": "pool-facts@1", "worker": "w", "class": "gpu", "residency": [{"key": "k", "state": "cold"}]}


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("one_load", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Store:
    """A store whose every entry records `FACTS`; it notes the entries read and the outputs asked."""

    path = "store"

    def __init__(self) -> None:
        self.reads: list[tuple[Any, Any]] = []

    def read(self, ref: Any, task: None, *, outputs: Any = None) -> SimpleNamespace:  # noqa: ANN401 - pydra's read
        self.reads.append((ref, outputs))
        return SimpleNamespace(context={"pool": FACTS})


class _Run:
    """A run whose results are `given`, read from `store`."""

    def __init__(self, given: list[object]) -> None:
        self.given, self.held = given, _Store()

    def results(self) -> Iterator[tuple[Record, object]]:
        return ((Record(id=f"r{i}", entities={}), g) for i, g in enumerate(self.given))

    def store(self) -> _Store:
        return self.held


def test_the_facts_are_read_from_the_entries_a_result_names() -> None:
    """A result names its entry (`Output.entries`), whose context alone is read; a run's not-run records add none."""
    run = _Run([Output({"embedding": 1}, {"embedding": ENTRY}, {"embedding": "i"}), NotRun("pending")])
    assert _module()._facts(run) == [FACTS]
    [(ref, outputs)] = run.held.reads
    assert (ref.fingerprint, outputs) == (ENTRY.fingerprint, ())


def test_a_result_of_another_type_is_refused() -> None:
    """A result that is neither an output, a fault nor a not-run fails the check instead of counting nothing."""
    with pytest.raises(TypeError, match="dict"):
        _module()._facts(_Run([{"keys": {"embedding": "k"}}]))
