"""Tasks that go by the position of a recording in the list, over the records of a person: which record is where."""

import platform
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy
import pytest
import soundfile
from senselab_core.kernel.dataset import Dataset
from senselab_core.kernel.declare import REGISTRY, BackendSpec
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.results import ResultSet
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

pytestmark = pytest.mark.contract

TAKES = {"take1": 0.125, "take2": 0.25, "take10": 0.5}
"""The level of each take of the person p1, in the order they were recorded and are given."""
BY_ID = ("take1", "take10", "take2")
SAMPLES = 160
"""The samples of each take, 10 ms at 16 kHz."""


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)


@pytest.fixture
def takes(tmp_path: Path) -> Iterator[Dataset]:
    """The takes of one person, on this tree's workers and a store of its own."""
    for name, level in TAKES.items():
        soundfile.write(tmp_path / f"{name}.wav", numpy.full(SAMPLES, level), 16_000, subtype="PCM_16")
    previous = use_packaged(Packaged(Catalogue(entries=()), _this_interpreter, REGISTRY, mit_lock_records))
    with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path / "store"):
        yield sl.Dataset.from_records(
            {"id": name, "entities": {"person": "p1"}, "inputs": {"audio": str(tmp_path / f"{name}.wav")}}
            for name in TAKES
        )
    use_packaged(previous)


def _over_a_person(task: sl.signal.Concatenate, takes: Dataset) -> ResultSet:
    pipeline = sl.Pipeline("takes")
    audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
    mono = pipeline.add(sl.signal.Channels(op="mean"), series=audio)
    made = pipeline.add(task, series=mono.out.channels, over="person")
    pipeline.output(**{port: getattr(made.out, port) for port in task.spec.outputs})
    results = sl.run(pipeline, takes)
    [(group, _)] = results.groups["person"]
    assert group.records == BY_ID
    return results


def _of_p1(results: ResultSet, port: str) -> object:
    held = results.outputs(port)["p1"]
    assert isinstance(held, Mapping)
    return from_wire_form(held)


def test_a_join_over_a_person_is_in_the_order_of_the_ids_as_text(takes: Dataset) -> None:
    """`take10` comes before `take2`; `group.records[label]` is the recording of an extent."""
    results = _over_a_person(sl.signal.Concatenate(), takes)
    joined, extents = _of_p1(results, "joined"), _of_p1(results, "extents")
    assert isinstance(joined, Audio) and isinstance(extents, Intervals)
    assert joined.read()[0, ::SAMPLES].tolist() == [TAKES[name] for name in BY_ID]
    [(group, _)] = results.groups["person"]
    assert [group.records[int(label)] for label in extents.label] == list(BY_ID)
