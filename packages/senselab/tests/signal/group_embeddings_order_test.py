"""The rows of `signal.group_embeddings` in a pipeline that groups over records: which row is which recording."""

import platform
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy
import pytest
import soundfile
from senselab._api.call import ConfiguredTask
from senselab_core.kernel.dataset import Dataset
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.embedding_groups import EmbeddingGroups
from senselab_core.kernel.pipeline import Gathered, Port
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.results import ResultSet
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

pytestmark = pytest.mark.contract

TOYS = Registry()
for _name in ("signal.windows", "signal.crop", "signal.group_embeddings"):
    TOYS.add_task(REGISTRY.spec(_name))
    TOYS.add_backend(next(b for b in REGISTRY.backends(_name) if b.name == "numpy"))
TOYS.add_task(
    TaskSpec(
        name="order_test.embed",
        version="1",
        kind="transform",
        inputs={"audio": "Audio"},
        outputs={"embedding": "Embedding"},
        params=TaskParams,
    )
)
TOYS.add_backend(
    BackendSpec(
        task="order_test.embed",
        name="level",
        version="1",
        stack="one",
        env=Env.host(),
        devices=("cpu",),
        batch_invariant=True,
        worker="level_embedding_fixture",
        load_stub={},
    )
)
LEVELS = {"rec10": (0.1, 1.0), "rec2": (1.0, 0.1), "rec1": (0.1, 0.1)}
"""The level of each half of each recording, in the order of the dataset, which is not the order of the ids."""
BY_ID = sorted(LEVELS)


class Embed(ConfiguredTask):
    """`order_test.embed`."""

    name = "order_test.embed"
    registry = TOYS

    def __init__(self) -> None:
        """Configure with nothing."""
        super().__init__(None, {}, None)


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(sys.executable, platform.python_version(), "1" * 64, "2" * 64, None)


@pytest.fixture
def recordings(tmp_path: Path) -> Iterator[Dataset]:
    """The recordings of one family, on an executor that reads the toy registry."""
    for name, halves in LEVELS.items():
        soundfile.write(tmp_path / f"{name}.wav", numpy.repeat(halves, 8000), 16000, subtype="FLOAT")
    previous = use_packaged(Packaged(Catalogue(entries=()), _this_interpreter, TOYS, mit_lock_records))
    with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path / "store"):
        yield sl.Dataset.from_records(
            {"id": name, "entities": {"family": "f1"}, "inputs": {"audio": str(tmp_path / f"{name}.wav")}}
            for name in LEVELS
        )
    use_packaged(previous)


def _grouped(pipeline: sl.Pipeline, embeddings: Port | Gathered, **outputs: Port) -> None:
    grouped = pipeline.add(
        sl.signal.GroupEmbeddings(band=(0.8, 0.9), min_group_fraction=0.0), embeddings=embeddings, over="family"
    )
    pipeline.output(groups=grouped.out.groups, **outputs)


def _held(value: object) -> object:
    assert isinstance(value, Mapping)
    return from_wire_form(value)


def _starts(value: object) -> list[int]:
    held = _held(value)
    assert isinstance(held, Intervals)
    return [int(start) for start in held.start_ns]


def _labels(results: ResultSet) -> tuple[str | None, ...]:
    [(group, output)] = results.groups["family"]
    assert list(group.records) == BY_ID
    held = _held(results.outputs("groups")["f1"])
    assert isinstance(held, EmbeddingGroups)
    return held.label


def test_the_rows_of_one_embedding_per_recording_are_in_the_order_of_the_record_ids(recordings: Dataset) -> None:
    """The row of a recording is its place among the group's records."""
    pipeline = sl.Pipeline("recordings", registry=TOYS)
    audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
    _grouped(pipeline, pipeline.add(Embed(), audio=audio).out.embedding)
    label = _labels(sl.run(pipeline, recordings))
    assert dict(zip(BY_ID, label, strict=True)) == {"rec1": "P0", "rec10": "P0", "rec2": "P1"}


def test_the_rows_of_several_embeddings_per_recording_are_in_the_order_of_the_clips(recordings: Dataset) -> None:
    """Record by record in the order of the ids, and within each in the order of the extents of `signal.crop`."""
    pipeline = sl.Pipeline("turns", registry=TOYS)
    audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
    windows = pipeline.add(sl.signal.Windows(length_s=0.5), series=audio)
    clips = pipeline.add(sl.signal.Crop(), series=audio, spans=windows.out.windows)
    embedded = pipeline.add(Embed(), audio=pipeline.map(clips.out.clips))
    _grouped(pipeline, pipeline.gather(embedded.out.embedding), extents=clips.out.extents)
    results = sl.run(pipeline, recordings)
    label = _labels(results)
    extents = results.outputs("extents")
    turns = [(name, start) for name in BY_ID for start in _starts(extents[name])]
    level = [LEVELS[name][int(start > 0)] for name, start in turns]
    assert level == [0.1, 0.1, 0.1, 1.0, 1.0, 0.1]
    assert label == tuple("P0" if x == 0.1 else "P1" for x in level)
