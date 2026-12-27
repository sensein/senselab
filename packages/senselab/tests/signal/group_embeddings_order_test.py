"""The rows of `signal.group_embeddings` in a pipeline that groups over records: which row is which recording."""

import platform
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy
import pytest
import soundfile
from level_rows_fixture import UNAVAILABLE, UNREADABLE
from senselab._api.call import ConfiguredTask
from senselab_core.kernel.absent import Absent
from senselab_core.kernel.dataset import Dataset
from senselab_core.kernel.declare import REGISTRY, BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.embedding_groups import EmbeddingGroups
from senselab_core.kernel.pipeline import Gathered, PipelineError, Port
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.wire import from_wire_form
from senselab_core.runtime.call import Packaged, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.results import Group, ResultSet
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.interpreter import source_tree_python
from senselab_core.testing.workers import mit_lock_records

import senselab as sl

pytestmark = pytest.mark.contract

TOYS = Registry()
for _name in ("signal.windows", "signal.crop", "signal.group_embeddings"):
    TOYS.add_task(REGISTRY.spec(_name))
    TOYS.add_backend(next(b for b in REGISTRY.backends(_name) if b.name == "numpy"))
AUDIO = {"audio": "Audio"}
for _task, _inputs, _outputs, _worker in (
    ("order_test.embed", AUDIO, {"embedding": "Embedding"}, "level_embedding_fixture"),
    ("order_test.embed_rows", AUDIO, {"embeddings": "EmbeddingRows"}, "level_rows_fixture"),
    ("order_test.turns", {**AUDIO, "windows": "Intervals"}, {"turns": "Intervals"}, "level_turns_fixture"),
):
    TOYS.add_task(
        TaskSpec(name=_task, version="1", kind="transform", inputs=_inputs, outputs=_outputs, params=TaskParams)
    )
    TOYS.add_backend(
        BackendSpec(
            task=_task,
            name="level",
            version="1",
            stack="one",
            env=Env.host(),
            devices=("cpu",),
            batch_invariant=True,
            worker=_worker,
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


class EmbedRows(Embed):
    """`order_test.embed_rows`."""

    name = "order_test.embed_rows"


class Turns(Embed):
    """`order_test.turns`."""

    name = "order_test.turns"


def _this_interpreter(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    return EnvHandle(source_tree_python(), platform.python_version(), "1" * 64, "2" * 64, None)


def _family(directory: Path, levels: Mapping[str, tuple[float, ...]]) -> Dataset:
    """A recording for each of `levels`, half a second at each level, all of the family f1."""
    for name, halves in levels.items():
        soundfile.write(directory / f"{name}.wav", numpy.repeat(halves, 8000), 16000, subtype="FLOAT")
    return sl.Dataset.from_records(
        {"id": name, "entities": {"family": "f1"}, "inputs": {"audio": str(directory / f"{name}.wav")}}
        for name in levels
    )


@pytest.fixture
def recordings(tmp_path: Path) -> Iterator[Dataset]:
    """The recordings of one family, on an executor that reads the toy registry."""
    previous = use_packaged(Packaged(Catalogue(entries=()), _this_interpreter, TOYS, mit_lock_records))
    with sl.use(execution=ExecutionProfile.load("laptop", {"devices": ["cpu"]}), store=tmp_path / "store"):
        yield _family(tmp_path, LEVELS)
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


def _found(results: ResultSet) -> tuple[Group, EmbeddingGroups]:
    [(group, _)] = results.groups["family"]
    held = _held(results.outputs("groups")["f1"])
    assert isinstance(held, EmbeddingGroups)
    return group, held


def _labels(results: ResultSet) -> tuple[str | None, ...]:
    group, held = _found(results)
    assert list(group.records) == BY_ID
    assert held.source.tolist() == list(range(len(held.label))) and not held.row.any()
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


def test_the_rows_of_each_recordings_matrix_name_their_recording_and_row(recordings: Dataset, tmp_path: Path) -> None:
    """A row without an embedding, and a recording without any, move no other; the lineage has a step per recording."""
    levels = {"rec10": (0.1, 0.0, 1.0), "rec2": (0.0, 1.0, 0.1), "rec1": (0.0, 0.0), "rec3": (1.0,)}
    pipeline = sl.Pipeline("rows", registry=TOYS)
    audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
    _grouped(pipeline, pipeline.add(EmbedRows(), audio=audio).out.embeddings)
    results = sl.run(pipeline, _family(tmp_path, levels))
    family, held = _found(results)
    named = [(family.records[source], row) for source, row in zip(held.source, held.row, strict=True)]
    assert named == [("rec10", 0), ("rec10", 2), ("rec2", 1), ("rec2", 2), ("rec3", 0)]
    level = [levels[name][row] for name, row in named]
    assert held.label == tuple("P0" if x == 0.1 else "P1" for x in level)
    assert len(results.lineage("groups", "f1").nodes) >= 1 + len(levels)


def _rows_pipeline() -> sl.Pipeline:
    pipeline = sl.Pipeline("family", registry=TOYS)
    audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
    _grouped(pipeline, pipeline.add(EmbedRows(), audio=audio).out.embeddings)
    return pipeline


def test_an_absent_recording_is_named_and_never_gives_its_name_to_the_next(recordings: Dataset, tmp_path: Path) -> None:
    """The others are grouped, also when read back from the store. A `drop` would name v3's rows v2: not wired."""
    family = _family(tmp_path, {"v1": (0.1, 0.0), "v2": (UNREADABLE,), "v3": (0.0, 1.0)})
    for _ in range(2):
        results = sl.run(_rows_pipeline(), family)
        held_by, held = _found(results)
        places = zip(held.source, held.row, held.label, strict=True)
        assert [(held_by.records[source], row, label) for source, row, label in places] == [
            ("v1", 0, "P0"),
            ("v3", 1, "P1"),
        ]
        assert [held_by.records[source] for source in held.absent_source] == ["v2"]
        assert held.absent_cause == ("unreadable",) and not results.failures
    dropping = sl.Pipeline("dropped", registry=TOYS)
    with pytest.raises(PipelineError, match="takes the absent value itself"):
        dropping.add(
            sl.signal.GroupEmbeddings(band=(0.8, 0.9)),
            embeddings=dropping.input("recordings", "list[EmbeddingRows]", absent="drop"),
        )


def test_a_recording_the_run_could_not_embed_now_is_not_left_out(recordings: Dataset, tmp_path: Path) -> None:
    """The group is that absence of the environment, which is made again and never served from the store."""
    family = _family(tmp_path, {"v1": (0.1,), "v2": (UNAVAILABLE,), "v3": (1.0,)})
    made = []
    for _ in range(2):
        results = sl.run(_rows_pipeline(), family)
        held = _held(results.outputs("groups")["f1"])
        assert isinstance(held, Absent) and (held.cause_class, held.cause) == ("environment", "resource-unavailable")
        made.append(results.lineage("groups", "f1").nodes)
    assert made[0] != made[1]


def _turns_pipeline() -> sl.Pipeline:
    """Embed each half second of each recording that has turns, and group those of a family."""
    pipeline = sl.Pipeline("turns", registry=TOYS)
    audio = pipeline.map(pipeline.input("audio", "list[Audio]"))
    windows = pipeline.add(sl.signal.Windows(length_s=0.5), series=audio)
    turns = pipeline.add(Turns(), audio=audio, windows=windows.out.windows)
    clips = pipeline.add(sl.signal.Crop(), series=audio, spans=turns.out.turns)
    embedded = pipeline.add(Embed(), audio=pipeline.map(clips.out.clips))
    _grouped(pipeline, pipeline.gather(embedded.out.embedding))
    return pipeline


@pytest.mark.parametrize("at", [0, 1, 2])
def test_a_recording_without_turns_keeps_a_place_among_the_embeddings(
    recordings: Dataset, tmp_path: Path, at: int
) -> None:
    """First, in the middle or last: each place leads back to its recording and turn, also when read from the store."""
    levels: list[tuple[float, ...]] = [(0.1, 1.0), (1.0, 0.1)]
    levels.insert(at, (UNREADABLE,))
    named = {f"v{i}": held for i, held in enumerate(levels)}
    places = [(name, x) for name, held in named.items() for x in held]
    for _ in range(2):
        results = sl.run(_turns_pipeline(), _family(tmp_path, named))
        _, held = _found(results)
        found = [places[source][1] for source in held.source]
        assert found == [0.1, 1.0, 1.0, 0.1] and held.label == ("P0", "P1", "P1", "P0")
        assert [places[source] for source in held.absent_source] == [(f"v{at}", UNREADABLE)]
        assert held.absent_cause == ("unreadable",) and not results.failures


def test_a_family_in_which_no_recording_has_turns_is_that_absence(recordings: Dataset, tmp_path: Path) -> None:
    """Nothing can be grouped, and the cause says so."""
    results = sl.run(_turns_pipeline(), _family(tmp_path, {"v1": (UNREADABLE,), "v2": (UNREADABLE,)}))
    held = _held(results.outputs("groups")["f1"])
    assert isinstance(held, Absent) and held.cause == "unreadable"


def test_turns_the_run_could_not_make_now_are_the_family_s_absence(recordings: Dataset, tmp_path: Path) -> None:
    """The group is the absence of the environment, never a result over the others."""
    results = sl.run(_turns_pipeline(), _family(tmp_path, {"v1": (0.1,), "v2": (UNAVAILABLE,), "v3": (1.0,)}))
    held = _held(results.outputs("groups")["f1"])
    assert isinstance(held, Absent) and (held.cause_class, held.cause) == ("environment", "resource-unavailable")
