"""Manifests built from datasets: identity from content only, binding by name, sidecars outside it."""

import io
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy
import pytest
import senselab_core.runtime.fake_backend as fake
import soundfile
from layout_tree_fixture import make_tree, write_audio
from senselab_core.kernel import prov as kprov
from senselab_core.kernel.dataset import (
    DATA_LOSS,
    Dataset,
    FileInput,
    HeldInput,
    IgnoredReason,
    InputManifest,
    ValueInput,
)
from senselab_core.kernel.dataset_profile import DatasetProfile, EntitySpec
from senselab_core.kernel.declare import BackendSpec, Env, Registry, TaskParams, TaskSpec
from senselab_core.kernel.plan import plan_hash
from senselab_core.kernel.results import Embedding
from senselab_core.kernel.wire import wire_form
from senselab_core.runtime.call import Packaged, RunConfig, TaskCall, use_packaged
from senselab_core.runtime.catalogue import Catalogue
from senselab_core.runtime.datasets import (
    EmbeddedFileChanged,
    NoRecordings,
    RecordSet,
    UnsupportedCell,
    build_manifest,
    from_frame,
    from_hf,
    from_mapping,
    from_records,
    load_dataset_profile,
    record_bind,
)
from senselab_core.runtime.envs import EnvHandle
from senselab_core.runtime.execution.run import load_plan, prepare
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.layout import LayoutDataset, layout_dataset
from senselab_core.runtime.planner import IgnoredInputs, plan, resolve
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.runtime.provenance import ProvStore
from senselab_core.testing import synth_cohort

PROFILES = Path(__file__).parents[1] / "fixtures" / "profiles"
EXIT_PROFILES = ("adult-speech-fixture", "synthetic-cohort")
HOST = HardwareInfo(cpu_count=2, memory_bytes=2**33, gpus=(), apple_silicon=False, platform="linux-x86_64")


def _manifest(root: Path) -> InputManifest:
    return build_manifest(layout_dataset(root), {"audio": "Audio"}, bind={"audio": "audio"})


def _rewrite_sample(target: Path) -> None:
    data, rate = soundfile.read(target, dtype="float32")
    data[0] += 0.25
    soundfile.write(target, data, rate, subtype="FLOAT")


@pytest.mark.logic
def test_manifest_digest_changes_with_content_only(tmp_path: Path) -> None:
    """Moving the root leaves the digest, whatever sits at the root; rewriting one sample changes it."""
    root = make_tree(tmp_path / "a")
    write_audio(root / "task-read_audio.wav", 5)
    before = _manifest(root).digest()
    moved = root.rename(tmp_path / "b")
    assert _manifest(moved).digest() == before
    _rewrite_sample(moved / "sub-02" / "ses-1" / "audio" / "sub-02_ses-1_task-read_run-1_audio.wav")
    assert _manifest(moved).digest() != before


@pytest.mark.logic
def test_in_memory_file_rows_are_stamped_from_content(tmp_path: Path) -> None:
    """A path in an in-memory row, as `Path` or text, is read for an `Audio` port: rewriting it changes the digest."""
    write_audio(tmp_path / "a.wav", 1)
    write_audio(tmp_path / "b.wav", 2)
    for ref in (tmp_path / "a.wav", str(tmp_path / "a.wav")):
        data = from_records(
            [{"id": "r", "inputs": {"audio": ref}}, {"id": "s", "inputs": {"audio": tmp_path / "b.wav"}}]
        )
        before = build_manifest(data, {"audio": "Audio"}).digest()
        _rewrite_sample(tmp_path / "a.wav")
        assert build_manifest(data, {"audio": "Audio"}).digest() != before
        write_audio(tmp_path / "a.wav", 1)


@pytest.mark.logic
def test_binding_by_name_and_override(tmp_path: Path) -> None:
    """A port binds to the input of its name; `bind` names another; a missing input names the port and the record."""
    write_audio(tmp_path / "a.wav", 1)
    write_audio(tmp_path / "b.wav", 2)
    data = from_records([{"id": "r", "inputs": {"audio": tmp_path / "a.wav", "other": tmp_path / "b.wav"}}])
    by_name = build_manifest(data, {"audio": "Audio"})
    other = build_manifest(data, {"audio": "Audio"}, bind={"audio": "other"})
    assert by_name.digest() != other.digest()
    assert by_name.rows[0].inputs["audio"] != other.rows[0].inputs["audio"]
    with pytest.raises(ValueError, match=r"no input 'speech'.*\['audio', 'other'\]"):
        build_manifest(data, {"speech": "Audio"})


@pytest.mark.logic
def test_a_single_port_binds_to_the_records_single_input(tmp_path: Path) -> None:
    """One port named for no record input reads the one input every record has, as `bind` naming it would."""
    data = layout_dataset(make_tree(tmp_path / "a"))
    assert record_bind(data, ["series"]) == {"series": "audio"}
    auto = build_manifest(data, {"series": "RegularSeries"})
    assert auto.digest() == build_manifest(data, {"series": "RegularSeries"}, bind={"series": "audio"}).digest()


@pytest.mark.parametrize(
    ("rows", "ports", "message"),
    [
        ([{"audio": 1}], ["a", "b"], r"record inputs are \['audio'\]; the unbound ports outnumber"),
        ([{"reference": 1}], ["reference", "hypothesis"], r"another port reads \['reference'\], leaving \[\]$"),
        (
            [{"audio": 1}, {"speech": 1}],
            ["series"],
            r"differ in their inputs \[\['audio'\], \['speech'\]\], sharing \[\]",
        ),
        ([{"audio": 1}, {"audio": 1, "meta": 1}], ["series"], r"sharing \['audio'\]; pass bind=\{'series': 'audio'\}$"),
        ([{"audio": 1, "other": 1}], ["audio", "series"], r"pass bind=\{'series': 'other'\}$"),
        ([{"audio": 1, "other": 1}], ["series"], r"pass bind naming one of \['audio', 'other'\]$"),
    ],
    ids=[
        "ports-outnumber-inputs",
        "input-read-by-another-port",
        "records-differ",
        "shared-fit",
        "one-fit",
        "several-fit",
    ],
)
@pytest.mark.logic
def test_an_ambiguous_binding_binds_nothing_and_names_the_cause(
    rows: list[dict[str, int]], ports: list[str], message: str
) -> None:
    """A port binds automatically only to the one input every record has and no other port reads."""
    data = from_records({"id": f"r{i}", "inputs": inputs} for i, inputs in enumerate(rows))
    with pytest.raises(ValueError, match=message):
        record_bind(data, ports)


@pytest.mark.logic
def test_sidecar_not_in_manifest_identity(tmp_path: Path) -> None:
    """Editing a sidecar changes the records and not the manifest."""
    root = make_tree(tmp_path / "a")
    before = _manifest(root).digest()
    sidecars = [r.sidecar for r in layout_dataset(root).records()]
    (root / "task-read_audio.json").write_text('{"Instruction": "other"}', encoding="utf-8")
    (root / "participants.tsv").write_text("participant_id\tage\nsub-01\t99\nsub-02\t98\n", encoding="utf-8")
    assert [r.sidecar for r in layout_dataset(root).records()] != sidecars
    assert _manifest(root).digest() == before


def _grouped() -> Dataset:
    return from_records(
        {"id": f"r{i}", "entities": {"sub": f"s{i // 4}", "task": "ab"[i % 2]}, "inputs": {"n": i}} for i in range(12)
    )


def _ids(data: Dataset) -> list[str]:
    return [r.id for r in data.records()]


@pytest.mark.logic
def test_groups_closed_under_level() -> None:
    """Groups by an entity are sorted, partition the records, never split a value, and commute with `filter`."""
    data = _grouped()
    groups = list(data.groups("sub"))
    assert [value for value, _ in groups] == ["s0", "s1", "s2"]
    assert sorted(i for _, group in groups for i in _ids(group)) == sorted(_ids(data))
    assert sum(len(_ids(group)) for _, group in groups) == len(_ids(data))
    for value, group in groups:
        assert data.entities()["sub"] == ("s0", "s1", "s2") and group.entities()["sub"] == (value,)
        assert [(v, _ids(g)) for v, g in group.groups("sub")] == [(value, _ids(group))]
        assert sorted(len(_ids(group.shard("sub", i, 3))) for i in range(3)) == [0, 0, len(_ids(group))]
    kept = {value: _ids(group.filter(task="a")) for value, group in groups}
    assert {value: _ids(group) for value, group in data.filter(task="a").groups("sub")} == kept
    assert dict(data.layers()) == {}
    with pytest.raises(ValueError, match="no entity"):
        data.groups("ses")


@pytest.mark.contract
def test_both_fixture_profiles_load() -> None:
    """Both exit profiles read; the synthetic one fits nothing and the adult one holds no fitted value."""
    adult, synthetic = (load_dataset_profile(PROFILES / name / "profile.yaml") for name in EXIT_PROFILES)
    assert (adult.name, synthetic.name) == EXIT_PROFILES
    assert adult.views["audio"].kind == synthetic.views["recording"].kind == "Audio"
    assert dict(adult.fitted) == {} and _nulls(synthetic.fitted) == [True, True, True]
    assert {s.level for s in synthetic.entities.values()} == {0, 1, 2}


def _nulls(fitted: object) -> list[bool]:
    if isinstance(fitted, Mapping):
        return [leaf for value in fitted.values() for leaf in _nulls(value)]
    return [fitted is None]


@pytest.mark.contract
def test_synthetic_has_disjoint_entities(tmp_path: Path) -> None:
    """The two profiles share no entity name or file-name key, and their datasets share none beyond the structural."""
    adult, synthetic = (load_dataset_profile(PROFILES / name / "profile.yaml") for name in EXIT_PROFILES)
    assert not set(adult.entities) & set(synthetic.entities)
    assert not {s.source for s in adult.entities.values()} & {s.source for s in synthetic.entities.values()}
    assert not set(adult.views) & set(synthetic.views) and not set(adult.sidecar) & set(synthetic.sidecar)
    mine = layout_dataset(synth_cohort.write_tree(tmp_path / "cohort"), profile=synthetic)
    theirs = layout_dataset(make_tree(tmp_path / "bids"), profile=adult)
    assert set(mine.entities()) & set(theirs.entities()) == {"datatype", "suffix", "extension"}
    assert set(mine.entities()) >= {"participant", "visit", "activity"}


@pytest.mark.contract
def test_the_synthetic_cohort_in_memory_is_its_tree(tmp_path: Path) -> None:
    """The in-memory cohort and the tree read under its profile give one manifest."""
    root = synth_cohort.write_tree(tmp_path / "cohort")
    profile = load_dataset_profile(PROFILES / "synthetic-cohort" / "profile.yaml")
    tree = build_manifest(layout_dataset(root, profile=profile), {"recording": "Audio"})
    memory = build_manifest(synth_cohort.dataset(root), {"recording": "Audio"})
    assert tree.digest() == memory.digest() and len(tree.rows) == len(list(synth_cohort.cells()))


class _Hears(TaskParams):
    """No params."""


HEAR = TaskSpec(
    name="datasets_test.hear",
    version="1",
    kind="transform",
    inputs={"audio": "Audio"},
    outputs={"heard": "json"},
    params=_Hears,
)
REGISTRY = Registry()
REGISTRY.add_task(HEAR)
REGISTRY.add_backend(
    BackendSpec(
        task=HEAR.name,
        name="fake",
        version="1",
        stack="fake",
        env=Env.host(),
        devices=("cpu",),
        batch_invariant=True,
        worker=fake.WORKER_MODULE,
        load_stub={},
    )
)


def _no_env(backend: BackendSpec, profile: ExecutionProfile, device: str) -> EnvHandle:  # noqa: ARG001 - an EnvOpener
    raise AssertionError("resolving a plan opens no env")


@pytest.mark.contract
def test_same_pipeline_runs_on_layout_and_frame(tmp_path: Path) -> None:
    """One call over a layout tree and over a frame of the same recordings resolves to the same logical plan (P-11)."""
    pandas = pytest.importorskip("pandas")
    profile = load_dataset_profile(PROFILES / "adult-speech-fixture" / "profile.yaml")
    _tree(tmp_path / "bids", linked=False)
    bids = layout_dataset(tmp_path / "bids", profile=profile)
    rows = list(bids.records())
    paths = [bids.locate(ref.path) for r in rows if isinstance(ref := r.inputs["audio"], FileInput)]
    frame = pandas.DataFrame([{"id": r.id, **r.entities, "audio": path} for r, path in zip(rows, paths, strict=True)])
    on_frame = from_frame(frame, id_column="id", entities=list(rows[0].entities))
    assert _ids(on_frame) == _ids(bids) and on_frame.entities() == bids.entities()
    call = TaskCall.model_validate({"task": HEAR.name, "inputs": {}}, context={"registry": REGISTRY})
    previous = use_packaged(Packaged(Catalogue.load("format: catalogue@2.0\nentries: []\n"), _no_env, REGISTRY))
    try:
        one, one_manifest = resolve(call, bids, config=RunConfig())
        two, two_manifest = resolve(call, on_frame, config=RunConfig())
    finally:
        use_packaged(previous)
    assert plan_hash(one) == plan_hash(two) and one_manifest.digest() == two_manifest.digest()
    assert dict(one.bind) == dict(two.bind)


@pytest.mark.logic
def test_from_mapping_is_records_by_id() -> None:
    """A mapping of id to inputs is one record per id; its `Path` values are files, any other value is a value."""
    data = from_mapping({"b": {"audio": Path("b.wav"), "n": 2}, "a": {"audio": Path("a.wav"), "n": 1}})
    assert _ids(data) == ["a", "b"]
    [first, _] = list(data.records())
    assert first.inputs["audio"] == FileInput(path="a.wav") and first.inputs["n"] == ValueInput(value=1)
    with_entities = from_mapping({"a": {"audio": "a.wav", "sub": "s0"}}, entities=["sub"])
    assert dict(next(with_entities.records()).entities) == {"sub": "s0"}
    with pytest.raises(ValueError, match="no column 'sub'"):
        from_mapping({"a": {"audio": "a.wav"}}, entities=["sub"])


@pytest.mark.logic
def test_a_row_holds_kernel_values_and_lists_of_them() -> None:
    """A kernel value, a list of them and their wire forms are held in memory; any other object names its row."""
    one, two = (Embedding(vector=numpy.full(3, i, dtype=numpy.float32), space="s") for i in (1, 2))
    rows: dict[str, dict[str, Any]] = {
        "one": {"e": one},
        "listed": {"e": [one, two]},
        "wired": {"e": [wire_form(one), wire_form(two)]},
    }
    held = {r.id: r.inputs["e"] for r in from_mapping(rows).records()}
    assert held["one"] == HeldInput(value=one)
    assert held["listed"] == held["wired"] == HeldInput(value=(one, two))
    [row] = from_records([{"id": "one", "inputs": {"e": one}}]).records()
    assert row.inputs["e"] == held["one"]
    unordered = ({one, two}, (v for v in (one, two)), numpy.array([one, two], object))
    for cell in ([one, 3], [[one], [two]], {"a": one}.values(), *unordered):
        with pytest.raises(UnsupportedCell, match="row 'r' column 'e' holds a .*, not a path"):
            from_mapping({"r": {"e": cell}})


@pytest.mark.logic
def test_from_frame_reads_rows_as_plain_values() -> None:
    """A frame's numbers and missing cells become plain JSON values, its id column the record id."""
    pandas = pytest.importorskip("pandas")
    frame = pandas.DataFrame({"key": ["x", "y"], "n": [1, 2], "score": [0.5, float("nan")], "who": ["p", "q"]})
    data = from_frame(frame, id_column="key", entities=["who"])
    first, second = list(data.records())
    assert (first.id, dict(first.entities)) == ("x", {"who": "p"})
    count = first.inputs["n"]
    assert count == ValueInput(value=1) and isinstance(count, ValueInput) and type(count.value) is int
    assert second.inputs["score"] == ValueInput(value=None)
    with pytest.raises(ValueError, match="repeat"):
        from_frame(pandas.DataFrame({"id": ["a", "a"], "n": [1, 2]}))
    with pytest.raises(ValueError, match="no column 'id'"):
        from_frame(pandas.DataFrame({"n": [1]}))


class _Rows:
    """What a `datasets.Dataset` offers: iteration over rows as mappings."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.rows)


@pytest.mark.logic
def test_from_hf_renames_columns_to_inputs_and_reads_a_profile() -> None:
    """`columns` maps each input name to its column; the profile reads entity columns; others are not read."""
    rows = _Rows([{"id": "u1", "file": "u1.wav", "speaker": "s1", "unused": object()}])
    profile = DatasetProfile(name="hf", entities={"sub": EntitySpec(source="speaker", level=0)})
    [record] = list(from_hf(rows, columns={"audio": "file"}, profile=profile).records())
    assert record.id == "u1" and dict(record.entities) == {"sub": "s1"} and list(record.inputs) == ["audio"]
    with pytest.raises(ValueError, match="no column 'path'"):
        from_hf(rows, columns={"audio": "path"})
    with pytest.raises(ValueError, match="share a name"):
        from_hf(rows, columns={"speaker": "file"}, profile=profile)


class _Decoder:
    """What recent `datasets` gives for an `Audio` cell: an object that decodes on demand."""

    def get_all_samples(self) -> object:
        raise AssertionError("never decoded")


@pytest.mark.logic
@pytest.mark.parametrize(
    "cell",
    [
        {"path": "a.wav", "array": numpy.zeros(4, dtype=numpy.float32), "sampling_rate": 16_000},
        _Decoder(),
    ],
    ids=["decoded", "decoder"],
)
def test_from_hf_refuses_a_decoded_audio_cell_naming_the_cast(cell: object) -> None:
    """A decoded or embedded `Audio` cell is a typed error naming `cast_column(..., Audio(decode=False))`."""
    with pytest.raises(
        UnsupportedCell, match=r"row 'u1' column 'audio'.*cast_column\('audio', Audio\(decode=False\)\)"
    ):
        from_hf(_Rows([{"id": "u1", "audio": cell}]), columns={"audio": "audio"})


@pytest.mark.logic
def test_empty_in_memory_sources_are_refused() -> None:
    """`from_records`, `from_mapping`, `from_frame` and `from_hf` with no rows raise `NoRecordings`, as `files` does."""
    pandas = pytest.importorskip("pandas")
    with pytest.raises(NoRecordings, match="no records"):
        from_records([])
    with pytest.raises(NoRecordings, match="no records"):
        from_records(iter([]))
    with pytest.raises(NoRecordings, match="no records"):
        from_mapping({})
    with pytest.raises(NoRecordings, match="no records"):
        from_frame(pandas.DataFrame({"id": [], "n": []}))
    with pytest.raises(NoRecordings, match="no records"):
        from_hf(_Rows([]), columns={"audio": "audio"})


@pytest.mark.logic
def test_from_hf_reads_a_not_decoded_audio_cell_as_its_path() -> None:
    """With `Audio(decode=False)` a cell is `{"path", "bytes": None}` and the record's input is that file."""
    rows = _Rows([{"id": "u1", "audio": {"path": "dir/a.wav", "bytes": None}}])
    [record] = list(from_hf(rows, columns={"audio": "audio"}).records())
    assert record.inputs["audio"] == FileInput(path="dir/a.wav")


@pytest.mark.logic
@pytest.mark.parametrize("cell", [None, float("nan"), 1.0, True, ["a"], b"a"], ids=repr)
def test_a_missing_or_non_text_entity_cell_is_refused(cell: object) -> None:
    """An entity is a string or an integer; a blank, a float or anything else names its row and column."""
    with pytest.raises(UnsupportedCell, match="row 'b' column 'who'"):
        from_mapping({"a": {"who": "p", "x": 1}, "b": {"who": cell, "x": 2}}, entities=["who"])
    kept = from_mapping({"a": {"who": 7, "x": 1}, "b": {"who": "p", "x": 2}}, entities=["who"])
    assert [r.entities["who"] for r in kept.records()] == ["7", "p"]


@pytest.mark.logic
def test_a_frame_with_a_blank_entity_cell_is_refused() -> None:
    """A participant column with a blank cell does not become a group named `None`."""
    pandas = pytest.importorskip("pandas")
    frame = pandas.DataFrame({"id": ["a", "b"], "who": ["p", None], "grp": [1.0, float("nan")]})
    with pytest.raises(UnsupportedCell, match="row 'b' column 'who'"):
        from_frame(frame, entities=["who"])
    ints = pandas.DataFrame({"id": ["a", "b"], "grp": [1, 2]})
    assert [r.entities["grp"] for r in from_frame(ints, entities=["grp"]).records()] == ["1", "2"]


@pytest.mark.contract
def test_in_memory_adapters_read_through_a_profile(tmp_path: Path) -> None:
    """One profile maps rows, a frame and Hugging Face rows alike: entity columns, sidecar key paths and views."""
    pandas = pytest.importorskip("pandas")
    profile = load_dataset_profile(PROFILES / "synthetic-cohort" / "profile.yaml")
    rows: list[dict[str, Any]] = [
        {"id": "r1", "pt": "001", "vis": 1, "act": "tone", "Gain": 0.5, "audio": "r1.wav", "note": "x"},
        {"id": "r2", "pt": "002", "vis": 2, "act": "mix", "Gain": 0.25, "audio": "r2.wav", "note": "y"},
    ]
    made = [
        from_mapping({r["id"]: {k: v for k, v in r.items() if k != "id"} for r in rows}, profile=profile),
        from_frame(pandas.DataFrame(rows), profile=profile),
        from_hf(_Rows(rows), columns={"audio": "audio", "note": "note"}, profile=profile),
    ]
    first = [[(r.id, dict(r.entities), dict(r.inputs), dict(r.sidecar)) for r in d.records()] for d in made]
    assert first[0] == first[1] == first[2]
    [(rid, entities, inputs, sidecar), _] = first[0]
    assert entities == {"participant": "001", "visit": "1", "activity": "tone"}
    assert sidecar == {"gain": 0.5} and set(inputs) == {"recording", "note"}
    assert list(made[0].entities()) == ["activity", "participant", "visit"]
    with pytest.raises(ValueError, match="not both"):
        from_mapping({}, profile=profile, entities=["pt"])
    with pytest.raises(ValueError, match="no column 'pt'"):
        from_mapping({"x": {"vis": 1}}, profile=profile)


@pytest.mark.logic
def test_pandas_and_datasets_are_not_imported_by_the_adapters() -> None:
    """Importing the adapters loads neither pandas nor `datasets`."""
    code = (
        "import sys, senselab_core.runtime.datasets, senselab_core.runtime.layout\n"
        "sys.exit(int('pandas' in sys.modules or 'datasets' in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


@pytest.fixture
def packaged() -> Iterator[None]:
    """This module's registry and an empty catalogue for the length of a test."""
    previous = use_packaged(Packaged(Catalogue.load("format: catalogue@2.0\nentries: []\n"), _no_env, REGISTRY))
    yield
    use_packaged(previous)


def _tree(root: Path, *, linked: bool) -> LayoutDataset:
    """Return the dataset of `make_tree`'s tree (`stray.wav` is ignored), with a link out of the root if `linked`."""
    make_tree(root)
    if linked:
        os.symlink(root.parent, root / "sub-09")
    return layout_dataset(root)


def _linked_tree(tmp_path: Path) -> LayoutDataset:
    return _tree(tmp_path / "bids", linked=True)


def _unlinked_copy(tmp_path: Path, *, stray: bool = True) -> LayoutDataset:
    """Return the dataset of `_linked_tree`'s tree copied without its link, and without `stray.wav` unless `stray`."""
    shutil.copytree(tmp_path / "bids", tmp_path / "clean", symlinks=True)
    (tmp_path / "clean" / "sub-09").unlink()
    if not stray:
        (tmp_path / "clean" / "stray.wav").unlink()
    return layout_dataset(tmp_path / "clean")


LINKED = {"outside-layout": ("stray.wav",), "symlink-out-of-root": ("sub-09",)}


def _call() -> TaskCall:
    return TaskCall.model_validate({"task": HEAR.name, "inputs": {}}, context={"registry": REGISTRY})


@pytest.mark.contract
def test_ignored_survives_filter_shard_and_groups(tmp_path: Path) -> None:
    """A dataset cut by `filter`, `shard` or `groups` still holds the files its tree did not read."""
    data = _linked_tree(tmp_path)
    assert dict(data.ignored) == LINKED
    cut = [data.filter(sub="01"), data.shard("sub", 0, 2), *(group for _, group in data.groups("sub"))]
    assert [dict(c.ignored) for c in cut] == [dict(data.ignored)] * len(cut)
    assert dict(RecordSet([]).ignored) == {}


@pytest.mark.contract
def test_possible_data_loss_is_refused_unless_acknowledged(tmp_path: Path, packaged: None) -> None:  # noqa: ARG001
    """A link out of the root is refused, naming it and not the stray file; acknowledged, the plan keeps its hash."""
    data = _linked_tree(tmp_path)
    for refused in (data, data.filter(sub="01"), next(iter(data.groups("sub")))[1]):
        with pytest.raises(IgnoredInputs, match=r"symlink-out-of-root: sub-09") as raised:
            plan(_call(), refused, hardware=HOST)
        assert "stray.wav" not in str(raised.value)
    acknowledged = plan(_call(), data, hardware=HOST, allow_ignored=True)
    assert dict(acknowledged.ignored) == LINKED
    assert acknowledged.hash == plan(_call(), _unlinked_copy(tmp_path), hardware=HOST).hash
    text = acknowledged.explain()
    assert "symlink-out-of-root: sub-09" in text and "outside-layout: stray.wav" in text
    assert "sub-09" not in str(acknowledged.manifest.model_dump(mode="json"))


@pytest.mark.contract
@pytest.mark.parametrize("reason", sorted(DATA_LOSS))
def test_each_data_loss_reason_is_refused(tmp_path: Path, packaged: None, reason: IgnoredReason) -> None:  # noqa: ARG001
    """`symlink-out-of-root`, `unreadable` and `caseless-collision` each refuse a plan."""
    clean = _tree(tmp_path / "bids", linked=False)
    data = RecordSet(list(clean.records()), Path(clean.locate("")), {reason: ("x",)})
    with pytest.raises(IgnoredInputs, match=f"{reason}: x"):
        plan(_call(), data, hardware=HOST)
    assert plan(_call(), data, hardware=HOST, allow_ignored=True).ignored == {reason: ("x",)}


@pytest.mark.contract
def test_files_that_are_not_data_are_reported_not_refused(tmp_path: Path, packaged: None) -> None:  # noqa: ARG001
    """A stray, mismatched or derivative file is listed by `explain` and kept in the plan, and does not refuse it."""
    root = tmp_path / "bids"
    _tree(root, linked=False)
    for name in ("sub-02/audio/sub-03_task-x_audio.wav", "derivatives/p/sub-01/audio/sub-01_task-x_audio.wav"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"")
    data = layout_dataset(root)
    assert sorted(data.ignored) == ["derivative", "entity-mismatch", "outside-layout"]
    placed = plan(_call(), data, hardware=HOST)
    assert dict(placed.ignored) == dict(data.ignored)
    assert all(path in placed.explain() for paths in data.ignored.values() for path in paths)


@pytest.mark.contract
def test_acknowledged_ignored_files_are_in_the_runs_provenance(tmp_path: Path, packaged: None) -> None:  # noqa: ARG001
    """The run records each ignored path and reason: in its provenance, and in the plan it can be resumed from."""
    placed = plan(_call(), _linked_tree(tmp_path), hardware=HOST, allow_ignored=True)
    run_dir = tmp_path / "run"
    prepare(placed, run_dir, tmp_path / "store", tmp_path / "pool")
    [activity] = [a for a in ProvStore.read(run_dir).activities() if "senselab:IgnoredInputs" in a.types()]
    assert kprov.literal_value(activity.node()["senselab:ignored"]) == {k: list(v) for k, v in LINKED.items()}
    assert dict(load_plan(run_dir).ignored) == LINKED
    again = tmp_path / "again"
    prepare(plan(_call(), _unlinked_copy(tmp_path, stray=False), hardware=HOST), again, tmp_path / "s", tmp_path / "p")
    assert not [a for a in ProvStore.read(again).activities() if "senselab:IgnoredInputs" in a.types()]


@pytest.mark.contract
def test_a_later_attempt_records_its_own_ignored_files(tmp_path: Path, packaged: None) -> None:  # noqa: ARG001
    """A rerun of one plan hash with another ignored set reads back that set, in the plan and in `explain`."""
    root = tmp_path / "bids"
    make_tree(root)
    run_dir, args = tmp_path / "run", (tmp_path / "store", tmp_path / "pool")
    first = plan(_call(), layout_dataset(root), hardware=HOST)
    prepare(first, run_dir, *args)
    assert dict(load_plan(run_dir).ignored) == {"outside-layout": ("stray.wav",)}
    os.symlink(tmp_path, root / "sub-09")
    second = plan(_call(), layout_dataset(root), hardware=HOST, allow_ignored=True)
    assert second.hash == first.hash
    prepare(second, run_dir, *args)
    loaded = load_plan(run_dir)
    assert dict(loaded.ignored) == LINKED
    assert "symlink-out-of-root: sub-09" in loaded.explain()
    (root / "sub-09").unlink()
    prepare(plan(_call(), layout_dataset(root), hardware=HOST), run_dir, *args)
    assert dict(load_plan(run_dir).ignored) == {"outside-layout": ("stray.wav",)}


def _wav_bytes(seed: int) -> bytes:
    buffer = io.BytesIO()
    samples = numpy.random.default_rng(seed).uniform(-0.5, 0.5, 80).astype(numpy.float32)
    soundfile.write(buffer, samples, 8000, subtype="PCM_16", format="WAV")
    return buffer.getvalue()


@pytest.mark.logic
def test_from_hf_writes_embedded_audio_bytes_to_files_named_by_content(tmp_path: Path) -> None:
    """The Hub cell `{"path", "bytes"}` becomes a file input under `embedded`, once per content, readable as audio."""
    one, other = _wav_bytes(1), _wav_bytes(2)
    rows = _Rows([{"id": f"u{i}", "audio": {"path": f"{i}.wav", "bytes": b}} for i, b in enumerate((one, other, one))])
    data = from_hf(rows, columns={"audio": "audio"}, embedded=tmp_path / "audio")
    paths = [r.inputs["audio"].path for r in data.records() if isinstance(r.inputs["audio"], FileInput)]
    assert len(paths) == 3 and paths[0] == paths[2] != paths[1]
    assert sorted(p.name for p in (tmp_path / "audio").iterdir()) == sorted(Path(p).name for p in paths[:2])
    assert Path(paths[0]).read_bytes() == one
    manifest = build_manifest(data, {"audio": "Audio"})
    assert manifest.rows[0].inputs == manifest.rows[2].inputs != manifest.rows[1].inputs


@pytest.mark.logic
def test_embedded_audio_bytes_without_a_directory_name_their_cause() -> None:
    """Embedded bytes with nowhere to go are refused saying so, not by naming a cast that is already done."""
    rows = _Rows([{"id": "u1", "audio": {"path": "a.wav", "bytes": _wav_bytes(1)}}])
    with pytest.raises(UnsupportedCell, match=r"embedded audio bytes.*embedded=") as raised:
        from_hf(rows, columns={"audio": "audio"})
    assert "cast_column" not in str(raised.value)
    with pytest.raises(UnsupportedCell, match="embedded audio bytes"):
        from_mapping({"u1": {"audio": {"path": None, "bytes": b"RIFF"}}})


@pytest.mark.logic
@pytest.mark.parametrize("missing", [None, float("nan"), 1.5], ids=repr)
def test_a_missing_or_non_text_record_id_is_refused(missing: object) -> None:
    """A blank id is not the record `"nan"` or `"None"`; it names its row and the id column."""
    pandas = pytest.importorskip("pandas")
    with pytest.raises(UnsupportedCell, match="row '#1' column 'id'"):
        from_frame(pandas.DataFrame({"id": ["a", missing], "n": [1, 2]}))
    with pytest.raises(UnsupportedCell, match="row '#1' column 'id'"):
        from_hf(_Rows([{"id": "a", "f": "a.wav"}, {"id": missing, "f": "b.wav"}]), columns={"audio": "f"})
    assert [r.id for r in from_frame(pandas.DataFrame({"id": [7, 8], "n": [1, 2]})).records()] == ["7", "8"]


@pytest.mark.logic
def test_a_content_named_file_that_no_longer_holds_its_content_is_refused(tmp_path: Path) -> None:
    """Rows read again after the file named by their content was overwritten name that file in a typed error."""
    rows = _Rows([{"id": "u1", "audio": {"path": "a.wav", "bytes": _wav_bytes(1)}}])
    from_hf(rows, columns={"audio": "audio"}, embedded=tmp_path)
    [written] = list(tmp_path.iterdir())
    written.write_bytes(_wav_bytes(2))
    with pytest.raises(EmbeddedFileChanged, match=written.name):
        from_hf(rows, columns={"audio": "audio"}, embedded=tmp_path)
    written.write_bytes(_wav_bytes(1))
    assert len(list(from_hf(rows, columns={"audio": "audio"}, embedded=tmp_path).records())) == 1
