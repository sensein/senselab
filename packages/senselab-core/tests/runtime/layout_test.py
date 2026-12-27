"""The layout adapter: entities, sidecars, ignored files, collisions and links."""

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from layout_tree_fixture import make_tree, write_audio
from senselab_core.kernel.dataset_profile import DatasetProfile
from senselab_core.runtime.datasets import NoRecordings, load_dataset_profile
from senselab_core.runtime.layout import LayoutDataset, LayoutError, layout_dataset
from senselab_core.testing import synth_cohort

PROFILES = Path(__file__).parents[1] / "fixtures" / "profiles"
SYNTHETIC = PROFILES / "synthetic-cohort" / "profile.yaml"
GOOD = "sub-01/ses-1/audio/sub-01_ses-1_task-read_run-1_audio.wav"


def _touch(root: Path, *relatives: str) -> None:
    for relative in relatives:
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(b"")


def _all_ignored(data: LayoutDataset) -> list[str]:
    return sorted(path for paths in data.ignored.values() for path in paths)


@pytest.mark.logic
def test_layout_entities_parsed_once(tmp_path: Path) -> None:
    """Entities come from the file name; datatype and suffix from the path; the sidecar nests, nearer winning."""
    data = layout_dataset(make_tree(tmp_path / "bids"))
    records = {r.id: r for r in data.records()}
    first = records["sub-01/ses-1/audio/sub-01_ses-1_task-read_run-1_audio.wav"]
    assert dict(first.entities) == {
        "sub": "01",
        "ses": "1",
        "task": "read",
        "run": "1",
        "datatype": "audio",
        "suffix": "audio",
        "extension": ".wav",
    }
    assert list(first.inputs) == ["audio"]
    assert dict(first.sidecar) == {"age": "30", "Instruction": "read", "Gain": 2}
    other = records["sub-01/ses-1/audio/sub-01_ses-1_task-read_run-2_audio.wav"]
    assert other.sidecar["Gain"] == 1
    assert data.entities()["sub"] == ("01", "02")
    assert len(list(data.filter(sub="01", run=["1"]).records())) == 2


@pytest.mark.logic
def test_layout_ignores_files_outside_the_layout(tmp_path: Path) -> None:
    """An audio file outside the layout is skipped and counted; a text file is not read."""
    data = layout_dataset(make_tree(tmp_path / "bids"))
    assert isinstance(data, LayoutDataset)
    assert dict(data.ignored) == {"outside-layout": ("stray.wav",)}
    assert len(list(data.records())) == 4


@pytest.mark.logic
def test_a_layout_without_a_record_is_refused(tmp_path: Path) -> None:
    """The error counts the files left out by reason and names `Dataset.files` for a plain folder."""
    _touch(tmp_path, "a.wav", "day1/b.wav")
    with pytest.raises(NoRecordings, match=r"2 outside-layout.*Dataset\.files"):
        layout_dataset(tmp_path)
    with pytest.raises(NoRecordings):
        layout_dataset(make_tree(tmp_path / "bids"), suffix="other")


def _listing(monkeypatch: pytest.MonkeyPatch, root: Path, names: list[str]) -> None:
    """Make the walk of `root` report one `sub-01/audio` directory holding `names`."""
    resolved = root.resolve()

    def walk(top: Path, **_: object) -> Iterator[tuple[str, list[str], list[str]]]:
        yield str(resolved), ["sub-01"], []
        yield str(resolved / "sub-01"), ["audio"], []
        yield str(resolved / "sub-01" / "audio"), [], names

    monkeypatch.setattr(os, "walk", walk)


@pytest.mark.logic
@pytest.mark.parametrize(
    "names",
    [
        ["sub-01_task-a_audio.wav", "SUB-01_task-a_audio.wav"],
        ["sub-01_task-caf\u00e9_audio.wav", "sub-01_task-cafe\u0301_audio.wav"],
    ],
)
def test_layout_caseless_collision_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: list[str]) -> None:
    """Names differing only in case or Unicode form are both ignored, on any file system; neither is preferred."""
    _touch(tmp_path, "sub-01/audio/sub-01_task-b_audio.wav")
    _listing(monkeypatch, tmp_path, [*names, "sub-01_task-b_audio.wav"])
    data = layout_dataset(tmp_path)
    assert isinstance(data, LayoutDataset)
    assert [r.id for r in data.records()] == ["sub-01/audio/sub-01_task-b_audio.wav"]
    assert data.ignored["caseless-collision"] == tuple(sorted(f"sub-01/audio/{n}" for n in names))


@pytest.mark.logic
def test_layout_symlink_out_of_root_ignored(tmp_path: Path) -> None:
    """An audio file or directory linked from outside the root is not read and is counted, not refused."""
    root = make_tree(tmp_path / "bids")
    outside = tmp_path / "outside.wav"
    write_audio(outside, 7)
    os.symlink(outside, root / "sub-02" / "ses-1" / "audio" / "sub-02_ses-1_task-b_audio.wav")
    os.symlink(tmp_path, root / "sub-03")
    data = layout_dataset(root)
    assert isinstance(data, LayoutDataset)
    assert data.ignored["symlink-out-of-root"] == ("sub-02/ses-1/audio/sub-02_ses-1_task-b_audio.wav", "sub-03")
    assert len(list(data.records())) == 4


@pytest.mark.logic
def test_layout_looping_or_dangling_link_ignored(tmp_path: Path) -> None:
    """A link to itself or to nothing is not read and is counted as unreadable."""
    root = make_tree(tmp_path / "bids")
    link = root / "sub-02" / "ses-1" / "audio" / "sub-02_ses-1_task-b_audio.wav"
    os.symlink(link.name, link)
    one = layout_dataset(root)
    link.unlink()
    os.symlink("missing.wav", link)
    two = layout_dataset(root)
    assert isinstance(one, LayoutDataset) and isinstance(two, LayoutDataset)
    assert one.ignored["unreadable"] == two.ignored["unreadable"] == (link.relative_to(root).as_posix(),)
    assert len(list(two.records())) == 4


@pytest.mark.logic
def test_layout_reads_the_raw_tree_only(tmp_path: Path) -> None:
    """Derivatives, sourcedata and dot directories are not records, and a link out of one does not refuse the tree."""
    root = make_tree(tmp_path / "bids")
    write_audio(root / "derivatives" / "p" / "sub-01" / "audio" / "sub-01_desc-x_audio.wav", 11)
    write_audio(root / ".hidden" / "sub-01" / "audio" / "sub-01_task-h_audio.wav", 12)
    os.symlink(tmp_path, root / "derivatives" / "out")
    assert len(list(layout_dataset(root).records())) == 4


@pytest.mark.logic
def test_layout_datatype_follows_the_layout_position(tmp_path: Path) -> None:
    """A layout-named file outside `sub-*/[ses-*/]<datatype>/` is ignored; labels must match the directories."""
    root = make_tree(tmp_path / "bids")
    write_audio(root / "task-read_audio.wav", 1)
    write_audio(root / "sub-01" / "sub-01_task-x_audio.wav", 2)
    write_audio(root / "sub-02" / "audio" / "sub-03_task-x_audio.wav", 3)
    write_audio(root / "sub-02" / "audio" / "sub-02_task-x_audio.WAV", 4)
    data = layout_dataset(root)
    assert isinstance(data, LayoutDataset)
    assert dict(data.ignored) == {
        "outside-layout": ("stray.wav", "sub-01/sub-01_task-x_audio.wav", "task-read_audio.wav"),
        "entity-mismatch": ("sub-02/audio/sub-03_task-x_audio.wav",),
    }
    assert {r.entities["datatype"] for r in data.records()} == {"audio"}
    assert len(list(layout_dataset(root).records())) == 5


@pytest.mark.logic
def test_layout_ids_do_not_depend_on_creation_order(tmp_path: Path) -> None:
    """Two trees with the same files created in opposite orders give the same records."""
    names = [f"sub-0{i}/audio/sub-0{i}_task-t_audio.wav" for i in (1, 2, 3)]
    for tree, order in (("a", names), ("b", names[::-1])):
        for i, name in enumerate(order):
            write_audio(tmp_path / tree / name, i)
    one = [r.id for r in layout_dataset(tmp_path / "a").records()]
    two = [r.id for r in layout_dataset(tmp_path / "b").records()]
    assert one == two == sorted(names)


@pytest.mark.logic
def test_layout_malformed_sidecar_refused(tmp_path: Path) -> None:
    """A sidecar that is not a JSON object is a `LayoutError` naming the file."""
    root = make_tree(tmp_path / "bids")
    (root / "task-read_audio.json").write_text("[1]", encoding="utf-8")
    with pytest.raises(LayoutError, match="task-read_audio.json"):
        layout_dataset(root)


@pytest.mark.logic
@pytest.mark.parametrize("name", ["task-read_audio.json", "participants.tsv"])
def test_layout_metadata_link_out_of_root_refused(tmp_path: Path, name: str) -> None:
    """A sidecar or participants table linked from outside the root is refused, as an audio file is."""
    root = make_tree(tmp_path / "bids")
    outside = tmp_path / "outside"
    outside.write_text("{}" if name.endswith("json") else "participant_id\tage\n", encoding="utf-8")
    (root / name).unlink()
    os.symlink(outside, root / name)
    with pytest.raises(LayoutError, match="links outside"):
        layout_dataset(root)


HOSTILE = {
    "outside-layout": [
        "stray.wav",
        "sub-01/ses-1/audio/sub-01_ses-1_task-read_run-1_audio.v2.wav",
        "sub-01/ses-1/audio/sub-01_ses-1_task-read\n_audio.wav",
        "sub-01/ses-1/audio/sub-01_ses-1_task-read_run-9.wav",
        "sub-01/ses-1/audio/sub-01_sub-02_audio.wav",
        "sub-01/ses-1/audio/sub-01_ses-1_datatype-x_audio.wav",
        "sub-01/ses-1/extra/audio/sub-01_ses-1_audio.wav",
        "sub-02/audio/sub-02_audio.flac.wav",
    ],
    "entity-mismatch": [
        "sub-02/ses-1/audio/sub-02_ses-2_task-a_audio.wav",
        "sub-02/audio/sub-02_ses-1_task-a_audio.wav",
        "sub-03/ses-1/audio/sub-03_task-a_audio.wav",
        "sub-04/audio/sub-05_task-a_audio.wav",
    ],
    "derivative": ["derivatives/pipe/sub-01/ses-1/audio/sub-01_ses-1_task-read_desc-x_audio.wav"],
}
NOT_READ = ["sourcedata/sub-01/audio/sub-01_task-a_audio.wav", ".git/annex/sub-01_task-a_audio.wav"]
LINKED = "sub-02/ses-1/audio/sub-02_ses-1_task-b_audio.wav"


@pytest.mark.contract
def test_every_requested_file_is_record_or_ignored(tmp_path: Path) -> None:
    """Each file of a requested extension in a read path is one record or counted once, under its reason."""
    root = make_tree(tmp_path / "bids")
    _touch(root, *(name for names in HOSTILE.values() for name in names), *NOT_READ)
    os.symlink("missing.wav", root / LINKED)
    os.symlink(tmp_path, root / "sub-09")
    data = layout_dataset(root)
    assert isinstance(data, LayoutDataset)
    on_disk = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.suffix in (".wav", ".flac")}
    ids = [r.id for r in data.records()]
    assert len(ids) == 4
    assert dict(data.ignored) == {
        **{reason: tuple(sorted(names)) for reason, names in HOSTILE.items()},
        "symlink-out-of-root": ("sub-09",),
        "unreadable": (LINKED,),
    }
    counted = [path for paths in data.ignored.values() for path in paths if path != "sub-09"]
    assert sorted(ids + counted) == sorted(on_disk - set(NOT_READ))


MENU = [
    "sub-01/audio/sub-01_task-a_audio.wav",
    "sub-01/audio/sub-01_task-b_audio.flac",
    "sub-01/audio/sub-01_task-c_audio.WAV",
    "sub-01/ses-1/audio/sub-01_ses-1_task-a_audio.wav",
    "sub-02/ses-1/audio/sub-02_ses-2_task-a_audio.wav",
    "sub-02/audio/sub-02_ses-1_task-a_audio.wav",
    "sub-02/audio/sub-03_task-a_audio.wav",
    "a_audio.wav",
    "sub-01/audio/sub-01_task-a\n_audio.wav",
    "sub-01/audio/sub-01_task-a_audio.v2.wav",
    "sub-01/audio/x.wav",
    "derivatives/p/sub-01/audio/sub-01_task-a_audio.wav",
    "sub-01/deep/er/audio/sub-01_task-a_audio.wav",
]


@pytest.mark.contract
@settings(max_examples=60, deadline=None)
@given(chosen=st.lists(st.sampled_from(MENU), unique=True, max_size=len(MENU)))
def test_a_tree_of_any_names_partitions_into_records_and_ignored(chosen: list[str]) -> None:
    """Whatever mix of well-formed and hostile names a tree holds, records and ignored paths partition its files."""
    with tempfile.TemporaryDirectory() as made:
        chosen = sorted({*chosen, MENU[0]})
        _touch(Path(made), *chosen)
        data = layout_dataset(Path(made))
        assert isinstance(data, LayoutDataset)
        assert sorted([r.id for r in data.records()] + _all_ignored(data)) == sorted(chosen)


@pytest.mark.contract
@pytest.mark.parametrize(
    "name",
    [
        "sub-01_ses-1_task-read_run-1_audio.v2.wav",
        "sub-01_ses-1_task-read\n_audio.wav",
        "sub-01_ses-1_task-read_aud-io.wav",
        "sub-01_ses-1_task-read_.wav",
    ],
)
def test_fullmatch_names(tmp_path: Path, name: str) -> None:
    """A name is read only when the whole of it fits the layout: a newline or a dot in the stem is outside it."""
    _touch(tmp_path, f"sub-01/ses-1/audio/{name}", GOOD)
    data = layout_dataset(tmp_path)
    assert isinstance(data, LayoutDataset)
    assert [r.id for r in data.records()] == [GOOD]
    assert data.ignored["outside-layout"] == (f"sub-01/ses-1/audio/{name}",)


@pytest.mark.contract
@pytest.mark.parametrize(
    "relative",
    [
        "sub-01/ses-1/audio/sub-01_ses-2_task-a_audio.wav",
        "sub-01/audio/sub-01_ses-1_task-a_audio.wav",
        "sub-01/ses-1/audio/sub-01_task-a_audio.wav",
        "sub-01/ses-1/audio/sub-02_ses-1_task-a_audio.wav",
    ],
)
def test_filename_entity_must_equal_directory(tmp_path: Path, relative: str) -> None:
    """A name's `sub` and `ses` equal its directories' in value and in presence; otherwise the file is a mismatch."""
    _touch(tmp_path, relative, GOOD)
    data = layout_dataset(tmp_path)
    assert isinstance(data, LayoutDataset)
    assert [r.id for r in data.records()] == [GOOD] and data.ignored["entity-mismatch"] == (relative,)


@pytest.mark.contract
def test_filename_entity_must_equal_directory_under_a_profile(tmp_path: Path) -> None:
    """A profile's entities are the directories in level order, and the rule holds for each of them."""
    good = "pt-001/vis-1/act-tone/audio/pt-001_vis-1_act-tone_audio.wav"
    swapped = "pt-001/vis-1/act-tone/audio/pt-001_vis-1_act-noise_audio.wav"
    order = "pt-001/act-tone/vis-1/audio/pt-001_vis-1_act-tone_audio.wav"
    foreign = "sub-01/ses-1/audio/sub-01_ses-1_audio.wav"
    _touch(tmp_path, good, swapped, order, foreign)
    data = layout_dataset(tmp_path, profile=load_dataset_profile(SYNTHETIC))
    assert isinstance(data, LayoutDataset)
    assert [r.id for r in data.records()] == [good]
    assert dict(data.ignored) == {"entity-mismatch": (swapped,), "outside-layout": (order, foreign)}


@pytest.mark.contract
def test_derivatives_never_raw_records(tmp_path: Path) -> None:
    """Files under `derivatives/` are counted as derivatives and are no record of the raw dataset."""
    root = make_tree(tmp_path / "bids")
    layered = "derivatives/pipe/sub-01/ses-1/audio/sub-01_ses-1_task-read_desc-clean_audio.wav"
    stray = "derivatives/note_audio.wav"
    _touch(root, layered, stray)
    data = layout_dataset(root)
    assert isinstance(data, LayoutDataset)
    assert len(list(data.records())) == 4 and not any(r.id.startswith("derivatives/") for r in data.records())
    assert data.ignored["derivative"] == (stray, layered)


@pytest.mark.contract
def test_layers_expose_derivatives(tmp_path: Path) -> None:
    """Each `derivatives/<pipeline>/` is an annotation layer: its records are its own, with the tree's entities."""
    root = make_tree(tmp_path / "bids")
    clean = "derivatives/clean/sub-01/ses-1/audio/sub-01_ses-1_task-read_desc-clean_audio.wav"
    other = "derivatives/seg/sub-02/ses-1/audio/sub-02_ses-1_task-read_desc-seg_audio.wav"
    _touch(root, clean, other, "derivatives/seg/sub-02/audio/sub-03_audio.wav")
    data = layout_dataset(root)
    layers = data.layers()
    assert list(layers) == ["clean", "seg"]
    [one] = list(layers["clean"].records())
    assert one.id == clean and one.entities["desc"] == "clean" and one.entities["sub"] == "01"
    assert layers["clean"].locate(clean) == str(root.resolve() / clean)
    assert [r.id for r in layers["seg"].records()] == [other]
    assert not {clean, other} & {r.id for r in data.records()}
    assert dict(layers["clean"].layers()) == {}


@pytest.mark.contract
def test_sidecar_read_through_profile_mapping(tmp_path: Path) -> None:
    """Under a profile a record's sidecar holds the profile's canonical fields, read from their key paths."""
    root = make_tree(tmp_path / "bids")
    (root / "task-read_audio.json").write_text('{"Instruction": "read", "Task": {"Gain": 3}}', encoding="utf-8")
    mapping = {"years": "age", "gain": "Task.Gain", "mood": "Mood", "bad": "Instruction.Gain"}
    mapped = {
        r.id: dict(r.sidecar) for r in layout_dataset(root, profile=DatasetProfile(name="m", sidecar=mapping)).records()
    }
    assert mapped[GOOD] == {"years": "30", "gain": 3}
    raw = {r.id: dict(r.sidecar) for r in layout_dataset(root).records()}
    assert raw[GOOD]["Instruction"] == "read" and raw[GOOD]["age"] == "30"
    bare = layout_dataset(root, profile=DatasetProfile(name="bare"))
    assert [dict(r.sidecar) for r in bare.records()] == [{}] * 4


@pytest.mark.contract
def test_entities_levels_and_views_come_from_the_profile(tmp_path: Path) -> None:
    """The synthetic cohort reads under its own entity names, directory levels and view name."""
    root = synth_cohort.write_tree(tmp_path / "cohort")
    data = layout_dataset(root, profile=load_dataset_profile(SYNTHETIC))
    assert isinstance(data, LayoutDataset) and dict(data.ignored) == {}
    records = list(data.records())
    assert len(records) == len(list(synth_cohort.cells()))
    assert dict(records[0].entities) == {
        "participant": "001",
        "visit": "1",
        "activity": "mix",
        "datatype": "audio",
        "suffix": "audio",
        "extension": ".wav",
    }
    assert list(records[0].inputs) == ["recording"] and dict(records[0].sidecar) == {"gain": 0.5}
    assert data.entities()["participant"] == synth_cohort.PARTICIPANTS
    assert [value for value, _ in data.groups("participant")] == list(synth_cohort.PARTICIPANTS)
