"""The input targets a catalogue entry carries are read from its processor config at the pinned commit."""

import json
from pathlib import Path

import pytest
from senselab.video.tasks.standardize.api import StandardizeParams
from senselab_core.runtime.call import packaged
from senselab_core.runtime.catalogue import CatalogueEntry, InputTarget, ModelInput

pytestmark = pytest.mark.logic

CONFIGS = Path(__file__).parent / "data" / "processor_configs"


def _entries() -> list[CatalogueEntry]:
    return [e for e in packaged().catalogue.entries if e.input is not None]


def _copy(entry: CatalogueEntry) -> str:
    return f"{entry.id.replace('/', '--')}@{entry.revision}"


def _targets(entry: CatalogueEntry) -> dict[str, InputTarget]:
    assert entry.input is not None
    found = {n: getattr(entry.input, n) for n in ModelInput.model_fields}
    return {n: t for n, t in found.items() if t is not None}


def test_catalogue_input_targets_from_processor_config() -> None:
    """Each target's value is the config's at its file and key, in the copy of the config at the entry's revision."""
    entries = _entries()
    assert entries
    for entry in entries:
        for name, target in _targets(entry).items():
            copy = CONFIGS / _copy(entry) / target.source.file
            assert copy.is_file(), f"{entry.id}: no copy of {target.source.file} at {entry.revision}"
            assert json.loads(copy.read_text())[target.source.key] == target.value, (entry.id, name)


def test_no_config_copy_is_without_an_entry_that_reads_it() -> None:
    """Every copy of a processor config is of a pinned entry that carries a target from it."""
    assert {p.name for p in CONFIGS.iterdir()} == {_copy(e) for e in _entries()}


def test_a_pipeline_reads_the_targets_at_plan_time_as_params_of_the_task() -> None:
    """The catalogue's targets of a model are params of `video.standardize`, so a plan builds the task from them."""
    catalogue = packaged().catalogue
    for entry in _entries():
        targets = catalogue.input_targets(entry.id)
        assert targets and StandardizeParams(profile="transient", **targets)
    assert catalogue.input_targets("openai/whisper-large-v3") == {"audio_rate": 16000}
