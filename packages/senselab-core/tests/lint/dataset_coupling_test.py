"""The dataset-coupling check: no task or pipeline code reads a dataset fact except through a declared slice (P-12)."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.logic

_SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "check_dataset_coupling.py"
_spec = importlib.util.spec_from_file_location("check_dataset_coupling", _SCRIPT)
assert _spec and _spec.loader
dc = importlib.util.module_from_spec(_spec)
sys.modules["check_dataset_coupling"] = dc
_spec.loader.exec_module(dc)


def _module(tmp_path: Path, body: str) -> Path:
    source = tmp_path / "m.py"
    source.write_text(body)
    return source


@pytest.mark.parametrize(
    "read",
    [
        'record.sidecar["age"]',
        'record.entities["sub"]',
        'rows[0].sidecar.get("age")',
        'record.entities.get("ses", None)',
        'getattr(record.sidecar, "age")',
        "record.sidecar.age",
        '"age" in record.sidecar',
    ],
)
def test_coupling_check_flags_literal_sidecar_read(tmp_path: Path, read: str) -> None:
    """A read of a record's entities or sidecar by a literal key is reported with its line, however it is spelled."""
    source = _module(tmp_path, f"def f(record, rows):\n    return {read}\n")
    assert dc.findings([source], root=tmp_path) == [f"m.py:2: literal key read of a record's dataset facts: {read}"]


def test_a_read_by_a_variable_key_or_a_mapping_method_passes(tmp_path: Path) -> None:
    """Reading by a key the code is given, or iterating, is not dataset knowledge."""
    body = "def f(record, key):\n    return record.entities[key], record.sidecar.items(), record.entities.get(key)\n"
    assert dc.findings([_module(tmp_path, body)], root=tmp_path) == []


def test_coupling_check_flags_profile_sidecar_key(tmp_path: Path) -> None:
    """A string naming a profile, or one of its sidecar key paths, is reported; an entity source is not."""
    profile = tmp_path / "toy.yaml"
    profile.write_text(
        "name: toy-cohort\nentities: {participant: {source: sub, level: 0}}\nsidecar: {age: participant.age_years}\n"
    )
    terms = dc.profile_terms([profile])
    assert terms == {"toy-cohort", "participant.age_years"}
    source = _module(tmp_path, 'A = "participant.age_years"\nB = "run on toy-cohort:1"\nC = "sub"\nD = "toy"\n')
    assert dc.findings([source], root=tmp_path, terms=terms) == [
        "m.py:1: dataset term 'participant.age_years'",
        "m.py:2: dataset term 'toy-cohort'",
    ]


def test_coupling_check_clean_on_packages() -> None:
    """The 2.x packages' source reads no dataset fact by a literal key."""
    assert dc.findings(dc.default_paths()) == []
