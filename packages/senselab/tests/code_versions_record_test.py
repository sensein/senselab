"""Every senselab task and backend is recorded at its version with the digest of its implementation."""

import importlib.util
import shutil
from importlib import resources
from pathlib import Path

import pytest
from senselab._api.packaged import register
from senselab_core.kernel.declare import Registry
from senselab_core.testing import code_versions

pytestmark = pytest.mark.contract

RECORD = Path(str(resources.files("senselab").joinpath("data", "code_versions.json")))
_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "record_code_versions.py"
_spec = importlib.util.spec_from_file_location("record_code_versions", _SCRIPT)
assert _spec and _spec.loader
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


def _current() -> dict[str, code_versions.Entry]:
    registry = Registry()
    register(registry)
    return code_versions.declared(registry)


def test_every_declaration_is_recorded_at_its_version() -> None:
    """The record holds each declared task and backend at its version and digest, and nothing else."""
    found = code_versions.findings(code_versions.read_record(RECORD), _current())
    assert not found, "\n".join(code_versions.describe(f, script.COMMAND) for f in found)


def test_the_script_refuses_a_changed_entry_unless_named_unchanged(tmp_path: Path) -> None:
    """A changed digest at its version is refused, writing nothing; `--output-unchanged` re-records it as is."""
    current = _current()
    name = next(iter(current))
    recorded = dict(current)
    first = next(iter(recorded[name].modules))
    recorded[name] = code_versions.Entry(recorded[name].version, recorded[name].modules | {first: "0" * 64})
    path = tmp_path / RECORD.name
    code_versions.write_record(path, recorded)
    before = path.read_bytes()
    assert script.main([], record=path) == 1
    assert path.read_bytes() == before
    assert script.main(["--output-unchanged", name], record=path) == 0
    assert code_versions.read_record(path) == current


def test_the_script_records_a_new_declaration(tmp_path: Path) -> None:
    """A declaration with no entry is recorded without a flag."""
    path = tmp_path / RECORD.name
    shutil.copyfile(RECORD, path)
    current = _current()
    code_versions.write_record(path, {k: v for k, v in current.items() if k != next(iter(current))})
    assert script.main([], record=path) == 0
    assert code_versions.read_record(path) == current
