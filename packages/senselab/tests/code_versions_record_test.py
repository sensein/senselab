"""Every senselab task and backend is recorded at its version with the digest of its implementation."""

import importlib.util
import shutil
from importlib import resources
from pathlib import Path

import pytest
from senselab._api import modules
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


KERNEL = "senselab_core.kernel.declare"


def _moved(record: dict[str, code_versions.Entry], name: str, source: str) -> None:
    entry = record[name]
    record[name] = code_versions.Entry(entry.version, entry.sources | {source: "0" * 64})


def test_no_entry_holds_the_vendored_tree_and_every_entry_holds_the_kernel() -> None:
    """Closures follow the kernel packages and stop at the vendored tree."""
    for name, entry in _current().items():
        assert KERNEL in entry.sources, name
        assert not [s for s in entry.sources if s.startswith(code_versions.VENDORED)], name


def test_a_new_tool_changes_no_entry_of_another() -> None:
    """The list of modules, where every new tool adds a line, is part of no entry; the shared declarations are."""
    held = {name for entry in _current().values() for name in entry.sources}
    assert modules.__name__ not in held and modules.DECLARATION_MODULES[0] in held


def test_the_script_refuses_a_changed_entry_unless_named_unchanged(tmp_path: Path) -> None:
    """A changed digest at its version is refused, writing nothing; `--output-unchanged` re-records it as is."""
    current = _current()
    name = next(iter(current))
    recorded = dict(current)
    _moved(recorded, name, next(iter(recorded[name].sources)))
    path = tmp_path / RECORD.name
    code_versions.write_record(path, recorded)
    before = path.read_bytes()
    assert script.main([], record=path) == 1
    assert path.read_bytes() == before
    assert script.main(["--output-unchanged", name], record=path) == 0
    assert code_versions.read_record(path) == current


def test_the_script_re_records_what_one_kernel_module_alone_moved(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--output-unchanged-from` re-records what one module alone moved; `--attested-against` lists it."""
    current = _current()
    recorded = dict(current)
    for name in recorded:
        _moved(recorded, name, KERNEL)
    path = tmp_path / RECORD.name
    code_versions.write_record(path, recorded)
    base = tmp_path / "base.json"
    shutil.copyfile(path, base)
    assert script.main([], record=path) == 1
    assert script.main(["--output-unchanged-from", KERNEL], record=path) == 0
    assert code_versions.read_record(path) == current
    capsys.readouterr()
    assert script.main(["--attested-against", str(base)], record=path) == 0
    listed = capsys.readouterr().out.splitlines()
    assert len(listed) == len(current) and all(line.endswith("senselab_core/kernel/declare.py") for line in listed)
    summary = tmp_path / "summary.md"
    summary.write_text("earlier\n")
    assert script.main(["--attested-against", str(base), "--github", str(summary)], record=path) == 0
    warnings = capsys.readouterr().out.splitlines()
    assert warnings == [f"::warning title=Re-recorded at an unchanged version::{line}" for line in listed]
    rows = summary.read_text().splitlines()
    assert rows[0] == "earlier" and [r for r in rows if r.startswith("- ")] == [f"- {line}" for line in listed]


@pytest.mark.parametrize(
    ("line", "escaped"),
    [("a: b%c", "a: b%25c"), ("a: b\nc", "a: b%0Ac"), ("a: b\rc", "a: b%0Dc")],
    ids=["percent", "newline", "return"],
)
def test_a_warning_annotation_escapes_what_github_reads_as_syntax(line: str, escaped: str) -> None:
    """The annotation's message escapes `%`, CR and LF, so one entry is one annotation."""
    assert script.warning(line) == f"::warning title=Re-recorded at an unchanged version::{escaped}"


def test_the_script_records_a_new_declaration_only_when_named(tmp_path: Path) -> None:
    """A declaration with no entry is refused until `--new` names it; a missing record is refused."""
    path = tmp_path / RECORD.name
    current = _current()
    name = next(iter(current))
    code_versions.write_record(path, {k: v for k, v in current.items() if k != name})
    assert script.main([], record=path) == 1
    assert script.main(["--new", name], record=path) == 0
    assert code_versions.read_record(path) == current
    assert script.main([], record=tmp_path / "absent.json") == 1
