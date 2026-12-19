"""The 1.x golden helpers: the interpreter of a synced 1.x checkout and a generator run in it."""

import json
import os
import sys
from pathlib import Path

import pytest
from senselab_core.testing.golden import check_reference, check_resolved, reference_python, run_golden

COMMIT = "c4bb902b71725dd758dfad92b9f6fc182c71fef6"
GENERATOR = """import json, sys
out, archive, count, *rest = sys.argv[1:]
items = [{"id": str(i)} for i in range(int(count))]
open(out, "w").write(json.dumps({"items": items, "args": rest, "archive": archive}))
"""


@pytest.mark.logic
def test_an_interpreter_that_cannot_import_the_1x_module_is_refused_naming_the_commit() -> None:
    """This interpreter is 2.x: it has no `senselab.audio.tasks.classification`, so it is not a reference."""
    with pytest.raises(AssertionError, match=COMMIT):
        check_reference(sys.executable, COMMIT, "senselab.audio.tasks.classification")
    assert check_reference(sys.executable, COMMIT, "json") == sys.executable


@pytest.mark.logic
def test_an_unset_variable_is_refused_naming_it_and_the_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The interpreter comes from the named variable; unset, the run says which and against which commit."""
    monkeypatch.delenv("GOLDEN_1X_PYTHON", raising=False)
    with pytest.raises(AssertionError, match=f"GOLDEN_1X_PYTHON.*{COMMIT}"):
        reference_python("GOLDEN_1X_PYTHON", COMMIT, "json")
    monkeypatch.setenv("GOLDEN_1X_PYTHON", sys.executable)
    assert reference_python("GOLDEN_1X_PYTHON", COMMIT, "json") == sys.executable


@pytest.mark.logic
def test_the_generator_runs_in_the_reference_with_its_arguments_and_must_return_every_item(tmp_path: Path) -> None:
    """The record has the count the run asked for and the arguments the generator was given, in order."""
    generator = tmp_path / "generator.py"
    generator.write_text(GENERATOR)
    archive = tmp_path / "test-clean.tar.gz"
    out = tmp_path / "record.json"
    record = run_golden(sys.executable, generator, archive, 3, out, "kind", "model")
    assert [i["id"] for i in record["items"]] == ["0", "1", "2"] and record["args"] == ["kind", "model"]
    assert record["archive"] == str(archive)
    assert json.loads(out.read_text()) == record
    broken = tmp_path / "broken.py"
    broken.write_text('import json, sys\nopen(sys.argv[1], "w").write(json.dumps({"items": []}))\n')
    with pytest.raises(AssertionError, match="3"):
        run_golden(sys.executable, broken, archive, 3, out)


@pytest.mark.logic
def test_the_golden_must_have_resolved_the_pins_it_records() -> None:
    """1.x loads by `main`: the record's resolved commit of each repository must be the pin, and every one is named."""
    pins = {"org/m": "a" * 40, "org/n": "b" * 40}
    check_resolved({"resolved": {"org/m": "a" * 40, "org/n": "b" * 40}}, pins)
    with pytest.raises(AssertionError, match="org/m"):
        check_resolved({"resolved": {"org/m": "c" * 40, "org/n": "b" * 40}}, pins)
    with pytest.raises(AssertionError, match="org/n"):
        check_resolved({"resolved": {"org/m": "a" * 40}}, pins)
    with pytest.raises(AssertionError, match="org/m"):
        check_resolved({}, pins)


ENV_GENERATOR = """import json, os, sys
out, archive, count, *rest = sys.argv[1:]
open(out, "w").write(json.dumps({"items": [{}] * int(count), "visible": os.environ.get("CUDA_VISIBLE_DEVICES")}))
"""


@pytest.mark.logic
def test_a_cpu_golden_runs_with_no_cuda_device_visible_and_a_cuda_one_keeps_its_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked for cpu, the generator sees no GPU, so 1.x cannot silently use cuda; any other device inherits."""
    generator = tmp_path / "gen.py"
    generator.write_text(ENV_GENERATOR)
    archive, out = tmp_path / "a.tar.gz", tmp_path / "record.json"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert run_golden(sys.executable, generator, archive, 1, out, device="cpu")["visible"] == ""
    assert run_golden(sys.executable, generator, archive, 1, out, device="cuda")["visible"] == "0"
    assert run_golden(sys.executable, generator, archive, 1, out)["visible"] == "0"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
