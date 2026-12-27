"""The fixture budget: 256 KB per file and 2 MB of data under ``packages/``, and no symlink or submodule."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.logic

_SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "check_fixture_budget.py"
_spec = importlib.util.spec_from_file_location("check_fixture_budget", _SCRIPT)
assert _spec and _spec.loader
budget = importlib.util.module_from_spec(_spec)
sys.modules["check_fixture_budget"] = budget
_spec.loader.exec_module(budget)

Obj = budget.TrackedObject


def _obj(path: str, size: int, mode: str = "100644") -> object:
    return Obj(path, mode, size)


def test_a_file_over_the_per_file_limit_is_refused() -> None:
    """A file of 256 KB passes; one byte more is named with its size."""
    assert budget.check([_obj("packages/a/data/x.bin", budget.FILE_MAX_BYTES)]) == []
    (message,) = budget.check([_obj("packages/a/data/x.bin", budget.FILE_MAX_BYTES + 1)])
    assert "packages/a/data/x.bin" in message and str(budget.FILE_MAX_BYTES + 1) in message


def test_code_over_the_per_file_limit_is_refused_but_not_totalled() -> None:
    """A code file counts against the per-file limit only; many small ones do not reach the data total."""
    assert budget.check([_obj("packages/a/big.py", budget.FILE_MAX_BYTES + 1)])
    assert budget.check([_obj(f"packages/a/m{i}.py", budget.FILE_MAX_BYTES) for i in range(20)]) == []


def test_data_files_are_capped_in_total() -> None:
    """Data files each under the limit are refused once their total passes 2 MB."""
    count = budget.DATA_TOTAL_MAX_BYTES // 200_000
    assert budget.check([_obj(f"packages/a/d{i}.bin", 200_000) for i in range(count)]) == []
    assert budget.check([_obj(f"packages/a/d{i}.bin", 200_000) for i in range(count + 1)])


def test_files_outside_packages_are_not_budgeted() -> None:
    """The 1.x pool and its data are out of scope until a file moves under ``packages/``."""
    assert budget.check([_obj("src/tests/data_for_testing/video.mp4", 10_000_000)]) == []


@pytest.mark.parametrize("mode", ["120000", "160000", "100664"])
def test_symlinks_submodules_and_odd_modes_are_refused_anywhere(mode: str) -> None:
    """Only regular files may be tracked, wherever they sit."""
    assert budget.check([_obj("src/anything", 0, mode)])


def test_budget_passes_on_current_tree() -> None:
    """The script exits 0 on the committed index."""
    done = subprocess.run([sys.executable, str(_SCRIPT)], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout


@pytest.mark.parametrize("value", ["0", "true", "'256000'", "{value: 256000, derivation: d}"])
def test_a_limit_that_is_not_a_positive_integer_is_refused(tmp_path: Path, value: str) -> None:
    """The budget file is read only when each limit is a positive integer."""
    path = tmp_path / "budget.yaml"
    path.write_text(f"format: {budget.BUDGET_FORMAT}\nfile_max_bytes: {value}\ndata_total_max_bytes: 2000000\n")
    with pytest.raises(ValueError, match="file_max_bytes"):
        budget.load_budget(path)
    path.write_text(f"format: {budget.BUDGET_FORMAT}\nfile_max_bytes: 2000000\ndata_total_max_bytes: 2000000\n")
    assert budget.load_budget(path) == {"file_max_bytes": 2000000, "data_total_max_bytes": 2000000}


RECORD = "packages/senselab/src/senselab/data/code_versions.json"


def test_the_env_locks_and_the_code_version_record_are_not_counted() -> None:
    """Neither limit applies to a file in the locks' folder or to the record itself."""
    lock = "packages/senselab/src/senselab/data/env_locks/x.txt"
    assert budget.check([_obj(path, budget.DATA_TOTAL_MAX_BYTES + 1) for path in (lock, RECORD)]) == []


@pytest.mark.parametrize("neighbor", ["packages/senselab/src/senselab/data/other.json", RECORD + ".old", RECORD + "/x"])
def test_a_neighbor_of_the_record_counts(neighbor: str) -> None:
    """The record is exempt by its exact path: a file beside it, or one whose path starts with it, is refused."""
    (message,) = budget.check([_obj(neighbor, budget.FILE_MAX_BYTES + 1)])
    assert neighbor in message


@pytest.mark.parametrize("value", ["", "packages/a/", "[]", "['']", "[packages/a/, '']", "[packages/a/, 3]"])
def test_an_exemption_that_names_no_path_is_refused(tmp_path: Path, value: str) -> None:
    """The exemptions are a list of paths; an empty entry would exempt every file."""
    path = tmp_path / "budget.yaml"
    path.write_text(f"exempt: {value}\n")
    with pytest.raises(ValueError, match="exempt"):
        budget.load_exempt(path)
    path.write_text("exempt: [packages/a/, packages/b.json]\n")
    assert budget.load_exempt(path) == ("packages/a/", "packages/b.json")
