"""An error record names the class and the code of a fault, by the names of installed code alone."""

import json
import sys
import types
from collections.abc import Callable
from pathlib import Path

import numpy
import pytest
from senselab_worker.faults import ContentFault, error_record
from senselab_worker.raised import OWN, PLACES

pytestmark = pytest.mark.logic
MARK = "zelda_marrow"
"""A made-up name."""


def _raised(call: Callable[[], object]) -> tuple[str, list[str]]:
    try:
        call()
    except Exception as exc:  # noqa: BLE001 - any class is recorded
        record = error_record(exc)["raised"]
        return record["error"], record["at"]
    raise AssertionError("nothing was raised")


def _named_module(tmp_path: Path) -> types.ModuleType:
    """Return a module, a function and an exception class that are each named with `MARK`."""
    path = tmp_path / f"{MARK}.py"
    path.write_text(f"class {MARK}(Exception): pass\ndef {MARK}_f(call): call()\ndef fail(): raise {MARK}('x')\n")
    module = types.ModuleType(MARK)
    module.__file__ = str(path)
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)  # noqa: S102 - written here
    return module


def test_installed_code_is_named_with_its_line() -> None:
    """The place of a fault in the standard library or an installed package is stated, the innermost first."""
    error, at = _raised(lambda: json.loads("{"))
    assert error == "python/json.decoder.JSONDecodeError"
    assert at[0].startswith("python/json.decoder:raw_decode:") and at[-1] == OWN
    error, at = _raised(lambda: numpy.linalg.inv(numpy.zeros((2, 2))))
    assert error == "numpy/numpy.linalg.LinAlgError"
    assert at[0].startswith("numpy/numpy.linalg") and at[0].rpartition(":")[2].isdigit()


def test_senselab_and_builtin_classes_are_named() -> None:
    """A fault class of senselab and a built-in exception are given in full, and a path in neither."""

    def content() -> None:
        raise ContentFault(MARK)

    assert _raised(content) == ("senselab/senselab_worker.faults.ContentFault", [OWN])
    assert _raised(lambda: open(f"/{MARK}")) == ("python/builtins.FileNotFoundError", [OWN])  # noqa: SIM115


def test_code_that_was_not_installed_keeps_its_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A module, a function or a class of the user's, and a class made as the code runs, read `own`."""
    module = _named_module(tmp_path)
    monkeypatch.setitem(sys.modules, MARK, module)
    assert _raised(module.fail) == (OWN, [OWN])
    error, at = _raised(lambda: module.__dict__[f"{MARK}_f"](lambda: json.loads("{")))
    assert error.startswith("python/") and MARK not in str(at) and at[-1] == OWN

    def made() -> None:
        raise type(MARK, (ValueError,), {"__module__": "json"})(MARK)

    assert _raised(made) == (OWN, [OWN])


def test_a_module_named_like_a_standard_one_is_not_taken_for_it(tmp_path: Path) -> None:
    """The file decides: a script `calendar.py` of the user's is no part of the standard library."""
    path = tmp_path / "calendar.py"
    path.write_text(f"def {MARK}(): raise ValueError('x')\n")
    space = {"__name__": "calendar"}
    exec(compile(path.read_text(), str(path), "exec"), space)  # noqa: S102 - written here
    assert _raised(space[MARK]) == ("python/builtins.ValueError", [OWN])  # type: ignore[arg-type]


@pytest.mark.parametrize("module", [f"numpy.{MARK}", f"numpy.linalg.{MARK}"])
def test_a_file_among_a_packages_that_it_was_not_released_with_is_own(module: str) -> None:
    """A package of the user's under a top-level name of another has files the other's `RECORD` does not list."""
    file = Path(numpy.__file__).parents[1].joinpath(*module.split(".")).with_suffix(".py")
    space = {"__name__": module}
    exec(compile(f"def {MARK}(): raise ValueError('x')", str(file), "exec"), space)  # noqa: S102 - written here
    assert _raised(space[MARK]) == ("python/builtins.ValueError", [OWN])  # type: ignore[arg-type]


def test_a_deep_traceback_names_its_last_places() -> None:
    """At most `PLACES` are kept."""
    deep: object = 0
    for _ in range(50):
        deep = [deep]
    deep.append(object())  # type: ignore[attr-defined]
    error, at = _raised(lambda: json.dumps(deep, indent=1))
    assert error == "python/builtins.TypeError" and len(at) == PLACES
