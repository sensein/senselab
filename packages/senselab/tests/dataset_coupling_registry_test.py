"""The dataset-coupling check's scope holds every module a registered task or backend is declared or run in."""

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.logic

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "check_dataset_coupling.py"
_spec = importlib.util.spec_from_file_location("check_dataset_coupling_registry", _SCRIPT)
assert _spec and _spec.loader
dc = importlib.util.module_from_spec(_spec)
sys.modules["check_dataset_coupling_registry"] = dc
_spec.loader.exec_module(dc)


def test_every_registered_module_is_in_scope() -> None:
    """Each registered module is a file of package source, and is checked unless kernel, testing or vendored."""
    paths = {dc.module_name(p.relative_to(dc.ROOT).as_posix()): p for p in dc.default_paths()}
    names = dc.registered_modules()
    assert {"senselab.item_faults", "senselab.audio.tasks.speech_to_text.huggingface"} <= names
    assert sorted(n for n in names if n not in paths) == []
    outside = [
        n
        for n in sorted(names)
        if not dc.unscoped(rel := paths[n].relative_to(dc.ROOT).as_posix())
        and not dc.in_scope(rel, ast.parse(paths[n].read_text()), names)
    ]
    assert outside == []
