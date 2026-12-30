"""Importing a model's own code from its snapshot."""

import os
import sys
from pathlib import Path

import huggingface_hub
import pytest
from senselab.text.tasks import model_code

pytestmark = pytest.mark.logic
MODEL = {"id": "a/b", "identity": "0" * 40}


@pytest.fixture
def snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A snapshot with one module, `asks`, and this process's settings put back after the test."""
    held = tmp_path / "snapshot"
    held.mkdir()
    (held / "asks.py").write_text("ANSWER = 5\n")
    (held / "json.py").write_text("raise RuntimeError('taken for the module of Python')\n")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda _id, revision: str(held))
    monkeypatch.setattr(sys, "path", [*sys.path])
    monkeypatch.setattr(sys, "pycache_prefix", None)
    monkeypatch.setattr(sys, "modules", {**sys.modules})
    monkeypatch.setattr(os, "environ", os.environ.copy())
    return held


def test_the_named_module_is_imported_and_nothing_is_written_beside_it(snapshot: Path) -> None:
    """Another file of the repository does not stand for a module of Python."""
    module, path = model_code.imported(MODEL, "asks")
    assert (module.ANSWER, path) == (5, str(snapshot))
    assert sys.path[-1] == str(snapshot) and sys.path[0] != str(snapshot)
    assert sorted(p.name for p in snapshot.iterdir()) == ["asks.py", "json.py"]


def test_a_repository_without_the_module_is_refused(snapshot: Path) -> None:
    """The message names the repository and the module."""
    with pytest.raises(ValueError, match="a/b has no gone.py"):
        model_code.imported(MODEL, "gone")


def test_only_a_commit_that_was_read_is_run() -> None:
    """A model that is not listed has none."""
    model_code.refuse_unread(MODEL, {"a/b": {"0" * 40}})
    for read in ({"a/b": {"1" * 40}}, {}):
        with pytest.raises(ValueError, match="has not been reviewed"):
            model_code.refuse_unread(MODEL, read)
