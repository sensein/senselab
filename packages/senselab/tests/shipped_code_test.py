"""`shipped` names the code of a released distribution alone: its unchanged files, and the words in them."""

import base64
import hashlib
import json
import sys
from pathlib import Path

import pytest
from senselab._api import shipped_code
from senselab._api.shipped_code import shipped, source_modules

pytestmark = pytest.mark.logic
CODE = "class QuillFault(Exception): pass\ndef quill(): raise QuillFault\n"


def _installed(site: Path, module: str, url: str | None = None, name: str = "praat-parselmouth") -> Path:
    """Install the package `quill_<module>` with `CODE` into `site` as a distribution `name`; return its file."""
    file = site / f"quill_{module}" / "__init__.py"
    file.parent.mkdir(parents=True)
    file.write_text(CODE)
    info = site / f"{name.replace('-', '_')}-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    digest = base64.urlsafe_b64encode(hashlib.sha256(file.read_bytes()).digest()).rstrip(b"=").decode()
    (info / "RECORD").write_text(f"{file.relative_to(site)},sha256={digest},{len(CODE)}\n")
    if url is not None:
        (info / "direct_url.json").write_text(json.dumps({"url": url}))
    return file


@pytest.mark.parametrize("how", ["released", "changed", "folder", "fork", "another name"])
def test_a_package_of_the_users_under_a_shipped_name_is_not_named(
    how: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A released one is; a file changed since, a build of the user's, and another distribution are not."""
    module = how.replace(" ", "_")
    url = {"folder": "file:///srv/quill", "fork": "https://example.org/quill.git"}.get(how)
    name = "zelda-tools" if how == "another name" else "praat-parselmouth"
    monkeypatch.syspath_prepend(str(tmp_path))
    file = _installed(tmp_path, module, url, name)
    if how == "changed":
        file.write_text(CODE + "# mine\n")
    names = [f"{name}/quill_{module}.QuillFault", f"{name}/quill_{module}:quill:2"]
    assert [shipped(n) for n in names] == (names if how == "released" else [None, None])
    assert shipped(f"{name}/quill_{module}:zelda:2") is None


def test_a_package_that_is_not_installed_here_is_named_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """There is nothing to compare its module and function with."""
    monkeypatch.setattr(sys, "path", [])
    monkeypatch.setenv("HOME", "/nonexistent")
    assert shipped("praat-parselmouth/zelda.marrow:zelda:3") == "praat-parselmouth"


def test_the_list_of_senselabs_modules_is_complete() -> None:
    """`scripts/record_code_versions.py` writes it."""
    held = (Path(shipped_code.__file__).parents[1] / "data" / "modules.txt").read_text("utf-8").split()
    assert held == source_modules()


def test_known_classes_and_places_are_named() -> None:
    """A class made in C, a built-in one, a fault that has no exception, and a function."""
    for name in (
        *("python/socket.gaierror", "python/builtins.KeyError", "senselab/JobCrashedWorker"),
        *("senselab/senselab_worker.faults.ContentFault", "numpy/numpy.linalg.LinAlgError"),
        *("python/json.decoder:raw_decode:361", "senselab/senselab._api.shipped_code:shipped:1"),
    ):
        assert shipped(name) == name
