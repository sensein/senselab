"""`shipped` names the code of a released distribution alone: its unchanged files, and the words in them."""

import base64
import hashlib
import json
import sys
from pathlib import Path

import pytest
from senselab._api import shipped_code
from senselab._api.shipped_code import shipped

pytestmark = pytest.mark.logic
CODE = "class QuillFault(Exception): pass\ndef quill(): raise QuillFault\n"


def _only(monkeypatch: pytest.MonkeyPatch, *sites: Path) -> None:
    """Let `sites` be the only folders of packages there are."""
    shipped_code.packages()  # what senselab requires is read once, from its own distribution
    monkeypatch.setattr(sys, "path", [str(site) for site in sites])
    monkeypatch.setenv("HOME", "/nonexistent")


def _installed(
    site: Path, module: str, url: str | None = None, name: str = "praat-parselmouth", version: str = "1.0"
) -> Path:
    """Install the package `quill_<module>`, or the one at a path, of `CODE` into `site` as `name`; return the file."""
    file = site / (module if "/" in module else f"quill_{module}") / "__init__.py"
    file.parent.mkdir(parents=True)
    file.write_text(CODE)
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    digest = base64.urlsafe_b64encode(hashlib.sha256(file.read_bytes()).digest()).rstrip(b"=").decode()
    (info / "RECORD").write_text(f"{file.relative_to(site)},sha256={digest},{len(CODE)}\n")
    if url is not None:
        (info / "direct_url.json").write_text(json.dumps({"url": url}))
    return file


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "a released copy too"])
@pytest.mark.parametrize("how", ["released", "changed", "folder", "fork", "another name"])
def test_a_package_of_the_users_under_a_shipped_name_is_not_named(
    how: str, beside: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A released one is; a file changed since, a build of the user's, and another distribution are not."""
    _only(monkeypatch, tmp_path / "users", *([tmp_path / "released"] if beside else []))
    if beside:
        _installed(tmp_path / "released", "other", version="2.0")
    module = f"{how.replace(' ', '_')}_{beside}"
    url = {"folder": "file:///srv/quill", "fork": "https://example.org/quill.git"}.get(how)
    name = "zelda-tools" if how == "another name" else "praat-parselmouth"
    file = _installed(tmp_path / "users", module, url, name)
    if how == "changed":
        file.write_text(CODE + "# mine\n")
    names = [f"{name}/quill_{module}.QuillFault", f"{name}/quill_{module}:quill:2"]
    assert [shipped(n) for n in names] == (names if how == "released" else [None, None])
    assert shipped(f"{name}/quill_{module}:zelda:2") is None


def test_a_package_that_is_not_installed_here_is_named_alone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """There is nothing to compare its module and function with."""
    _only(monkeypatch, tmp_path)
    assert shipped("praat-parselmouth/zelda.marrow:zelda:3") == "praat-parselmouth"


@pytest.mark.parametrize("url", [None, "file:///srv/senselab"], ids=["released", "local"])
def test_senselab_is_named_alone_unless_it_was_released(
    url: str | None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A checkout or a local build can hold modules of the user's; a released copy is compared as any package is."""
    _only(monkeypatch, tmp_path)
    kind = "local" if url else "released"
    code = f"senselab/senselab_worker.quill_{kind}"
    names = [f"{code}.QuillFault", f"{code}:quill:2"]
    assert shipped(f"{code}:before:2") == "senselab"  # no copy
    _installed(tmp_path, f"senselab_worker/quill_{kind}", url, "senselab-worker")
    shipped_code._released.cache_clear()
    assert [shipped(n) for n in names] == (["senselab"] * 2 if url else names)
    assert shipped(f"{code}:zelda:2") == ("senselab" if url else None)


def test_known_classes_and_places_are_named() -> None:
    """A class made in C, a built-in one, one a package gives another module, and a function."""
    for name in (
        *("python/socket.gaierror", "python/builtins.KeyError"),
        *("python/json.decoder:raw_decode:361", "numpy/numpy.linalg.LinAlgError"),
    ):
        assert shipped(name) == name
