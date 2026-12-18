"""The 1.x golden helpers that choose speakers and bind a private Hugging Face home to pinned commits."""

import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
import types
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile

pytest.importorskip("torch")

HELPER = Path(__file__).resolve().parents[4] / "benchmarks" / "golden_1x.py"
RATE = 16_000
REAL_RUN = subprocess.run


def _helper() -> Any:  # noqa: ANN401 - the helper as a module
    spec = importlib.util.spec_from_file_location("golden_1x", HELPER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _archive(tmp_path: Path, names: list[str]) -> Path:
    """A tarball of one flac per name, each of as many samples as its position in `names` counts, plus a text file."""
    path = tmp_path / "test-clean.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for i, name in enumerate(names, start=1):
            flac = io.BytesIO()
            soundfile.write(flac, numpy.full(i * 100, 0.1, dtype="float32"), RATE, format="FLAC")
            info = tarfile.TarInfo(f"LibriSpeech/test-clean/{name}.flac")
            info.size = flac.getbuffer().nbytes
            tar.addfile(info, io.BytesIO(flac.getvalue()))
        text = b"ignored"
        info = tarfile.TarInfo("LibriSpeech/test-clean/1/2/1-2.trans.txt")
        info.size = len(text)
        tar.addfile(info, io.BytesIO(text))
    return path


@pytest.mark.logic
def test_the_first_utterance_of_each_speaker_is_taken_in_archive_order(tmp_path: Path) -> None:
    """A later utterance of a speaker already taken is skipped; each speaker's first is kept, in archive order."""
    archive = _archive(tmp_path, ["1-2-0000", "1-2-0001", "3-4-0000", "1-9-0000", "5-6-0000"])
    found = _helper().first_per_speaker(archive, 3)
    assert [name for name, _ in found] == ["1-2-0000", "3-4-0000", "5-6-0000"]
    assert [len(samples) for _, samples in found] == [100, 300, 500]


@pytest.mark.logic
def test_fewer_speakers_than_asked_is_refused(tmp_path: Path) -> None:
    """An archive with two speakers cannot give three, and says how many it holds."""
    archive = _archive(tmp_path, ["1-2-0000", "1-2-0001", "3-4-0000"])
    with pytest.raises(ValueError, match="2 speakers, not 3"):
        _helper().first_per_speaker(archive, 3)


@pytest.mark.logic
def test_a_private_home_holds_each_pinned_snapshot_alone_and_names_it_as_main(tmp_path: Path) -> None:
    """The private home's `main` is the pin; a snapshot of the cache that is not pinned is not in it."""
    hub, pin, other = tmp_path / "hub", "ab" * 20, "cd" * 20
    repo = hub / "models--org--model"
    for sha in (pin, other):
        (repo / "snapshots" / sha).mkdir(parents=True)
        (repo / "snapshots" / sha / "config.json").write_text(sha)
    (repo / "blobs").mkdir()
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(other)
    home = _helper().private_hf_home(tmp_path / "home", hub, {"org/model": pin})
    private = home / "hub" / "models--org--model"
    assert (private / "refs" / "main").read_text() == pin
    assert [p.name for p in (private / "snapshots").iterdir()] == [pin]
    assert (private / "snapshots" / pin / "config.json").read_text() == pin


@pytest.mark.logic
def test_a_pin_missing_from_the_cache_is_refused_naming_it(tmp_path: Path) -> None:
    """A commit the cache does not hold is not silently replaced by what `main` points at."""
    (tmp_path / "hub" / "models--org--model" / "snapshots" / ("b" * 40)).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="org/model"):
        _helper().private_hf_home(tmp_path / "home", tmp_path / "hub", {"org/model": "a" * 40})


FAKE_HUB = """import json, os, types

constants = types.SimpleNamespace(HF_HUB_CACHE=os.environ["FAKE_HUB"])


def snapshot_download(repo, revision, allow_patterns=None):
    with open(os.environ["FAKE_CALLS"], "a") as handle:
        handle.write(json.dumps([repo, revision, allow_patterns]) + "\\n")
"""


def _bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: dict[str, list[str]] | None
) -> tuple[list[list[Any]], dict[str, str]]:
    """Run `bind_private_hf_home` for one pin over a fake `huggingface_hub` and a fake 1.x resolver.

    Return the `snapshot_download` calls the fetch made and what `main` resolved to.
    """
    pin = "ab" * 20
    hub, calls = tmp_path / "hub", tmp_path / "calls.jsonl"
    (hub / "models--org--model" / "snapshots" / pin).mkdir(parents=True)
    (hub / "models--org--model" / "blobs").mkdir()
    (tmp_path / "fake" / "huggingface_hub").mkdir(parents=True)
    (tmp_path / "fake" / "huggingface_hub" / "__init__.py").write_text(FAKE_HUB)
    helper = _helper()

    def run(command: list[str], **kwargs: Any) -> Any:  # noqa: ANN401 - `subprocess.run` with the fake on its path
        env = {**os.environ, "PYTHONPATH": str(tmp_path / "fake"), "FAKE_HUB": str(hub), "FAKE_CALLS": str(calls)}
        return REAL_RUN(command, **{**kwargs, "env": env})

    def resolve_model(repo: str, ref: str) -> tuple[str, None]:
        return (
            Path(os.environ["HF_HUB_CACHE"]) / f"models--{repo.replace('/', '--')}" / "refs" / ref
        ).read_text(), None

    monkeypatch.setattr(helper.subprocess, "run", run)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    for name in ("senselab", "senselab.utils", "senselab.utils.dependencies"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["senselab.utils.dependencies"].resolve_model = resolve_model  # type: ignore[attr-defined]
    resolved = helper.bind_private_hf_home({"org/model": pin}, files)
    return [json.loads(line) for line in calls.read_text().splitlines()], resolved


@pytest.mark.logic
def test_the_binding_fetches_each_pin_with_its_patterns_and_resolves_main_to_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each pin is fetched by its commit with the patterns given (all when none), then `main` resolves to it offline."""
    pin = "ab" * 20
    fetched, resolved = _bound(tmp_path, monkeypatch, {"org/model": ["*.json", "*.bin"]})
    assert fetched == [["org/model", pin, ["*.json", "*.bin"]]] and resolved == {"org/model": pin}
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["HF_HOME"] != str(tmp_path / "hub") and os.environ["HF_HUB_CACHE"].startswith(
        os.environ["HF_HOME"]
    )
    whole, _ = _bound(tmp_path / "again", monkeypatch, None)
    assert whole == [["org/model", pin, None]]
