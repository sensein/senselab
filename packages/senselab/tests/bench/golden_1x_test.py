"""The helper both 1.x golden scripts share: float32 loads, the recorded dtype, hex records and the utterances."""

import importlib.util
import io
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy
import pytest

torch = pytest.importorskip("torch")
soundfile = pytest.importorskip("soundfile")

HELPER = Path(__file__).resolve().parents[4] / "benchmarks" / "golden_1x.py"


def _helper() -> Any:  # noqa: ANN401 - the helper as a module
    spec = importlib.util.spec_from_file_location("golden_1x", HELPER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.logic
def test_the_reference_loads_float32_whatever_the_checkpoint_dtype() -> None:
    """A load that names no dtype is given float32, and a caller's other arguments pass through."""
    seen: list[dict[str, Any]] = []

    class Auto:
        @classmethod
        def from_pretrained(cls, name: str, **kwargs: Any) -> str:  # noqa: ANN401 - the third-party signature
            """Record the call."""
            seen.append({"name": name, **kwargs})
            return name

    _helper().float32_loads(Auto)
    assert Auto.from_pretrained("org/m", revision="r") == "org/m"
    assert seen == [{"name": "org/m", "revision": "r", "dtype": torch.float32}]


@pytest.mark.logic
def test_the_recorded_dtype_is_the_one_every_loaded_model_has_and_none_or_a_mix_is_refused() -> None:
    """The record names one dtype; no model, or two dtypes, is an error rather than a guess."""
    helper = _helper()
    same = {"a": SimpleNamespace(dtype=torch.float32), "b": SimpleNamespace(dtype=torch.float32)}
    assert helper.loaded_dtype(same) == "torch.float32"
    with pytest.raises(ValueError, match="dtype"):
        helper.loaded_dtype({})
    with pytest.raises(ValueError, match="dtype"):
        helper.loaded_dtype({**same, "c": SimpleNamespace(dtype=torch.float16)})


@pytest.mark.logic
def test_hex_keeps_every_digit_and_the_utterances_are_the_first_flacs_in_archive_order(tmp_path: Path) -> None:
    """A record is little-endian float64 hex; `utterances` stops at the count and refuses another rate."""
    helper = _helper()
    values = numpy.array([0.1, -2.5], dtype=numpy.float32)
    assert numpy.frombuffer(bytes.fromhex(helper.hex_of(values)), dtype="<f8").tolist() == values.astype(float).tolist()
    assert helper.hex_of(torch.tensor([1.0])) == helper.hex_of(numpy.array([1.0]))
    archive = tmp_path / "a.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, rate in (("b/two.flac", 16000), ("a/one.flac", 16000), ("c/three.flac", 8000)):
            buffer = io.BytesIO()
            soundfile.write(buffer, numpy.zeros(160, dtype=numpy.float32), rate, format="WAV")
            info = tarfile.TarInfo(name)
            info.size = buffer.tell()
            buffer.seek(0)
            tar.addfile(info, buffer)
    assert [n for n, _ in helper.utterances(archive, 2)] == ["two", "one"]
    with pytest.raises(AssertionError, match="8000"):
        helper.utterances(archive, 3)


def _tar_of(path: Path, names: list[str]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name in names:
            buffer = io.BytesIO()
            soundfile.write(buffer, numpy.zeros(160, dtype=numpy.float32), 16000, format="WAV")
            info = tarfile.TarInfo(name)
            info.size = buffer.tell()
            buffer.seek(0)
            tar.addfile(info, buffer)
    return path


@pytest.mark.logic
def test_first_per_speaker_takes_each_speakers_first_utterance_in_archive_order(tmp_path: Path) -> None:
    """LibriSpeech names are `speaker-chapter-utterance`: the first of each distinct speaker, up to the count."""
    archive = _tar_of(tmp_path / "a.tar.gz", ["d/1-2-0.flac", "d/1-2-1.flac", "d/3-4-0.flac", "d/5-6-0.flac"])
    assert [n for n, _ in _helper().first_per_speaker(archive, 2)] == ["1-2-0", "3-4-0"]
    with pytest.raises(ValueError, match="speakers"):
        _helper().first_per_speaker(archive, 4)


@pytest.mark.logic
def test_a_private_hf_home_resolves_main_to_the_pin_and_shows_no_other_snapshot(tmp_path: Path) -> None:
    """`main` of each pinned repository is the pin in the private cache, which holds that snapshot alone."""
    pin, other = "a" * 40, "b" * 40
    default = tmp_path / "default"
    repo = default / "models--org--m"
    for sha in (pin, other):
        (repo / "snapshots" / sha).mkdir(parents=True)
        (repo / "snapshots" / sha / "w.bin").write_text(sha)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(other)
    private = _helper().private_hf_home(tmp_path / "job", default, {"org/m": pin})
    hub = private / "hub" / "models--org--m"
    assert (hub / "refs" / "main").read_text() == pin
    assert [p.name for p in (hub / "snapshots").iterdir()] == [pin]
    assert (hub / "snapshots" / pin / "w.bin").read_text() == pin
    with pytest.raises(FileNotFoundError, match="org/x"):
        _helper().private_hf_home(tmp_path / "job2", default, {"org/x": pin})
