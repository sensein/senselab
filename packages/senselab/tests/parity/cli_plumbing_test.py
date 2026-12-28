"""The parity CLI end to end, as subprocesses, on the model-free `fake.echo` task.

Every import and line of the real path runs: suite load, item preparation and input binding, the real worker client,
`items`, `run`, and the comparison of the run's outputs. A break in any of them fails here, not on the cluster.
"""

import importlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy
import pytest
import soundfile
import yaml

ROOT = Path(__file__).resolve().parents[4]
SUITE = ROOT / "benchmarks" / "suites" / "plumbing.yaml"
RUNNER = """
import dataclasses, runpy, sys
import senselab
import senselab_core.runtime.fake_backend
from senselab_core.runtime.call import packaged, use_packaged
from senselab_core.runtime.envs import EnvHandle
from senselab_core.testing.interpreter import source_tree_python

real = packaged()
host = EnvHandle(source_tree_python(), "3", "0" * 64, "0" * 64, None)


def open_env(backend, profile, device):
    env = host if backend.name == "fake" else real.open_env(backend, profile, device)
    return dataclasses.replace(env, python=host.python) if env.python == sys.executable else env


use_packaged(dataclasses.replace(real, open_env=open_env))
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _cli(script: str, *args: str | Path, ok: bool = True) -> str:
    done = subprocess.run(  # noqa: S603 - the repo's own scripts under this interpreter
        [sys.executable, "-c", RUNNER, str(ROOT / script), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=50,
        check=False,
    )
    assert (done.returncode == 0) == ok, done.stderr[-3000:]
    return done.stderr


@pytest.mark.logic
def test_cli_items_run_compare_end_to_end(tmp_path: Path) -> None:
    """`items` and `run` complete, and the run's alone and one-request outputs agree under the packaged thresholds."""
    common: list[str | Path] = [
        "--suite",
        SUITE,
        "--benchmark",
        "echo",
        "--backend",
        "fake",
        "--data-cache",
        tmp_path / "data",
    ]
    items = tmp_path / "items.json"
    _cli("benchmarks/parity_reference.py", "items", *common, "--work", tmp_path / "work", "--out", items)
    document = json.loads(items.read_text("utf-8"))
    assert document["task"] == "fake.echo" and document["items"]
    outputs = tmp_path / "outputs.json"
    _cli(
        "benchmarks/parity_reference.py",
        "run",
        *common,
        "--execution",
        "laptop",
        "--sha",
        "a" * 40,
        "--job",
        "2",
        "--work",
        tmp_path / "work",
        "--items",
        items,
        "--out",
        outputs,
    )
    ran: dict[str, Any] = json.loads(outputs.read_text("utf-8"))
    assert (ran["format"], ran["flatten"]) == ("parity-outputs@4.0", "flatten@2")
    assert _parity().load_outputs(outputs).items
    stale = tmp_path / "stale-outputs.json"
    stale.write_text(json.dumps({**ran, "format": "parity-outputs@1.0"}), "utf-8")
    with pytest.raises(_parity().ParityError, match="re-?generate it") as raised:
        _parity().load_outputs(stale)
    assert str(stale) in str(raised.value)
    assert {i["id"] for i in ran["items"]} == set(document["items"])
    assert all(set(i["batches"]) == {"1", "N"} and i["split"] == "heldout" for i in ran["items"])
    config = tmp_path / "run.yaml"
    config.write_text("thresholds:\n  embedding:\n    atol: 2\n", "utf-8")
    decided = tmp_path / "comparison.json"
    _cli("benchmarks/parity_reference.py", "compare", outputs, "--config", config, "--out", decided)
    record: dict[str, Any] = json.loads(decided.read_text("utf-8"))
    run_config = importlib.import_module("senselab_core.runtime.compare").RunConfigFile
    assert record["format"] == "parity-comparison@1.1" and record["against"] == "batch"
    assert record["mismatches"] == {}
    assert (
        record["thresholds"]
        == run_config.load(config).thresholds.canonical_digest()
        != run_config.load().thresholds.canonical_digest()
    )


def _parity() -> Any:  # noqa: ANN401
    """The parity script, loaded once in this process."""
    if "parity_reference_cli_test" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "parity_reference_cli_test", ROOT / "benchmarks" / "parity_reference.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules["parity_reference_cli_test"]


SOURCE_RATE, TARGET_RATE, SECONDS = 16_000, 8_000, 0.25


def _resampled_run(tmp_path: Path) -> tuple[Path, list[str]]:
    """Run `resample-items` and `resample-run` over two held-out wav files; return (the outputs file, the item ids)."""
    parity = _parity()
    ids = [i for i in (f"u{k}" for k in range(40)) if parity.split_of(i) == "heldout"][:2]
    audio = tmp_path / "audio"
    audio.mkdir()
    t = numpy.arange(int(SOURCE_RATE * SECONDS)) / SOURCE_RATE
    for n, i in enumerate(ids):
        soundfile.write(audio / f"{i}.wav", 0.5 * numpy.sin(2 * numpy.pi * (300.0 + 100 * n) * t), SOURCE_RATE)
    embeddings = {"benchmark": "echo", "items": {i: {"audio": str(audio / f"{i}.wav")} for i in ids}}
    (tmp_path / "embeddings-items.json").write_text(json.dumps(embeddings), "utf-8")
    items, outputs = tmp_path / "resample-items.json", tmp_path / "outputs.json"
    _cli(
        "benchmarks/parity_reference.py",
        "resample-items",
        tmp_path / "embeddings-items.json",
        "--target-rate",
        str(TARGET_RATE),
        "--out",
        items,
    )
    _cli(
        "benchmarks/parity_reference.py",
        "resample-run",
        items,
        "--suite",
        SUITE,
        "--execution",
        "laptop",
        "--sha",
        "a" * 40,
        "--job",
        "2",
        "--out",
        outputs,
    )
    return outputs, ids


@pytest.mark.logic
def test_cli_resample_items_adds_broadband_items_only_where_the_source_rate_is_not_the_audios_own(
    tmp_path: Path,
) -> None:
    """At a source rate other than the audio's, the items are the derived audio plus noise and a chirp at that rate."""
    audio = tmp_path / "a.wav"
    soundfile.write(audio, numpy.sin(numpy.arange(1600) / 7.0), SOURCE_RATE, subtype="FLOAT")
    (tmp_path / "e.json").write_text(json.dumps({"benchmark": "echo", "items": {"u": {"audio": str(audio)}}}), "utf-8")
    base: list[str | Path] = [
        "resample-items",
        tmp_path / "e.json",
        "--target-rate",
        "8000",
    ]
    own, other = tmp_path / "own.json", tmp_path / "other.json"
    _cli(
        "benchmarks/parity_reference.py",
        *base,
        "--source-rate",
        str(SOURCE_RATE),
        "--audio-dir",
        tmp_path / "d1",
        "--out",
        own,
    )
    _cli(
        "benchmarks/parity_reference.py",
        *base,
        "--source-rate",
        "44100",
        "--audio-dir",
        tmp_path / "d2",
        "--out",
        other,
    )
    assert list(json.loads(own.read_text("utf-8"))["items"]) == ["u"]
    items = json.loads(other.read_text("utf-8"))["items"]
    assert sorted(i.split("-", 1)[1] for i in items if i != "u") == ["chirp-44100", "noise-44100"] and "u" in items
    assert all(soundfile.info(v["audio"]).samplerate == 44100 for v in items.values())  # noqa: PLR2004


@pytest.mark.logic
def test_cli_resample_run_answers_each_item_at_the_target_rate(tmp_path: Path) -> None:
    """`resample-run` runs the real `numpy-sinc` worker over the files: each item is a regular group at the new rate."""
    outputs, ids = _resampled_run(tmp_path)
    ran = _parity().load_outputs(outputs)
    assert (ran.task, ran.backend, ran.not_placeable) == ("signal.resample", "numpy-sinc", None)
    assert sorted(i.id for i in ran.items) == sorted(ids)
    for item in ran.items:
        assert set(item.batches) == {"1", "N"}
        assert item.batches["1"]["series.sampling_rate"] == [float(TARGET_RATE)]
        data = _parity().internalize(item.batches["1"], [outputs.parent / "arrays"])["series.data"]
        assert len(data) == int(TARGET_RATE * SECONDS)


@pytest.mark.logic
def test_cli_resample_compare_judges_the_run_against_the_1x_samples(tmp_path: Path) -> None:
    """The run's own samples agree as the 1.x reference; a 1.x reference that differs makes `compare` disagree."""
    outputs, _ = _resampled_run(tmp_path)
    parity = _parity()
    ran = parity.load_outputs(outputs)
    for name, shift in (("same", 0.0), ("other", 0.01)):
        records = tmp_path / name
        records.mkdir()
        for item in ran.items:
            held = parity.internalize(item.batches["1"], [outputs.parent / "arrays"])
            samples = numpy.asarray(held["series.data"]) + shift
            record = {
                "task": "signal.resample",
                "samples": [samples.tolist()],
                "sampling_rate": TARGET_RATE,
                "senselab_file": "/checkout-1x/src/senselab/__init__.py",
            }
            (records / f"{item.id}.json").write_text(json.dumps(record), "utf-8")
        _cli(
            "benchmarks/parity_reference.py",
            "convert",
            records,
            "--suite",
            SUITE,
            "--benchmark",
            "echo",
            "--task",
            "signal.resample",
            "--backend",
            "numpy-sinc",
            "--checkout-1x",
            "/checkout-1x",
            "--alpha-sha",
            "f" * 40,
            "--job",
            "1",
            "--parity-dir",
            tmp_path / name,
        )
        _cli(
            "benchmarks/parity_reference.py",
            "compare",
            outputs,
            "--reference",
            parity.reference_path(tmp_path / name, "signal.resample", "numpy-sinc"),
            "--out",
            tmp_path / f"{name}-comparison.json",
        )
    decided = {
        n: json.loads((tmp_path / f"{n}-comparison.json").read_text("utf-8"))["mismatches"] for n in ("same", "other")
    }
    assert decided["same"] == {} and set(decided["other"]) == {i.id for i in ran.items}


@pytest.mark.logic
def test_cli_items_records_the_task_default_model(tmp_path: Path) -> None:
    """`items` for a model-free backend (speech_to_text `transformers`) records the default model and the params."""
    suite = tmp_path / "asr.yaml"
    entry = {"name": "asr", "adapter": "echo_payloads", "items": 12, "task": "audio.speech_to_text", "metric": "none"}
    suite.write_text(yaml.safe_dump({"format": "benchmark-suite@1.0", "name": "asr", "benchmarks": [entry]}))
    items = tmp_path / "items.json"
    _cli(
        "benchmarks/parity_reference.py",
        "items",
        "--suite",
        suite,
        "--benchmark",
        "asr",
        "--backend",
        "transformers",
        "--data-cache",
        tmp_path / "data",
        "--work",
        tmp_path / "work",
        "--out",
        items,
    )
    importlib.import_module("senselab")
    packaged = importlib.import_module("senselab_core.runtime.call").packaged
    default = packaged().catalogue.default("audio.speech_to_text")
    document = json.loads(items.read_text("utf-8"))
    assert document["model"] == {"id": default.id, "revision": default.revision}
    assert document["params"] == {"language": None, "timestamps": "word"}
    assert document["backend_params"] == {
        "max_new_tokens": 444,
        "accept_cut_off": False,
        "chunk_length_s": 30,
        "batch_size": None,
        "min_language_probability": 0.8,
    }
