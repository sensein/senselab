"""`audio.enhance` and `audio.scene_quality` against 1.x `enhance_audios` and Brouhaha frames on LibriSpeech."""

import importlib
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, cast

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.enhancement import speechbrain as sf
from senselab.audio.tasks.scene_quality import brouhaha as bh
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.compare import RunConfigFile, Threshold
from senselab_core.runtime.fetch import DataManifest, default_cache_root, fetch
from senselab_core.runtime.profiles import ExecutionProfile
from senselab_core.testing.consolidation import load_inventory
from senselab_core.testing.golden import check_reference, reference_python, run_golden
from senselab_core.testing.workers import RealWorkers

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
MEMBERS = HERE.parents[2] / "consolidation" / "members.yaml"
LIBRISPEECH = ROOT / "benchmarks" / "manifests" / "librispeech-test-clean.yaml"
GENERATOR = ROOT / "benchmarks" / "enhance_scene_golden_1x.py"
UTTERANCES = 3
"""How many LibriSpeech utterances each parity run compares."""
RATE = 16_000
SPLITTING_BUDGET_GB = 0.5
"""A budget whose segment (about 2.7 s) cuts each 3.3 to 5.9 s utterance into two or three."""
ONE_X_PYTHON = "ENHANCE_1X_PYTHON"
"""The variable naming the interpreter of the synced 1.x checkout of `REFERENCE_1X`."""
MODULES_1X = "senselab.audio.tasks.speech_enhancement, senselab.audio.tasks.scene_quality"
"""The 1.x modules a reference interpreter imports and a 2.x one lacks."""
REFERENCE_1X = "c4bb902b71725dd758dfad92b9f6fc182c71fef6"
"""The alpha commit the parity runs against: the 1.x parent of the Task 1 mark, which is a 2.x commit."""


def _device_params() -> list[str]:
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return ["cpu"]
    return ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def _floats(hexed: str) -> numpy.ndarray:
    return numpy.frombuffer(bytes.fromhex(hexed), dtype="<f8")


def compare_enhanced(item: Mapping[str, Any], got: Audio, bound: Threshold) -> float:
    """Check `got` against the 1.x enhanced samples of `item` and return the largest absolute difference.

    Raises:
        AssertionError: another length or rate, or a sample outside `bound`.
    """
    expected = _floats(item["enhanced"])
    assert got.sampling_rate == RATE and got.frames == len(expected), (item["id"], got.frames, len(expected))
    difference = numpy.abs(got.read()[0].astype(numpy.float64) - expected)
    assert numpy.allclose(got.read()[0], expected, rtol=bound.rtol, atol=bound.atol), (item["id"], difference.max())
    return float(difference.max())


def compare_frames(item: Mapping[str, Any], got: Intervals, bound: Threshold) -> float:
    """Check `got` against the 1.x frames of `item` and return the largest absolute difference.

    Raises:
        AssertionError: another number of frames, a row off the grid `bh.intervals` gives, or a value outside `bound`.
    """
    expected = numpy.column_stack([_floats(item[k]) for k in ("vad", "snr_db", "c50_db")])
    assert got.values is not None and got.values.shape == expected.shape, (item["id"], expected.shape)
    assert got.value_names == ("vad", "snr", "c50")
    step_ns = round(item["frame_hop_s"] * 1_000_000_000)
    samples = len(_floats(item["samples"]))
    grid = bh.intervals(expected, step_ns // bh.SAMPLE_NS, samples, "parity")
    assert got.time_step_ns == step_ns, item["id"]
    assert list(got.start_ns) == grid["start_ns"].tolist() and list(got.end_ns) == grid["end_ns"].tolist(), item["id"]
    difference = numpy.abs(got.values - expected)
    assert numpy.allclose(got.values, expected, rtol=bound.rtol, atol=bound.atol), (item["id"], difference.max(axis=0))
    return float(difference.max())


def _golden(  # noqa: PLR0913 - the kind, the model and its revision, the device, the directory and the segment
    kind: str, model: str, revision: str, device: str, directory: Path, segment_s: float
) -> dict[str, Any]:
    python = reference_python(ONE_X_PYTHON, REFERENCE_1X, MODULES_1X)
    archive = fetch(DataManifest.load(LIBRISPEECH), cache_root=default_cache_root())["test-clean.tar.gz"]
    reference = directory / f"{kind}-{device}.json"
    return run_golden(
        python,
        GENERATOR,
        archive,
        UTTERANCES,
        reference,
        kind,
        model,
        revision,
        device,
        str(segment_s),
        device=device,
    )


def _wire(name: str, samples: numpy.ndarray) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(Audio.from_array(samples[None, :], RATE))}}


def _member(name: str) -> Any:  # noqa: ANN401 - an inventory member
    (member,) = [m for g in load_inventory(MEMBERS).groups for m in g.members if m.name == name]
    return member


@pytest.fixture
def worker_on(site_profile: Callable[..., ExecutionProfile]) -> Iterator[Callable[[str, str, str], Any]]:
    """Return `make(task, backend, device)`, a started worker of that backend on that device; each is stopped after."""
    started: list[RealWorkers] = []

    def make(task: str, backend: str, device: str) -> Any:  # noqa: ANN401 - a started worker
        workers = RealWorkers(site_profile(), device)
        started.append(workers)
        return workers(task, backend)

    yield make
    for workers in started:
        workers.close()


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", _device_params())
@pytest.mark.parametrize("budget", [sf.DEFAULT_MEMORY_BUDGET_GB, SPLITTING_BUDGET_GB], ids=["default", "splitting"])
def test_member_enhance_audios_parity(  # noqa: PLR0913 - the device, the budget, the directory, the worker and the record
    device: str,
    budget: float,
    tmp_path: Path,
    worker_on: Callable[[str, str, str], Any],
    record_property: Callable[[str, object], None],
) -> None:
    """The enhanced samples equal 1.x `enhance_audios` cut at the budget's segment, within the samples threshold.

    1.x is given the budget's segment in seconds; the splitting budget cuts each utterance into several segments.
    """
    assert (_member("enhance_audios").task, _member("enhance_audios").backend) == ("audio.enhance", "sepformer")
    segment = sf.budget_segment_samples(budget)
    golden = _golden("enhance", sf.MODEL_ID, CATALOGUE.entry(sf.MODEL_ID).revision, device, tmp_path, segment / RATE)
    assert golden["dtype"] == "torch.float32"
    worker = worker_on("audio.enhance", "sepformer", device)
    bound = RunConfigFile.load().thresholds.by_name["samples"]
    worst = 0.0
    for item in golden["items"]:
        samples = _floats(item["samples"]).astype(numpy.float32)
        assert budget == sf.DEFAULT_MEMORY_BUDGET_GB or len(samples) > segment
        params = {"backend_params": {"memory_budget_gb": budget}}
        [result] = worker.run([_wire(item["id"], samples)], params)
        assert "outputs" in result, result.get("error")
        got = from_wire_form(result["outputs"]["enhanced"])
        assert isinstance(got, Audio)
        worst = max(worst, compare_enhanced(item, got, bound))
    record_property("max_abs_difference", worst)


@pytest.mark.usecase
@pytest.mark.model
@pytest.mark.parametrize("device", _device_params())
def test_brouhaha_frames_parity(
    device: str,
    tmp_path: Path,
    worker_on: Callable[[str, str, str], Any],
    record_property: Callable[[str, object], None],
) -> None:
    """The frames equal 1.x `extract_brouhaha_frames`, count and values, within the value threshold, on each device."""
    golden = _golden("scene", bh.MODEL_ID, CATALOGUE.entry(bh.MODEL_ID).revision, device, tmp_path, 1.0)
    assert golden["device"] == device and all(i["worker_cuda"] == (device == "cuda") for i in golden["items"])
    worker = worker_on("audio.scene_quality", "brouhaha", device)
    bound = RunConfigFile.load().thresholds.by_name["value"]
    worst = 0.0
    for item in golden["items"]:
        samples = _floats(item["samples"]).astype(numpy.float32)
        [result] = worker.run([_wire(item["id"], samples)], {"backend_params": {}})
        assert "outputs" in result, result.get("error")
        got = from_wire_form(result["outputs"]["frames"])
        assert isinstance(got, Intervals)
        worst = max(worst, compare_frames(item, got, bound))
    record_property("max_abs_difference", worst)


def _enhanced_item(samples: numpy.ndarray, shift: float = 0.0) -> dict[str, Any]:
    return {"id": "u", "enhanced": (samples.astype("<f8") + shift).tobytes().hex()}


def _frames_item(values: numpy.ndarray, hop: float, samples: int) -> dict[str, Any]:
    columns = {k: values[:, i].astype("<f8").tobytes().hex() for i, k in enumerate(("vad", "snr_db", "c50_db"))}
    return {"id": "u", "frame_hop_s": hop, "samples": numpy.zeros(samples, "<f8").tobytes().hex(), **columns}


def _frames(values: numpy.ndarray, samples: int, hop_samples: int = 270) -> Intervals:
    return cast(Intervals, from_wire_form(bh.intervals(values, hop_samples, samples, "c")))


def _start_aligned(values: numpy.ndarray, hop_samples: int = 270) -> Intervals:
    """The 1.x grid: row `i` is `[i * step, (i + 1) * step)`."""
    step = hop_samples * bh.SAMPLE_NS
    start = numpy.arange(len(values), dtype=numpy.int64) * step
    return Intervals(
        start_ns=start,
        end_ns=start + step,
        label=numpy.arange(len(values), dtype=numpy.int64),
        clock_id="c",
        time_step_ns=step,
        value_names=("vad", "snr", "c50"),
        value_units=("1", "dB", "dB"),
        values=values,
    )


BOUND = Threshold(rtol=0.0, atol=1e-3)


@pytest.mark.logic
def test_a_2x_interpreter_is_refused_as_the_1x_reference() -> None:
    """This environment is 2.x: it has no `senselab.audio.tasks.speech_enhancement`, so it is not a reference."""
    with pytest.raises(AssertionError, match=REFERENCE_1X):
        check_reference(sys.executable, REFERENCE_1X, MODULES_1X)


@pytest.mark.logic
def test_enhanced_samples_are_compared_in_length_rate_and_value() -> None:
    """Equal samples pass and report their largest difference; another length or a sample off by the bound fails."""
    x = numpy.linspace(-0.5, 0.5, 100, dtype=numpy.float32)
    audio = Audio.from_array(x[None, :], RATE)
    assert compare_enhanced(_enhanced_item(x), audio, BOUND) == 0.0
    assert compare_enhanced(_enhanced_item(x, 5e-4), audio, BOUND) == pytest.approx(5e-4, rel=1e-3)
    with pytest.raises(AssertionError):
        compare_enhanced(_enhanced_item(x, 5e-3), audio, BOUND)
    with pytest.raises(AssertionError):
        compare_enhanced(_enhanced_item(x[:-1]), audio, BOUND)
    with pytest.raises(AssertionError):
        compare_enhanced(_enhanced_item(x), Audio.from_array(x[None, :], 8_000), BOUND)


@pytest.mark.logic
def test_frames_are_compared_in_count_grid_and_value() -> None:
    """Equal frames pass; another count, another frame step, or a value off by more than the bound fails."""
    values = numpy.random.default_rng(0).uniform(0, 1, (7, 3))
    hop, samples = 270 / RATE, 6 * 270 + 100
    assert compare_frames(_frames_item(values, hop, samples), _frames(values, samples), BOUND) == 0.0
    with pytest.raises(AssertionError):
        compare_frames(_frames_item(values[:-1], hop, samples), _frames(values, samples), BOUND)
    with pytest.raises(AssertionError):
        compare_frames(_frames_item(values, hop, samples), _frames(values, samples, 271), BOUND)
    with pytest.raises(AssertionError):
        compare_frames(_frames_item(values + 5e-3, hop, samples), _frames(values, samples), BOUND)
    with pytest.raises(AssertionError):
        wrong = values.copy()
        wrong[3, 2] += 1.0
        compare_frames(_frames_item(wrong, hop, samples), _frames(values, samples), BOUND)
    with pytest.raises(AssertionError):
        compare_frames(_frames_item(values, hop, samples), _start_aligned(values), BOUND)
