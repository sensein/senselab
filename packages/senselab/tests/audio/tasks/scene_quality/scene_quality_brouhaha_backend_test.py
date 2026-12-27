"""The `brouhaha` backend of `audio.scene_quality`: its frames, faults, model and the isolated worker's contract."""

import sys
from fractions import Fraction
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.scene_quality import brouhaha as bh
from senselab.audio.tasks.scene_quality import (
    brouhaha_backend,  # noqa: F401 - declares the backend
)
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.results import Intervals
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.workers import RealWorkers, fake_parameters
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, FaultClass, ResourceFault

LOCK_RECORDS = packaged_lock_records("senselab")
HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
RATE = 16_000
SAMPLE_NS = 1_000_000_000 // RATE
PARAMS: dict[str, Any] = {"backend_params": {}}


def _audio(samples: int, rate: int = RATE, channels: int = 1, seed: int = 0) -> Audio:
    x = (0.3 * numpy.random.default_rng(seed).uniform(-1, 1, samples)).astype(numpy.float32)
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


class Frames:
    """A model that returns `frames` for every audio, on the real model's frame step."""

    step_samples = bh.FRAME_STEP_SAMPLES

    def __init__(self, frames: numpy.ndarray) -> None:
        """Hold the `frames` every audio gets."""
        self._frames = frames

    def frames(self, samples: numpy.ndarray) -> numpy.ndarray:  # noqa: ARG002
        """Return the held frames."""
        return self._frames


def _run(  # noqa: PLR0913 - the items, the injected faults, the model and the backend params
    items: list[dict[str, Any]],
    faults: dict[str, Any] | None = None,
    model: object | None = None,
    **backend: Any,  # noqa: ANN401
) -> list[dict[str, Any]]:
    state = bh.load({"stub": True, "device": "cpu"}) if model is None else bh.State(model)
    return bh.handle(state, items, {"backend_params": backend, **({FAULT_KEY: faults} if faults else {})})


def _frames(result: dict[str, Any]) -> Intervals:
    out = from_wire_form(result["outputs"]["frames"])
    assert isinstance(out, Intervals)
    return out


def _values(result: dict[str, Any]) -> numpy.ndarray:
    values = _frames(result).values
    assert values is not None
    return values


@pytest.mark.contract
def test_output_is_one_row_per_frame_with_a_column_each_for_vad_snr_and_c50() -> None:
    """The output round-trips as `intervals@3.0` on the input's clock, in the model's frame step, finite columns."""
    audio = _audio(16_000)
    out = _frames(_run([_item("a", audio)])[0])
    assert out.clock_id == audio.anchor.clock_id and out.time_step_ns == bh.FRAME_STEP_SAMPLES * SAMPLE_NS
    assert out.value_names == ("vad", "snr", "c50") and out.value_units == ("1", "dB", "dB")
    values = _values(_run([_item("a", audio)])[0])
    assert values.shape == (len(out.start_ns), 3) and numpy.isfinite(values).all()
    assert list(out.label) == list(range(len(out.start_ns)))


def _centred_cells(frames: int, duration_ns: int) -> tuple[list[int], list[int]]:
    """Each frame's step cell centred on the middle of its receptive field `[k * step, k * step + field)`, clamped."""
    step, field = bh.FRAME_STEP_SAMPLES, bh.RECEPTIVE_FIELD_SAMPLES
    centres = [(Fraction(field, 2) + k * step) * SAMPLE_NS for k in range(frames)]
    half = Fraction(step, 2) * SAMPLE_NS

    def clamped(t: Fraction) -> int:
        return int(max(Fraction(0), min(Fraction(duration_ns), t)))

    return [clamped(c - half) for c in centres], [clamped(c + half) for c in centres]


@pytest.mark.logic
@pytest.mark.parametrize("samples", [991, 992, 1_260, 1_261, 2_700, 2_701, 16_000, 100_001])
def test_each_frame_is_a_step_cell_centred_on_its_receptive_field_and_clamped_to_the_audio(samples: int) -> None:
    """Row k is the step cell centred on `k * step + field / 2`, at lengths that are not a step multiple."""
    out = _frames(_run([_item("a", _audio(samples))])[0])
    starts, ends = _centred_cells(bh.StubModel.frame_count(samples), samples * SAMPLE_NS)
    assert list(out.start_ns) == starts and list(out.end_ns) == ends
    assert out.end_ns[-1] == samples * SAMPLE_NS and (out.start_ns <= out.end_ns).all()


@pytest.mark.logic
def test_frames_do_not_depend_on_their_batch_mates() -> None:
    """Items of different durations, alone or together, give the same frames."""
    short, long = _item("s", _audio(1_500, seed=1)), _item("l", _audio(40_000, seed=2))
    together = _run([short, long])
    for mate, item in zip(together, (short, long), strict=True):
        [alone] = _run([item])
        assert numpy.array_equal(_values(mate), _values(alone))
        assert numpy.array_equal(_frames(mate).start_ns, _frames(alone).start_ns)
    assert not numpy.array_equal(_values(together[0])[:1], _values(together[1])[:1])


@pytest.mark.logic
@pytest.mark.parametrize(
    ("audio", "text"),
    [(_audio(2_000, channels=2), "mono"), (_audio(2_000, rate=8_000), "16000 Hz")],
    ids=["stereo", "rate"],
)
def test_unsupported_audio_is_a_content_fault(audio: Audio, text: str) -> None:
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _run([_item("a", audio)])
    assert isinstance(result["error"], ContentFault) and text in str(result["error"])


@pytest.mark.logic
def test_input_shorter_than_the_receptive_field_is_a_content_fault() -> None:
    """One sample under the model's receptive field is a content fault; the receptive field itself gives a frame."""
    short, ok = _run(
        [_item("s", _audio(bh.RECEPTIVE_FIELD_SAMPLES - 1)), _item("o", _audio(bh.RECEPTIVE_FIELD_SAMPLES))]
    )
    assert bh.RECEPTIVE_FIELD_SAMPLES == 991 and bh.MIN_INPUT_NS == 991 * SAMPLE_NS
    assert isinstance(short["error"], ContentFault) and len(_frames(ok).start_ns) >= 1


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _audio(3_000 + 100 * n, seed=n)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert numpy.array_equal(_values(faulted[2]), _values(clean[2]))


@pytest.mark.logic
def test_the_backend_takes_no_params() -> None:
    """A backend param is an error, not ignored: the backend declares none."""
    with pytest.raises(ValueError, match="bogus"):
        _run([_item("a", _audio(2_000))], bogus=1)
    spec = next(b for b in REGISTRY.backends("audio.scene_quality") if b.name == "brouhaha")
    assert not spec.params.model_fields


@pytest.mark.logic
@pytest.mark.parametrize("bad", [numpy.nan, numpy.inf])
def test_a_model_output_that_is_not_finite_is_a_fault_not_a_value(bad: float) -> None:
    """A NaN or infinite frame fails the item: nothing stands in for the missing measurement."""
    out = numpy.zeros((bh.StubModel.frame_count(2_000), 3))
    out[2, 1] = bad
    [result] = _run([_item("a", _audio(2_000))], model=Frames(out))
    assert isinstance(result["error"], ValueError) and "finite" in str(result["error"])


@pytest.mark.logic
@pytest.mark.parametrize("shape", [(0, 3), (5, 2), (5,), (5, 4)])
def test_a_model_output_of_another_shape_is_a_fault(shape: tuple[int, ...]) -> None:
    """No frames, or not the three columns, fails the item."""
    [result] = _run([_item("a", _audio(2_000))], model=Frames(numpy.zeros(shape)))
    assert isinstance(result["error"], ValueError) and str(shape) in str(result["error"])


class Extra:
    """A model that returns `extra` more frames than the audio's step cells, on the real model's frame step."""

    step_samples = bh.FRAME_STEP_SAMPLES

    def __init__(self, extra: int) -> None:
        """Return `extra` frames past the step cells."""
        self._extra = extra

    def frames(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return one frame per step cell, each of its index, and the extra ones."""
        rows = bh.StubModel.frame_count(samples.size) + self._extra
        return numpy.column_stack([numpy.arange(rows), numpy.arange(rows), numpy.arange(rows)]).astype(numpy.float64)


SWEEP = [*range(bh.RECEPTIVE_FIELD_SAMPLES, 4_000, 7), 96_000, 96_120, 216_000, 240_000, 288_000, 432_000]
"""Lengths from the receptive field on in steps of 7, and the six at which the real model returns one frame more."""


@pytest.mark.logic
@pytest.mark.parametrize("extra", [0, 1])
def test_the_rows_are_the_audio_s_frames_whether_or_not_the_model_returns_a_frame_past_the_step_cells(
    extra: int,
) -> None:
    """A frame past the audio's step cells is dropped: a row per frame of the audio, the last ending with it."""
    for samples in SWEEP:
        [result] = _run([_item("a", _audio(samples))], model=Extra(extra))
        out, values = _frames(result), _values(result)
        cells = bh.StubModel.frame_count(samples)
        assert list(out.start_ns) == _centred_cells(cells, samples * SAMPLE_NS)[0], samples
        assert out.end_ns[-1] == samples * SAMPLE_NS, samples
        assert list(values[:, 0]) == list(range(cells)), samples
    assert len({n % bh.FRAME_STEP_SAMPLES for n in SWEEP}) == bh.FRAME_STEP_SAMPLES


@pytest.mark.logic
@pytest.mark.parametrize("extra", [-1, 2, 5])
def test_fewer_frames_than_step_cells_or_more_than_one_extra_is_a_fault(extra: int) -> None:
    """Only a frame past the step cells is dropped; a gap or a further surplus is not a grid this task describes."""
    [result] = _run([_item("a", _audio(3_000))], model=Extra(extra))
    assert isinstance(result["error"], ValueError) and "step cells" in str(result["error"])


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": bh.MODEL_ID, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            bh.load(init)


def _install(
    monkeypatch: pytest.MonkeyPatch, seen: dict[str, Any], step: float = 270 / RATE, duration: float = 991 / RATE
) -> None:
    class Inference:
        def __init__(self, model: Any, device: Any) -> None:  # noqa: ANN401
            seen["inference"] = (model, str(device))

    class Net:
        receptive_field = SimpleNamespace(step=step, duration=duration)
        parameters = staticmethod(fake_parameters)

        @classmethod
        def from_pretrained(cls, checkpoint: Any) -> "Net":  # noqa: ANN401
            seen["checkpoint"] = checkpoint
            return cls()

    def download(repo: str, filename: str, revision: str) -> str:
        seen["download"] = (repo, filename, revision)
        return "/cache/pytorch_model.bin"

    modules = {
        "huggingface_hub": SimpleNamespace(hf_hub_download=download),
        "pyannote": SimpleNamespace(),
        "pyannote.audio": SimpleNamespace(Model=Net),
        "brouhaha": SimpleNamespace(),
        "brouhaha.inference": SimpleNamespace(BrouhahaInference=Inference),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.logic
def test_the_detector_loads_the_checkpoint_at_the_commit_and_reads_the_frame_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The load names the 40-hex commit, builds the model from that local file and takes the step from the model."""
    pytest.importorskip("torch")
    seen: dict[str, Any] = {}
    _install(monkeypatch, seen)
    commit = "a" * 40
    detector = bh.Detector({"source": "hf", "id": bh.MODEL_ID, "identity": commit}, "cpu", "float32")
    assert seen["download"] == (bh.MODEL_ID, bh.CHECKPOINT, commit) and seen["checkpoint"] == "/cache/pytorch_model.bin"
    assert seen["inference"][1] == "cpu" and detector.step_samples == bh.FRAME_STEP_SAMPLES


@pytest.mark.logic
@pytest.mark.parametrize("step", [0.0173, 0.0, 1 / RATE / 2])
def test_a_frame_step_that_is_not_whole_samples_is_refused_at_load(
    step: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows are placed on the step, so a model whose step is no whole number of samples fails the load."""
    pytest.importorskip("torch")
    _install(monkeypatch, {}, step)
    with pytest.raises(ValueError, match="frame step"):
        bh.Detector({"source": "hf", "id": bh.MODEL_ID, "identity": "a" * 40}, "cpu", "float32")


@pytest.mark.logic
@pytest.mark.parametrize("duration", [990 / RATE, 1_000 / RATE, 0.0])
def test_a_receptive_field_other_than_the_declared_minimum_is_refused_at_load(
    duration: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`min_input_ns` is the model's receptive field, so a model whose field differs is not the one it declares."""
    pytest.importorskip("torch")
    _install(monkeypatch, {}, duration=duration)
    with pytest.raises(ValueError, match="receptive field"):
        bh.Detector({"source": "hf", "id": bh.MODEL_ID, "identity": "a" * 40}, "cpu", "float32")


@pytest.mark.logic
def test_the_detector_runs_the_in_memory_waveform_through_the_inference_and_returns_float64_frames() -> None:
    """The inference gets a `(1, n)` float32 waveform and its rate; the frames come back `(frames, 3)` float64."""
    torch = pytest.importorskip("torch")
    seen: list[Any] = []

    def inference(file: dict[str, Any]) -> Any:  # noqa: ANN401
        seen.append((tuple(file["waveform"].shape), file["waveform"].dtype, file["sample_rate"]))
        return SimpleNamespace(data=numpy.ones((4, 3), dtype=numpy.float32))

    detector = bh.Detector.__new__(bh.Detector)
    detector.inference, detector.step_samples = inference, bh.FRAME_STEP_SAMPLES
    frames = detector.frames(numpy.zeros(2_000, dtype=numpy.float32))
    assert seen == [((1, 2_000), torch.float32, RATE)] and frames.dtype == numpy.float64 and frames.shape == (4, 3)


@pytest.mark.contract
def test_backend_serves_the_brouhaha_model_and_declares_its_isolated_env() -> None:
    """One isolated backend `brouhaha` over the catalogue's gated, default `audio.scene_quality` model."""
    spec = REGISTRY.spec("audio.scene_quality")
    assert dict(spec.inputs) == {"audio": "Audio"} and dict(spec.outputs) == {"frames": "Intervals"}
    (backend,) = [b for b in REGISTRY.backends("audio.scene_quality") if b.name == "brouhaha"]
    assert backend.models == (bh.MODEL_ID,) and backend.batch_invariant and backend.min_input_ns == bh.MIN_INPUT_NS
    assert (
        backend.env.kind == "isolated" and backend.env.name == "brouhaha" and backend.worker in backend.worker_sources
    )
    entry = CATALOGUE.entry(bh.MODEL_ID)
    assert list(entry.backends) == ["brouhaha"] and list(entry.stacks) == [backend.stack]
    assert entry.license.gated and CATALOGUE.default("audio.scene_quality").id == bh.MODEL_ID
    placed = resolve_execution(spec, entry, ExecutionProfile.load(), HOST, REGISTRY, CATALOGUE)
    assert placed.backend.name == "brouhaha"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.scene_quality::", "brouhaha::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.env
@pytest.mark.model
def test_content_fault_isolated_with_real_weights(real_worker: RealWorkers) -> None:
    """On the pinned model, in its env, a content fault leaves batch-mates' frames unchanged."""
    items = [_item(i, _audio(16_000 + 1_000 * n, seed=n)) for n, i in enumerate("abc")]
    worker = real_worker("audio.scene_quality", "brouhaha")
    clean = worker.run(items, PARAMS)
    faulted = worker.run(items, {**PARAMS, FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean) and faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert numpy.array_equal(_values(faulted[0]), _values(clean[0]))
    assert numpy.array_equal(_values(faulted[2]), _values(clean[2]))


@pytest.mark.limits
@pytest.mark.model
def test_the_real_frame_count_and_step_with_real_weights(real_worker: RealWorkers) -> None:
    """The model's frame count at lengths around its receptive field and step is the stub's, and rows tile the audio."""
    worker = real_worker("audio.scene_quality", "brouhaha")
    for samples in (991, 992, 1_260, 1_261, 16_000, 100_001, 96_000, 96_120, 216_000, 240_000, 288_000, 432_000):
        [result] = worker.run([_item("a", _audio(samples))], PARAMS)
        assert "outputs" in result, (samples, result.get("error"))
        out = _frames(result)
        assert len(out.start_ns) == bh.StubModel.frame_count(samples), samples
        assert out.end_ns[-1] == samples * SAMPLE_NS


@pytest.mark.limits
@pytest.mark.model
def test_edge_inputs_with_real_weights(real_worker: RealWorkers) -> None:
    """Silence, clipping and a long input give finite frames on the grid; audio under the receptive field is refused."""
    worker = real_worker("audio.scene_quality", "brouhaha")
    loud = Audio.from_array((40.0 * numpy.random.default_rng(1).uniform(-1, 1, 2 * RATE)).astype(numpy.float32), RATE)
    cases = {
        "silence": Audio.from_array(numpy.zeros(RATE, dtype=numpy.float32), RATE),
        "clipping": loud,
        "long": _audio(70 * RATE),
    }
    for name, audio in cases.items():
        [result] = worker.run([_item(name, audio)], PARAMS)
        assert "outputs" in result, (name, result.get("error"))
        out, values = _frames(result), _values(result)
        assert len(out.start_ns) == bh.StubModel.frame_count(audio.frames) and numpy.isfinite(values).all(), name
        assert out.end_ns[-1] == audio.frames * SAMPLE_NS, name
    [short] = worker.run([_item("short", _audio(bh.RECEPTIVE_FIELD_SAMPLES - 1))], PARAMS)
    assert short["error"]["fault"] is FaultClass.CONTENT
