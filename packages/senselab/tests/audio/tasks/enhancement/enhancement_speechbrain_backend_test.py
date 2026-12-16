"""The `sepformer` backend of `audio.enhance`: its enhanced audio, segments, peak, faults, model and worker contract."""

import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from pydantic import ValidationError
from senselab._api.packaged import CATALOGUE
from senselab.audio.tasks.enhancement import speechbrain as sf
from senselab.audio.tasks.enhancement.speechbrain_backend import SepformerParams
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime import request_reports
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.licenses import packaged_lock_records
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.testing.contracts import contract_cases
from senselab_core.testing.workers import RealWorkers
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, FaultClass, ResourceFault

LOCK_RECORDS = packaged_lock_records("senselab")
HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
RATE = 16_000
DEFAULTS: dict[str, Any] = {"segment_s": 10.0, "silence_peak": 1e-4}
SILENCE_PEAK = 1e-4
PARAMS: dict[str, Any] = {"backend_params": DEFAULTS}


def _signal(samples: int, seed: int = 0, gain: float = 0.3) -> numpy.ndarray:
    return (gain * numpy.random.default_rng(seed).uniform(-1, 1, samples)).astype(numpy.float32)


def _audio(samples: int | numpy.ndarray, rate: int = RATE, channels: int = 1, seed: int = 0) -> Audio:
    x = _signal(samples, seed) if isinstance(samples, int) else samples
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


class Shorter:
    """A model that drops the last sample of every segment."""

    def separate(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return `samples` without the last one."""
        return samples[:-1]


def _run(  # noqa: PLR0913 - the items, the injected faults, the model and the backend params
    items: list[dict[str, Any]],
    faults: dict[str, Any] | None = None,
    model: object | None = None,
    **backend: Any,  # noqa: ANN401
) -> list[dict[str, Any]]:
    state = sf.load({"stub": True, "device": "cpu"}) if model is None else sf.State(model)
    params = {"backend_params": {**DEFAULTS, **backend}, **({FAULT_KEY: faults} if faults else {})}
    results: list[dict[str, Any]] = sf.handle(state, items, params)
    return results


def _enhanced(result: dict[str, Any]) -> Audio:
    out = from_wire_form(result["outputs"]["enhanced"])
    assert isinstance(out, Audio)
    return out


def _stub(x: numpy.ndarray) -> numpy.ndarray:
    """What the stub model returns for one segment."""
    separated: numpy.ndarray = sf.StubModel().separate(x)
    return separated


@pytest.mark.contract
def test_output_is_audio_of_the_inputs_rate_length_and_clock() -> None:
    """The output round-trips as `audio@3.0`: the input's rate, channel layout, length and clock, held samples."""
    audio = _audio(5_001)
    out = _enhanced(_run([_item("a", audio)])[0])
    assert out.sampling_rate == audio.sampling_rate and out.frames == audio.frames
    assert out.channels == audio.channels and out.anchor == audio.anchor
    assert out.group.data is not None and out.group.data.dtype == numpy.float32


@pytest.mark.logic
@pytest.mark.parametrize("samples", [16, 17, 23, 1_000, 15_999, 16_000, 16_001, 47_999])
def test_length_is_preserved_at_lengths_that_are_no_multiple_of_a_frame_or_segment(samples: int) -> None:
    """The enhanced audio has the input's length at the minimum, one past it and around the segment boundaries."""
    out = _enhanced(_run([_item("a", _audio(samples))], segment_s=1.0)[0])
    assert out.frames == samples


@pytest.mark.logic
def test_a_segment_is_enhanced_alone_and_the_segments_are_joined() -> None:
    """With `segment_s` 1 s a 2.5 s input is three segments (1 s, 1 s, 0.5 s) each through the model, then joined."""
    x = _signal(40_000)
    out = _enhanced(_run([_item("a", _audio(x))], segment_s=1.0)[0]).read()[0]
    joined = numpy.concatenate([_stub(x[s:e]) for s, e in ((0, 16_000), (16_000, 32_000), (32_000, 40_000))])
    peak_in, peak_out = float(numpy.abs(x).max()), float(numpy.abs(joined).max())
    assert numpy.array_equal(out, joined * numpy.float32(min(peak_in / peak_out, 1.0)))
    one_segment = _enhanced(_run([_item("a", _audio(x))], segment_s=3.0)[0]).read()[0]
    assert not numpy.array_equal(out, one_segment)


@pytest.mark.logic
@pytest.mark.parametrize("tail", [1, 15])
def test_a_tail_too_short_for_the_model_joins_the_segment_before_it(tail: int) -> None:
    """A last segment under the model's minimum is not passed through unenhanced: it is part of the one before."""
    x = _signal(16_000 + tail)
    out = _enhanced(_run([_item("a", _audio(x))], segment_s=1.0)[0]).read()[0]
    whole = _stub(x)
    assert numpy.array_equal(
        out, whole * numpy.float32(min(float(numpy.abs(x).max()) / float(numpy.abs(whole).max()), 1))
    )


@pytest.mark.logic
def test_a_tail_of_exactly_the_minimum_is_its_own_segment() -> None:
    """A last segment of the model's minimum length is enhanced as a segment of its own."""
    assert sf.segment_bounds(16_000 + sf.MIN_INPUT_SAMPLES, 16_000) == [(0, 16_000), (16_000, 16_000 + 16)]
    assert sf.segment_bounds(16_000 + sf.MIN_INPUT_SAMPLES - 1, 16_000) == [(0, 16_000 + 15)]


@pytest.mark.logic
@pytest.mark.parametrize("seg", [16, 17, 100, 16_000])
@pytest.mark.parametrize("frames", [16, 17, 31, 32, 33, 99, 100, 101, 15_999, 16_000, 16_001, 48_007])
def test_segments_cover_the_audio_in_order_each_at_least_the_minimum(frames: int, seg: int) -> None:
    """For any length and segment size: contiguous cover, every segment at least the minimum and under seg + minimum."""
    bounds = sf.segment_bounds(frames, seg)
    assert bounds[0][0] == 0 and bounds[-1][1] == frames
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:], strict=False))
    assert all(sf.MIN_INPUT_SAMPLES <= e - s < seg + sf.MIN_INPUT_SAMPLES for s, e in bounds)


@pytest.mark.logic
def test_the_output_never_exceeds_the_inputs_peak() -> None:
    """The enhanced peak is the input's when the model's output is louder: the stub doubles, the gain halves it."""
    x = _signal(8_000, gain=0.6)
    out = _enhanced(_run([_item("a", _audio(x))])[0]).read()
    assert numpy.abs(out).max() == pytest.approx(numpy.abs(x).max(), rel=1e-6)


@pytest.mark.logic
def test_a_quieter_output_is_not_amplified() -> None:
    """The gain only attenuates: a model output below the input's peak is returned as the model gave it."""
    x = _signal(8_000)
    out = _enhanced(_run([_item("a", _audio(x))], model=sf.StubModel(0.25))[0]).read()[0]
    assert numpy.array_equal(out, sf.StubModel(0.25).separate(x))


@pytest.mark.logic
def test_silent_input_gives_exact_silence_and_just_above_the_threshold_does_not() -> None:
    """An input whose peak is under `SILENCE_PEAK` is returned as zeros; a peak at it is enhanced."""
    peak = 2.0**-14
    quiet = numpy.full(1_000, peak / 2, dtype=numpy.float32)
    at = numpy.full(1_000, peak, dtype=numpy.float32)
    assert not _enhanced(_run([_item("q", _audio(quiet))], silence_peak=peak)[0]).read().any()
    assert _enhanced(_run([_item("t", _audio(at))], silence_peak=peak)[0]).read().any()
    assert _enhanced(_run([_item("n", _audio(quiet))], silence_peak=peak / 4)[0]).read().any()
    assert not _enhanced(_run([_item("z", _audio(numpy.zeros(1_000, dtype=numpy.float32)))])[0]).read().any()


@pytest.mark.logic
def test_an_output_of_zero_peak_is_returned_unscaled() -> None:
    """A model that returns silence for audible input is not divided by its zero peak."""
    out = _enhanced(_run([_item("a", _audio(2_000))], model=sf.StubModel(0.0))[0]).read()
    assert not out.any()


@pytest.mark.logic
def test_an_output_of_another_length_than_its_segment_is_a_fault() -> None:
    """A model that drops samples would shift every later one: it fails the item rather than return a shorter audio."""
    [result] = _run([_item("a", _audio(2_000))], model=Shorter())
    assert isinstance(result["error"], ValueError)
    assert "the model returned 1999 samples for a segment of 2000" in str(result["error"])


@pytest.mark.logic
def test_an_enhanced_audio_does_not_depend_on_its_batch_mates() -> None:
    """Items of different lengths, alone or together, give the same samples."""
    short, long = _item("s", _audio(900, seed=1)), _item("l", _audio(35_000, seed=2))
    together = _run([short, long], segment_s=1.0)
    assert numpy.array_equal(_enhanced(together[0]).read(), _enhanced(_run([short], segment_s=1.0)[0]).read())
    assert numpy.array_equal(_enhanced(together[1]).read(), _enhanced(_run([long], segment_s=1.0)[0]).read())
    assert not numpy.array_equal(_enhanced(together[0]).read()[0, :800], _enhanced(together[1]).read()[0, :800])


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
def test_input_shorter_than_the_encoder_kernel_is_a_content_fault() -> None:
    """One sample under the declared minimum fails as a content fault; the minimum itself is enhanced."""
    n = sf.MIN_INPUT_NS * RATE // 1_000_000_000
    short, ok = _run([_item("s", _audio(n - 1)), _item("o", _audio(n))])
    assert n == 16 and sf.MIN_INPUT_NS == 1_000_000 and isinstance(short["error"], ContentFault)
    assert _enhanced(ok).frames == n


@pytest.mark.logic
def test_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _audio(1_000 + 100 * n, seed=n)) for n, i in enumerate("abc")]
    clean = _run(items)
    faulted = _run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert numpy.array_equal(_enhanced(faulted[2]).read(), _enhanced(clean[2]).read())


@pytest.mark.logic
def test_unknown_backend_param_is_refused() -> None:
    """A backend param the backend does not declare is an error, not ignored."""
    with pytest.raises(ValueError, match="bogus"):
        _run([_item("a", _audio(1_000))], bogus=1)


@pytest.mark.logic
@pytest.mark.parametrize("segment_s", [0.0, -1.0, float("nan"), float("inf"), 15 / RATE, "1", True])
def test_a_segment_that_cannot_hold_the_minimum_or_is_no_number_is_refused(segment_s: Any) -> None:  # noqa: ANN401
    """`segment_s` is a finite length of at least the model's minimum input."""
    with pytest.raises(ValueError, match="segment_s"):
        _run([_item("a", _audio(1_000))], segment_s=segment_s)


@pytest.mark.logic
@pytest.mark.parametrize("silence_peak", [-1e-4, float("nan"), float("inf"), "1e-4", True])
def test_a_silence_peak_that_is_no_finite_amplitude_is_refused(silence_peak: Any) -> None:  # noqa: ANN401
    """`silence_peak` is a finite amplitude of at least 0, in the worker and at plan time."""
    with pytest.raises(ValueError, match="silence_peak"):
        _run([_item("a", _audio(1_000))], silence_peak=silence_peak)
    with pytest.raises(ValidationError, match="silence_peak"):
        SepformerParams(silence_peak=silence_peak)


@pytest.mark.logic
@pytest.mark.parametrize("segment_s", [0.0, -1.0, float("nan"), float("inf"), 15 / RATE])
def test_the_host_refuses_a_bad_segment_at_plan_time(segment_s: float) -> None:
    """The backend's params class applies the worker's rule for `segment_s`, so a bad one fails before any work."""
    with pytest.raises(ValidationError, match="segment_s"):
        SepformerParams(segment_s=segment_s)
    assert SepformerParams(segment_s=16 / RATE).segment_s == 16 / RATE


@pytest.mark.logic
def test_params_filled_with_their_defaults_give_the_result_of_none() -> None:
    """The host sends every declared backend param with its default; the worker's result is the same as with none."""
    spec = next(b for b in REGISTRY.backends("audio.enhance") if b.name == "sepformer")
    item = _item("a", _audio(61 * RATE, seed=3))
    state = sf.load({"stub": True, "device": "cpu"})
    filled = sf.handle(state, [item], {"backend_params": spec.params().model_dump()})
    absent = sf.handle(state, [item], {})
    assert spec.params().model_dump() == DEFAULTS
    assert numpy.array_equal(_enhanced(filled[0]).read(), _enhanced(absent[0]).read())
    one_segment = _run([item], segment_s=1_000.0)
    assert not numpy.array_equal(_enhanced(filled[0]).read(), _enhanced(one_segment[0]).read())


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": sf.MODEL_ID, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            sf.load(init)


@pytest.mark.logic
def test_the_separator_loads_at_the_commit_from_the_snapshot_and_refuses_a_path_outside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The load names the 40-hex commit, builds from the snapshot directory and refuses a path outside it."""
    snapshot, commit = "/cache/snap", "a" * 40
    seen: dict[str, Any] = {}

    class Separator:
        paths: dict[str, str] = {"encoder": f"{snapshot}/encoder.ckpt"}

        @classmethod
        def from_hparams(cls, **kwargs: Any) -> Any:  # noqa: ANN401 - the third-party signature
            seen["load"] = kwargs
            pretrainer = SimpleNamespace(paths=cls.paths)
            return SimpleNamespace(hparams=SimpleNamespace(pretrainer=pretrainer, num_spks=1))

    def snapshot_download(repo: str, revision: str) -> str:
        seen["download"] = (repo, revision)
        return snapshot

    for name, module in {
        "huggingface_hub": SimpleNamespace(snapshot_download=snapshot_download),
        "speechbrain": SimpleNamespace(),
        "speechbrain.inference": SimpleNamespace(),
        "speechbrain.inference.separation": SimpleNamespace(SepformerSeparation=Separator),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    model = {"source": "hf", "id": sf.MODEL_ID, "identity": commit}
    sf.Separator(model, "cpu")
    assert seen["download"] == (sf.MODEL_ID, commit)
    assert seen["load"]["source"] == snapshot and seen["load"]["run_opts"] == {"device": "cpu"}
    assert "overrides" not in seen["load"]
    Separator.paths = {"encoder": f"{sf.MODEL_ID}/encoder.ckpt"}
    with pytest.raises(RuntimeError, match="outside the pinned snapshot"):
        sf.Separator(model, "cpu")


@pytest.mark.logic
def test_a_separator_of_more_than_one_source_is_refused_at_load() -> None:
    """`audio.enhance` is one source: a separation checkpoint (two or three sources) is no enhancer."""
    with pytest.raises(ValueError, match="2 sources"):
        sf.check_sources(SimpleNamespace(hparams=SimpleNamespace(num_spks=2)))
    sf.check_sources(SimpleNamespace(hparams=SimpleNamespace(num_spks=1)))


@pytest.mark.logic
def test_the_separator_runs_its_model_once_per_segment_without_gradients() -> None:
    """One forward pass per segment on a `(1, n)` tensor; the one source axis is dropped."""
    torch = pytest.importorskip("torch")
    seen: list[tuple[int, ...]] = []

    class Inner:
        def separate_batch(self, mix: Any) -> Any:  # noqa: ANN401
            seen.append(tuple(mix.shape))
            assert not torch.is_grad_enabled()
            return (mix * 2).unsqueeze(-1)

    separator = sf.Separator.__new__(sf.Separator)
    separator.device, separator.separator = "cpu", Inner()
    out = separator.separate(_signal(100))
    assert seen == [(1, 100)] and out.shape == (100,) and out.dtype == numpy.float32


@pytest.mark.contract
def test_task_maps_audio_to_audio_and_takes_no_params() -> None:
    """`audio.enhance` reads one `Audio` and returns the `enhanced` one; a backend's own settings are backend params."""
    spec = REGISTRY.spec("audio.enhance")
    assert dict(spec.inputs) == {"audio": "Audio"} and dict(spec.outputs) == {"enhanced": "Audio"}
    assert not spec.params.model_fields


@pytest.mark.contract
def test_backend_serves_the_sepformer_model_and_declares_its_isolated_env() -> None:
    """One isolated backend `sepformer` over the catalogue's default `audio.enhance` model."""
    (spec,) = [b for b in REGISTRY.backends("audio.enhance") if b.name == "sepformer"]
    assert spec.models == (sf.MODEL_ID,) and spec.batch_invariant and spec.min_input_ns == sf.MIN_INPUT_NS
    assert spec.env.kind == "isolated" and spec.env.name == "speechbrain" and spec.worker in spec.worker_sources
    assert spec.devices == ("cuda", "cpu")
    entry = CATALOGUE.entry(sf.MODEL_ID)
    assert list(entry.backends) == ["sepformer"] and list(entry.stacks) == [spec.stack]
    assert CATALOGUE.default("audio.enhance").id == sf.MODEL_ID
    placed = resolve_execution(
        REGISTRY.spec("audio.enhance"), entry, ExecutionProfile.load(), HOST, REGISTRY, CATALOGUE
    )
    assert placed.backend.name == "sepformer"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY, lock_records=LOCK_RECORDS)
        if name.startswith(("audio.enhance::", "sepformer::"))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The task and backend satisfy the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.env
@pytest.mark.model
def test_content_fault_isolated_with_real_weights(real_worker: RealWorkers) -> None:
    """On the pinned model, in its env, a content fault leaves batch-mates' audio unchanged."""
    items = [_item(i, _audio(16_000 + 1_000 * n, seed=n)) for n, i in enumerate("abc")]
    worker = real_worker("audio.enhance", "sepformer")
    clean = worker.run(items, PARAMS)
    faulted = worker.run(items, {**PARAMS, FAULT_KEY: {"fail_items": ["b"]}})
    assert all("outputs" in r for r in clean) and faulted[1]["error"]["fault"] is FaultClass.CONTENT
    assert numpy.array_equal(_enhanced(faulted[0]).read(), _enhanced(clean[0]).read())
    assert numpy.array_equal(_enhanced(faulted[2]).read(), _enhanced(clean[2]).read())


@pytest.mark.limits
@pytest.mark.model
def test_edge_inputs_with_real_weights(real_worker: RealWorkers) -> None:
    """The minimum, one past it, silence, clipping and an item in three segments give audio of the input's length."""
    worker = real_worker("audio.enhance", "sepformer")
    cases = {
        "minimum": _audio(sf.MIN_INPUT_SAMPLES),
        "one-past": _audio(sf.MIN_INPUT_SAMPLES + 1),
        "silence": _audio(numpy.zeros(RATE, dtype=numpy.float32)),
        "clipping": _audio(_signal(2 * RATE, gain=40.0)),
        "segments": _audio(25 * RATE),
    }
    params = {"backend_params": {**DEFAULTS, "segment_s": 10.0}}
    for name, audio in cases.items():
        [result] = worker.run([_item(name, audio)], params)
        assert "outputs" in result, (name, result.get("error"))
        out = _enhanced(result)
        samples = out.read()
        assert out.frames == audio.frames and numpy.isfinite(samples).all(), name
        assert numpy.abs(samples).max() <= numpy.abs(audio.read()).max() * (1 + 1e-6), name
    assert not _enhanced(worker.run([_item("s", cases["silence"])], params)[0]).read().any()


@pytest.mark.limits
@pytest.mark.gpu
@pytest.mark.model
def test_cuda_peak_of_one_segment_with_real_weights(
    real_worker: RealWorkers, record_property: Callable[[str, object], None]
) -> None:
    """One segment of 10, 20, 30 and 60 s reports its device peak and the bytes allocated after it, the loaded model."""
    worker = real_worker("audio.enhance", "sepformer")
    peaks = []
    for seconds in (10, 20, 30, 60):
        params = {"backend_params": {**DEFAULTS, "segment_s": float(seconds)}}
        with request_reports.collected() as reports:
            [result] = worker.run([_item(f"{seconds}s", _audio(seconds * RATE))], params)
        assert "outputs" in result, result.get("error")
        assert reports[-1].device is not None, "the worker reported no device peak"
        record_property(f"peak_bytes_{seconds}s", reports[-1].device[0])
        record_property(f"allocated_bytes_{seconds}s", reports[-1].device[1])
        peaks.append(reports[-1].device[0])
    assert peaks == sorted(peaks)
