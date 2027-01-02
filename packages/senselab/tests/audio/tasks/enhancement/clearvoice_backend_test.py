"""The `clearvoice` backend of `audio.enhance`: FRCRN_SE_16K, its residual, faults, model and worker contract."""

import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE, PACKAGED
from senselab.audio.tasks import clearvoice as shared
from senselab.audio.tasks.enhancement import clearvoice as cv
from senselab.audio.tasks.enhancement import speechbrain as sf
from senselab_core.kernel.declare import REGISTRY
from senselab_core.kernel.signals import Audio
from senselab_core.kernel.wire import from_wire_form, wire_form
from senselab_core.runtime.hardware import HardwareInfo
from senselab_core.runtime.profiles import ExecutionProfile, resolve_execution
from senselab_core.testing.contracts import contract_cases
from senselab_worker.fake import FAULT_KEY
from senselab_worker.faults import ContentFault, ResourceFault

HOST = HardwareInfo(cpu_count=1, memory_bytes=1, gpus=(), apple_silicon=False, platform="linux-x86_64")
RATE = 16_000


def _signal(samples: int, seed: int = 0, gain: float = 0.3) -> numpy.ndarray:
    return (gain * numpy.random.default_rng(seed).uniform(-1, 1, samples)).astype(numpy.float32)


def _audio(samples: int | numpy.ndarray, rate: int = RATE, channels: int = 1, seed: int = 0) -> Audio:
    x = _signal(samples, seed) if isinstance(samples, int) else samples
    return Audio.from_array(numpy.tile(x, (channels, 1)), rate)


def _item(name: str, audio: Audio) -> dict[str, Any]:
    return {"id": name, "inputs": {"audio": wire_form(audio)}}


def _run(
    items: list[dict[str, Any]],
    faults: dict[str, Any] | None = None,
    **params: Any,  # noqa: ANN401 - task params
) -> list[dict[str, Any]]:
    state = cv.load({"stub": True, "device": "cpu"})
    return cv.handle(state, items, {**params, **({FAULT_KEY: faults} if faults else {})})


def _output(result: dict[str, Any], port: str) -> Any:  # noqa: ANN401 - a kernel value or an `Absent` wire form
    """Return the decoded output of `port`, or the wire form itself when it is an `Absent`."""
    return from_wire_form(result["outputs"][port])


def _enhanced(result: dict[str, Any]) -> Audio:
    out = _output(result, "enhanced")
    assert isinstance(out, Audio)
    return out


@pytest.mark.contract
def test_task_gives_enhanced_and_residual_and_takes_with_residual() -> None:
    """`audio.enhance` reads one `Audio` and gives `enhanced` and `residual`; `with_residual` defaults to false."""
    spec = REGISTRY.spec("audio.enhance")
    assert dict(spec.inputs) == {"audio": "Audio"}
    assert dict(spec.outputs) == {"enhanced": "Audio", "residual": "Audio"}
    assert spec.params.model_fields["with_residual"].default is False


@pytest.mark.contract
def test_backend_serves_the_frcrn_model_in_the_clearvoice_env() -> None:
    """One isolated backend `clearvoice` over the catalogue's FRCRN model, in the `clearvoice` env."""
    (spec,) = [b for b in REGISTRY.backends("audio.enhance") if b.name == "clearvoice"]
    assert spec.models == (cv.MODEL_ID,) and spec.env.kind == "isolated" and spec.env.name == "clearvoice"
    assert spec.worker in spec.worker_sources and spec.devices == ("cuda", "cpu")
    assert spec.precision == {"cuda": "float32", "cpu": "float32"}
    assert spec.version == "1"
    entry = CATALOGUE.entry(cv.MODEL_ID)
    assert list(entry.backends) == ["clearvoice"] and list(entry.stacks) == ["clearvoice"]
    assert CATALOGUE.default("audio.enhance").id == sf.MODEL_ID
    placed = resolve_execution(
        REGISTRY.spec("audio.enhance"), entry, ExecutionProfile.load(), HOST, REGISTRY, CATALOGUE
    )
    assert placed.backend.name == "clearvoice"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY)
        if name.startswith(("audio.enhance/clearvoice::",))
    ],
)
def test_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The clearvoice backend satisfies the generated contract, the worker running on its load stub."""
    case()


@pytest.mark.logic
def test_enhanced_has_the_inputs_rate_length_and_clock() -> None:
    """The stub halves the input; the output round-trips as `audio@5.0` with the input's rate, length and clock."""
    audio = _audio(5_001)
    out = _enhanced(_run([_item("a", audio)])[0])
    assert out.sampling_rate == audio.sampling_rate and out.frames == audio.frames
    assert len(out.channels) == 1 and out.anchor == audio.anchor
    assert numpy.array_equal(out.read()[0], 0.5 * audio.read()[0])


@pytest.mark.logic
def test_residual_is_absent_by_default() -> None:
    """Without `with_residual`, `residual` is `Absent` (`not-requested`), never zeros."""
    [result] = _run([_item("a", _audio(1_000))])
    assert result["outputs"]["residual"] == {
        "format": "absent@1.0",
        "cause_class": "content",
        "cause": "not-requested",
        "source": None,
    }


@pytest.mark.logic
def test_residual_is_input_minus_enhanced_when_asked() -> None:
    """With `with_residual`, `residual` is the input minus `enhanced`, sample by sample, on the input's clock."""
    audio = _audio(2_000, seed=3)
    [result] = _run([_item("a", audio)], with_residual=True)
    residual = _output(result, "residual")
    assert isinstance(residual, Audio)
    assert residual.sampling_rate == audio.sampling_rate and residual.frames == audio.frames
    assert residual.anchor == audio.anchor
    assert numpy.array_equal(residual.read()[0], 0.5 * audio.read()[0])


@pytest.mark.logic
def test_a_residual_that_is_not_a_bool_is_refused() -> None:
    """`with_residual` is a bool in the worker, as at plan time."""
    with pytest.raises(ValueError, match="with_residual"):
        _run([_item("a", _audio(1_000))], with_residual=1)


@pytest.mark.logic
@pytest.mark.parametrize("audio", [_audio(2_000, channels=2), _audio(2_000, rate=8_000)], ids=["stereo", "rate"])
def test_unsupported_audio_is_a_content_fault(audio: Audio) -> None:
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _run([_item("a", audio)])
    assert isinstance(result["error"], ContentFault)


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
        _run([_item("a", _audio(1_000))], backend_params={"bogus": 1})


class WrongLength:
    """A model whose sources are one sample short."""

    def decode(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return a source one sample short."""
        return samples[:-1][None, :]


@pytest.mark.logic
def test_a_model_of_another_length_is_a_fault() -> None:
    """A shorter model output would shift every sample of the residual: the item fails."""
    [result] = cv.handle(shared.State(WrongLength()), [_item("a", _audio(2_000))], {"with_residual": True})
    assert isinstance(result["error"], ValueError)
    assert "not (sources, 2000)" in str(result["error"])


class TwoSources:
    """A model that returns two sources for an enhancement."""

    def decode(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return two sources."""
        return numpy.stack([samples, samples])


@pytest.mark.logic
def test_an_enhancement_of_more_than_one_source_is_a_fault() -> None:
    """`audio.enhance` takes one source; a separation checkpoint is refused here."""
    [result] = cv.handle(shared.State(TwoSources()), [_item("a", _audio(1_000))], {})
    assert isinstance(result["error"], ValueError) and "2 sources" in str(result["error"])


@pytest.mark.logic
def test_load_refuses_a_ref_an_unknown_key_and_both_stub_and_model() -> None:
    """A model loads by commit only; init takes its documented keys."""
    model = {"source": "hf", "id": cv.MODEL_ID, "identity": "main"}
    for init in ({"model": model}, {"stub": True, "bogus": 1}, {"stub": True, "model": model}, {}):
        with pytest.raises(ValueError):
            cv.load(init)


@pytest.mark.logic
def test_load_refuses_a_dtype_other_than_float32() -> None:
    """The backend declares float32 on both devices; the worker runs in that dtype."""
    model = {"source": "hf", "id": cv.MODEL_ID, "identity": "a" * 40}
    with pytest.raises(ValueError, match="float32"):
        cv.load({"model": model, "device": "cpu", "dtype": "float16"})


@pytest.mark.logic
def test_the_model_loads_from_a_snapshot_folder_and_blocks_its_downloader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The load names the 40-hex commit, links the snapshot as `checkpoints/<MODEL>`, and blocks the downloader."""
    snapshot, commit = str(tmp_path / "snap"), "a" * 40
    seen: dict[str, Any] = {}

    class SpeechModel:
        """A stand-in for the upstream model class."""

        @classmethod
        def from_hparams(cls, **kwargs: Any) -> Any:  # noqa: ANN401
            return None

    class ClearVoice:
        """A stand-in for the upstream entry point."""

        def __init__(self, *, task: str, model_names: list[str]) -> None:
            """Record the task and model names."""
            seen["clearvoice"] = (task, model_names)
            seen["linked"] = os.readlink(Path("checkpoints") / model_names[0])
            weight = SimpleNamespace(dtype="torch.float32", is_floating_point=lambda: True)
            self.models = [SimpleNamespace(model=SimpleNamespace(parameters=lambda: [weight]))]

    def snapshot_download(repo: str, revision: str) -> str:
        seen["download"] = (repo, revision)
        return snapshot

    def dist_version(name: str) -> str:
        return shared.CLEARVOICE_VERSION

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=snapshot_download),
    )
    monkeypatch.setitem(
        sys.modules,
        "clearvoice.networks",
        SimpleNamespace(SpeechModel=SpeechModel),
    )
    monkeypatch.setitem(
        sys.modules,
        "clearvoice",
        SimpleNamespace(ClearVoice=ClearVoice, networks=SimpleNamespace(SpeechModel=SpeechModel)),
    )
    monkeypatch.setitem(
        sys.modules,
        "clearvoice.dataloader",
        SimpleNamespace(),
    )
    monkeypatch.setitem(
        sys.modules,
        "clearvoice.dataloader.dataloader",
        SimpleNamespace(audio_norm=lambda x: (x, 1.0)),
    )
    monkeypatch.setitem(sys.modules, "importlib.metadata", SimpleNamespace(version=dist_version))
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), device=lambda d: d)
    monkeypatch.setitem(sys.modules, "torch", torch)
    start = os.getcwd()
    shared.ClearVoiceModel(
        {"source": "hf", "id": cv.MODEL_ID, "identity": commit},
        "cpu",
        "float32",
        "speech_enhancement",
        "FRCRN_SE_16K",
    )
    assert os.getcwd() == start and seen["linked"] == snapshot
    assert seen["download"] == (cv.MODEL_ID, commit)
    assert seen["clearvoice"] == ("speech_enhancement", ["FRCRN_SE_16K"])
    with pytest.raises(RuntimeError, match="last_best_checkpoint"):
        getattr(SpeechModel, "download_model")(None, "FRCRN_SE_16K")


@pytest.mark.logic
def test_the_packaged_registry_has_both_backends() -> None:
    """The packaged registry declares `sepformer` and `clearvoice` for `audio.enhance`."""
    assert [b.name for b in PACKAGED.registry.backends("audio.enhance")] == ["sepformer", "clearvoice"]


def _model(separation: bool, decoded: Any, seen: dict[str, Any]) -> shared.ClearVoiceModel:  # noqa: ANN401
    """Return a `ClearVoiceModel` over a stand-in net whose output is `decoded(data)`."""

    def decode() -> Any:  # noqa: ANN401
        seen["length"] = net.data["audio"][0].shape[1]
        return decoded(net.data)

    window = 2.0 if separation else 1.0
    limit = 2.0 if separation else 120.0
    net = SimpleNamespace(
        args=SimpleNamespace(sampling_rate=RATE, decode_window=window, one_time_decode_length=limit),
        data={},
        decode=decode,
    )
    model = object.__new__(shared.ClearVoiceModel)
    model._net, model._separation = net, separation
    model._audio_norm = lambda x: (4.0 * x, 0.25)
    return model


@pytest.fixture
def _torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in for `torch.no_grad`."""
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=nullcontext))


@pytest.mark.logic
@pytest.mark.usefixtures("_torch")
@pytest.mark.parametrize("samples", [1_000, 40_000, 64_000])
def test_enhancement_keeps_its_length_and_level_when_the_model_drops_a_partial_frame(samples: int) -> None:
    """A model that returns whole 320-sample frames still gives every input sample, at the input's level."""
    seen: dict[str, Any] = {}

    def frames(data: dict[str, Any]) -> numpy.ndarray:
        padded: numpy.ndarray = data["audio"][0]
        kept: numpy.ndarray = padded[:, : padded.shape[1] // 320 * 320][:, : data["audio_len"]]
        return kept

    x = _signal(samples)
    sources = _model(False, frames, seen).decode(x)
    assert sources.shape == (1, samples) and numpy.allclose(sources[0], x)
    assert seen["length"] == samples + 2_000


@pytest.mark.logic
@pytest.mark.usefixtures("_torch")
@pytest.mark.parametrize("samples, appended", [(16_000, 0), (32_000, 0), (32_001, 4_000), (80_000, 4_000)])
def test_separated_voices_are_at_the_inputs_level(samples: int, appended: int) -> None:
    """Each voice has the input's RMS level; zeros are appended only where the model decodes in windows."""
    seen: dict[str, Any] = {}

    def two(data: dict[str, Any]) -> list[numpy.ndarray]:
        voice = data["audio"][0][:, : data["audio_len"]]
        return [7.0 * voice, 0.0 * voice]

    x = _signal(samples)
    sources = _model(True, two, seen).decode(x)
    assert sources.shape == (2, samples) and numpy.allclose(sources[0], x, atol=1e-6)
    assert not sources[1].any() and seen["length"] == samples + appended


class NotANumber:
    """A model that returns NaN."""

    def decode(self, samples: numpy.ndarray) -> numpy.ndarray:
        """Return NaN of the input's length."""
        return numpy.full((1, samples.size), numpy.nan, dtype=numpy.float32)


@pytest.mark.logic
def test_an_output_that_is_not_a_number_is_a_fault() -> None:
    """NaN never leaves the worker as audio."""
    [result] = cv.handle(shared.State(NotANumber()), [_item("a", _audio(1_000))], {})
    assert isinstance(result["error"], ContentFault)
