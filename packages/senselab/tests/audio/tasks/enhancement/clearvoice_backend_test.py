"""The `clearvoice` backend of `audio.enhance`: FRCRN_SE_16K, its residual, faults, model and worker contract."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy
import pytest
from senselab._api.packaged import CATALOGUE, PACKAGED
from senselab.audio.tasks import clearvoice as shared
from senselab.audio.tasks.enhancement import clearvoice as cv
from senselab.audio.tasks.enhancement import speechbrain as sf
from senselab.audio.tasks.separation import clearvoice as sep_cv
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
def test_sepformer_residual_is_input_minus_enhanced_when_asked() -> None:
    """Both backends compute the residual in the one shared place: the SepFormer output minus its input."""
    audio = _audio(2_000, seed=4)
    state = sf.load({"stub": True, "device": "cpu"})
    [result] = sf.handle(
        state,
        [_item("a", audio)],
        {"with_residual": True, "backend_params": {"segment_s": 10.0, "memory_budget_gb": None, "silence_peak": 1e-4}},
    )
    enhanced = from_wire_form(result["outputs"]["enhanced"])
    residual = from_wire_form(result["outputs"]["residual"])
    assert isinstance(enhanced, Audio) and isinstance(residual, Audio)
    assert numpy.array_equal(residual.read()[0], audio.read()[0] - enhanced.read()[0])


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

    def decode(self, samples: numpy.ndarray) -> tuple[numpy.ndarray, float]:
        """Return a source one sample short."""
        return samples[:-1][None, :], 1.0


@pytest.mark.logic
def test_a_model_of_another_length_is_a_fault() -> None:
    """A shorter model output would shift every sample of the residual: the item fails."""
    [result] = cv.handle(shared.State(WrongLength()), [_item("a", _audio(2_000))], {"with_residual": True})
    assert isinstance(result["error"], ValueError)
    assert "not (sources, 2000)" in str(result["error"])


class TwoSources:
    """A model that returns two sources for an enhancement."""

    def decode(self, samples: numpy.ndarray) -> tuple[numpy.ndarray, float]:
        """Return two sources."""
        return numpy.stack([samples, samples]), 1.0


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
            self.models = [SimpleNamespace(decode=lambda: None)]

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
    # torch is loaded lazily by the worker; use a stand-in so the load runs without it.

    def _no_grad_ctx() -> _no_grad:
        return _no_grad()

    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        device=lambda d: d,
        no_grad=_no_grad_ctx,
        get_default_dtype=lambda: "torch.float32",
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    start = os.getcwd()
    try:
        shared.ClearVoiceModel(
            {"source": "hf", "id": cv.MODEL_ID, "identity": commit},
            "cpu",
            "float32",
            "speech_enhancement",
            "FRCRN_SE_16K",
        )
    finally:
        os.chdir(start)
    assert seen["download"] == (cv.MODEL_ID, commit)
    assert seen["clearvoice"] == ("speech_enhancement", ["FRCRN_SE_16K"])
    assert getattr(SpeechModel, "download_model").__name__ == "_blocked_download"


class _no_grad:
    """A no-op context manager standing in for `torch.no_grad`."""

    def __enter__(self) -> "_no_grad":
        """Enter."""
        return self

    def __exit__(self, *args: object) -> None:
        """Exit."""
        return None


@pytest.mark.logic
def test_the_packaged_registry_has_both_backends() -> None:
    """The packaged registry declares `sepformer` and `clearvoice` for `audio.enhance`."""
    assert [b.name for b in PACKAGED.registry.backends("audio.enhance")] == ["sepformer", "clearvoice"]


# --- `audio.separate` with the same shared worker (kept here so the two test files do not share a basename) ---


def _sep_run(
    items: list[dict[str, Any]],
    faults: dict[str, Any] | None = None,
    **params: Any,  # noqa: ANN401 - task params
) -> list[dict[str, Any]]:
    state = sep_cv.load({"stub": True, "device": "cpu"})
    return sep_cv.handle(state, items, {**params, **({FAULT_KEY: faults} if faults else {})})


def _separated(result: dict[str, Any]) -> Audio:
    out = from_wire_form(result["outputs"]["separated"])
    assert isinstance(out, Audio)
    return out


@pytest.mark.contract
def test_separate_gives_one_multichannel_audio() -> None:
    """`audio.separate` reads one mono `Audio` and gives one `separated` `Audio`, two channels."""
    spec = REGISTRY.spec("audio.separate")
    assert dict(spec.inputs) == {"audio": "Audio"} and dict(spec.outputs) == {"separated": "Audio"}


@pytest.mark.contract
def test_separate_backend_serves_the_mossformer_model_in_the_clearvoice_env() -> None:
    """One isolated backend `clearvoice` over the MossFormer2_SS_16K model, in the `clearvoice` env."""
    (spec,) = [b for b in REGISTRY.backends("audio.separate") if b.name == "clearvoice"]
    assert spec.models == (sep_cv.MODEL_ID,) and spec.env.kind == "isolated" and spec.env.name == "clearvoice"
    assert spec.worker in spec.worker_sources and spec.devices == ("cuda", "cpu")
    assert spec.precision == {"cuda": "float32", "cpu": "float32"} and spec.version == "1"


@pytest.mark.contract
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, id=name)
        for name, c in contract_cases(REGISTRY)
        if name.startswith(("audio.separate/clearvoice::",))
    ],
)
def test_separate_contract(case: Any) -> None:  # noqa: ANN401 - a no-argument contract case
    """The clearvoice backend of `audio.separate` satisfies the generated contract on its load stub."""
    case()


@pytest.mark.logic
def test_separated_is_one_audio_of_two_channels_on_the_inputs_clock() -> None:
    """The stub gives the input and its reversal as two channels of one `Audio`, same rate and clock."""
    audio = _audio(5_001, seed=2)
    out = _separated(_sep_run([_item("a", audio)])[0])
    assert out.sampling_rate == audio.sampling_rate and out.frames == audio.frames
    assert out.anchor == audio.anchor and [c.name for c in out.channels] == ["ch0", "ch1"]
    samples = out.read()
    assert numpy.array_equal(samples[0], audio.read()[0])
    assert numpy.array_equal(samples[1], audio.read()[0][::-1])


@pytest.mark.logic
def test_a_separated_audio_does_not_depend_on_its_batch_mates() -> None:
    """Items alone or together give the same channels."""
    short, long = _item("s", _audio(900, seed=1)), _item("l", _audio(35_000, seed=2))
    together = _sep_run([short, long])
    assert numpy.array_equal(_separated(together[0]).read(), _separated(_sep_run([short])[0]).read())
    assert numpy.array_equal(_separated(together[1]).read(), _separated(_sep_run([long])[0]).read())


@pytest.mark.logic
@pytest.mark.parametrize("audio", [_audio(2_000, channels=2), _audio(2_000, rate=8_000)], ids=["stereo", "rate"])
def test_separate_unsupported_audio_is_a_content_fault(audio: Audio) -> None:
    """Stereo or a wrong rate fails that item as a typed content fault."""
    [result] = _sep_run([_item("a", audio)])
    assert isinstance(result["error"], ContentFault)


@pytest.mark.logic
def test_separate_faults_stay_with_their_item() -> None:
    """A content fault and an out of memory leave the third item unchanged, typed, never a gap."""
    items = [_item(i, _audio(1_000 + 100 * n, seed=n)) for n, i in enumerate("abc")]
    clean = _sep_run(items)
    faulted = _sep_run(items, faults={"fail_items": ["a"], "oom_items": ["b"]})
    assert isinstance(faulted[0]["error"], ContentFault) and isinstance(faulted[1]["error"], ResourceFault)
    assert numpy.array_equal(_separated(faulted[2]).read(), _separated(clean[2]).read())


@pytest.mark.logic
def test_separate_unknown_backend_param_is_refused() -> None:
    """A backend param the backend does not declare is an error, not ignored."""
    with pytest.raises(ValueError, match="bogus"):
        _sep_run([_item("a", _audio(1_000))], backend_params={"bogus": 1})


class SepOneSource:
    """A model that returns a single source."""

    def decode(self, samples: numpy.ndarray) -> tuple[numpy.ndarray, float]:
        """Return one source."""
        return samples[None, :], 1.0


@pytest.mark.logic
def test_a_single_separated_source_is_a_fault_not_an_unseparated_mixture() -> None:
    """One source has not separated anything: the item fails rather than returning the mixture as a voice."""
    [result] = sep_cv.handle(shared.State(SepOneSource()), [_item("a", _audio(1_000))], {})
    assert isinstance(result["error"], ValueError) and "not the two" in str(result["error"])


class SepThreeSources:
    """A model that returns three sources."""

    def decode(self, samples: numpy.ndarray) -> tuple[numpy.ndarray, float]:
        """Return three sources."""
        return numpy.stack([samples, samples, samples]), 1.0


@pytest.mark.logic
def test_more_than_two_separated_sources_is_a_fault() -> None:
    """The checkpoint was trained on two voices; three sources are not a third voice to keep."""
    [result] = sep_cv.handle(shared.State(SepThreeSources()), [_item("a", _audio(1_000))], {})
    assert isinstance(result["error"], ValueError) and "3 sources" in str(result["error"])


@pytest.mark.logic
def test_separate_load_refuses_a_ref_and_a_wrong_model_name() -> None:
    """A model loads by commit only, and only the separation checkpoint through this backend."""
    with pytest.raises(ValueError):
        sep_cv.load({"model": {"source": "hf", "id": sep_cv.MODEL_ID, "identity": "main"}})
    with pytest.raises(ValueError, match="MossFormer2_SS_16K"):
        sep_cv.load(
            {
                "model": {"source": "hf", "id": "alibabasglab/FRCRN_SE_16K", "identity": "a" * 40},
                "device": "cpu",
                "dtype": "float32",
            }
        )
